# GBMap Converter
# Copyright (C) 2026 the GBMap Converter authors
# SPDX-License-Identifier: GPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License version 3 as published by the Free Software Foundation.
# It is distributed WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the LICENSE file for details.
"""GBMap Converter: turns GoreBox 27 .gbmap files into editable .gbproj projects.

  Window:        double-click "GBMap Converter.bat"
  Drag and drop: drop .gbmap files on the .bat
  Command line:  python gbmap2gbproj.py map1.gbmap [map2.gbmap ...] [--out FOLDER]

Existing projects are never overwritten; a new folder gets " (2)", " (3)"...
Needs Python 3.9+ and numpy. Pillow is optional (repairs some normal maps).

.gbpack / .gbmat layout notes come from the MIT licensed project
https://github.com/NALANYB/gorebox-gbmap-converter
"""
import argparse, base64, copy, gzip, io, json, math, os, re, shutil, struct, sys, threading, traceback, zlib

try:
    import numpy as np
except ImportError:
    sys.exit("This tool needs numpy. Install it with:  python -m pip install numpy")
try:
    from PIL import Image
except ImportError:
    Image = None

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.expanduser("~"), "AppData", "LocalLow", "F2Games", "GB27")
SKY = b"\x13F2Games/DayNightSky"
VERSIONS = (45, 52)         # range this was checked against


# ------------------------------------------------------------------ reading
class Reader:
    def __init__(s, d, p=0):
        s.d, s.p = d, p

    def take(s, n):
        if n < 0 or s.p + n > len(s.d):
            raise ValueError(f"unexpected data at {s.p:#x}")
        s.p += n
        return s.d[s.p - n:s.p]

    def skip(s, n):
        if n < 0 or s.p + n > len(s.d):
            raise ValueError(f"unexpected data at {s.p:#x}")
        s.p += n

    def u8(s): return s.take(1)[0]
    def i32(s): return struct.unpack("<i", s.take(4))[0]
    def f32(s): return struct.unpack("<f", s.take(4))[0]
    def fs(s, n): return struct.unpack(f"<{n}f", s.take(4 * n))

    def count(s, limit=2_000_000):
        n = s.i32()
        if not 0 <= n <= limit:
            raise ValueError(f"bad count {n} at {s.p - 4:#x}")
        return n

    def st(s):
        n = sh = 0
        while True:
            b = s.u8()
            n |= (b & 127) << sh
            sh += 7
            if b < 128:
                break
            if sh > 28:
                raise ValueError("bad string")
        return s.take(n).decode("utf-8")

    def arr(s, dtype, n):
        a = np.frombuffer(s.d, dtype, n, s.p)
        s.skip(a.nbytes)
        return a


def octa(x, y):
    z = 1 - np.abs(x) - np.abs(y)
    t = np.clip(-z, 0, 1)
    v = np.stack([x - np.where(x >= 0, t, -t), y - np.where(y >= 0, t, -t), z], 1)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def oct8(b):
    b = b.astype(np.float32)
    return np.where(b == 128, 0, b / 255 * 2 - 1)


def smooth_normals(P, T):
    f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    n = np.stack([sum(np.bincount(T[:, k], f[:, a], len(P)) for k in range(3)) for a in range(3)], 1)
    L = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(L > 1e-12, n / np.maximum(L, 1e-12), [0, 1, 0]), f


def box_uv(P, face, tile):
    x, y, z = P.T
    u = np.choose(face, [z, -z, x, x, -x, x])
    v = np.choose(face, [y, y, z, -z, y, y])
    return np.stack([u, v], 1) / tile


def read_mesh(r):
    nv = r.count(20_000_000)
    pm = r.u8()
    if pm == 0:
        P = r.arr("<f4", 3 * nv).reshape(-1, 3).astype(np.float64)
    elif pm == 1:
        shift = r.u8()
        mn = np.array(struct.unpack("<3i", r.take(12)), np.int64)
        b = r.arr(np.uint8, 6 * nv).reshape(3, 2, nv).astype(np.int64)
        P = ((b[:, 0] | b[:, 1] << 8) + mn[:, None]).T / float(2 ** shift)
    else:
        raise ValueError(f"unknown vertex format {pm}")
    N = flat = None
    if r.u8():
        nm = r.u8()
        if nm == 0:
            N = r.arr("<f4", 3 * nv).reshape(-1, 3).astype(np.float64)
        elif nm == 1:
            q = r.arr(np.uint8, 4 * nv).reshape(4, nv).astype(np.float64)
            N = octa((q[0] + 256 * q[1]) / 65535 * 2 - 1, (q[2] + 256 * q[3]) / 65535 * 2 - 1)
        elif nm == 2:
            q = r.arr(np.uint8, 2 * nv).reshape(2, nv)
            N = octa(oct8(q[0]), oct8(q[1]))
        elif nm == 3:
            nt = r.count(20_000_000)
            q = r.arr(np.uint8, 2 * nt).reshape(2, nt)
            flat = octa(oct8(q[0]), oct8(q[1]))
        else:
            raise ValueError(f"unknown normal format {nm}")
    UV, tile = None, None
    if r.u8():
        um = r.u8()
        if um == 0:
            UV = r.arr("<f4", 2 * nv).reshape(-1, 2).astype(np.float64)
        elif um == 1:
            tile = r.f32()
            UV = box_uv(P, np.minimum(r.arr(np.uint8, nv), 5), tile or 1.0)
        else:
            raise ValueError(f"unknown UV format {um}")
    subs = []
    for _ in range(r.count(5000)):
        ic, im = r.count(100_000_000), r.u8()
        if im == 1:
            b = r.arr(np.uint8, 2 * ic).reshape(2, ic)
            I = np.cumsum((b[0].astype(np.uint16) | b[1].astype(np.uint16) << 8).astype(np.int16).astype(np.int64))
            if nv <= 65536:
                I &= 0xFFFF
        elif im == 2:
            b = r.arr(np.uint8, 4 * ic).reshape(4, ic).astype(np.uint32)
            I = np.cumsum((b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24).astype(np.int32).astype(np.int64))
        elif im == 0:
            I = r.arr("<i4", ic).astype(np.int64)
        else:
            raise ValueError(f"unknown index format {im}")
        if ic and (I.min() < 0 or I.max() >= nv or ic % 3):
            raise ValueError("bad triangle indexes")
        subs.append(I)
    T = np.concatenate(subs).reshape(-1, 3) if subs else np.zeros((0, 3), np.int64)
    if UV is None:
        UV = np.zeros((nv, 2))
    fixed = False
    if nv and len(T):
        if flat is not None and len(flat) == len(T):
            N = np.zeros((nv, 3))
            for k in range(3):
                N[T[:, k]] = flat
        sn, f = smooth_normals(P, T)
        if N is None:
            N = sn
        else:       # stored normals must roughly agree with the triangles
            w = np.linalg.norm(f, axis=1)
            if w.sum() > 1e-9 and (N[T].mean(1) * f).sum() / w.sum() < 0.3:
                N, fixed = sn, True
        L = np.linalg.norm(N, axis=1, keepdims=True)
        N = np.where(L > 1e-6, N / np.maximum(L, 1e-6), sn)
    elif N is None:
        N = np.tile([0.0, 1.0, 0.0], (nv, 1))
    return {"P": P, "N": N, "UV": UV, "tile": tile, "subs": subs, "fixed": fixed}


def read_env(d, start):
    s = d.find(SKY, start)
    while s >= 0:
        for st in range(s - 400, max(start, s - 6000) - 1, -1):
            if d[st] != 1 or d[st + 5] > 1:
                continue
            r = Reader(d, st + 1)
            try:
                e = {"timeOfDay": r.f32(), "animate": bool(r.u8())}
                if not 0 <= e["timeOfDay"] <= 24:
                    continue
                for k in ("dayLength", "transitionSharpness", "northYaw", "orbitTilt", "sunIntensity", "moonIntensity"):
                    e[k] = r.f32()
                    if not abs(e[k]) < 1e7:
                        raise ValueError
                for k in ("controlAmbient", "controlFog", "controlReflections"):
                    b = r.u8()
                    if b > 1:
                        raise ValueError
                    e[k] = bool(b)
                e["reflectionResolution"] = r.i32()
                if not 0 <= e["reflectionResolution"] <= 8192:
                    continue
                for k in ("skyZenith", "equator", None, "sunDisc", "moonDisc", "cloudLit", "cloudShadow", "sun", "moon", "ambient", "fog"):
                    g = [r.fs(4) for _ in range(r.count(64))]
                    if k:
                        e[k] = {"t": [x[0] for x in g], "c": [rgba(x[1:]) for x in g]}
                fk = [r.fs(4) for _ in range(r.count(256))]
                for i, k in enumerate(("fogDensityT", "fogDensityV", "fogDensityIn", "fogDensityOut")):
                    e[k] = [x[i] for x in fk]
                e["fogDensityPreWrap"], e["fogDensityPostWrap"] = r.i32(), r.i32()
                if r.u8() != 1 or r.p != s:
                    continue
                r.st()
                for a, n in (("matFloat", 1), ("matColor", 4), ("matVector", 4), ("skyScalar", 1), ("skyVector", 4)):
                    v = [(r.st(), r.fs(n)) for _ in range(r.count(1000))]
                    e[a + "Names"] = [x[0] for x in v]
                    e[a + "Values"] = [x[1][0] if n == 1 else rgba(x[1]) if a == "matColor" else dict(zip("xyzw", x[1])) for x in v]
                return e, r
            except (ValueError, struct.error):
                pass
        s = d.find(SKY, s + 1)
    return None, None


ADPCM_IDX = [-1, -1, -1, -1, 2, 4, 6, 8]
ADPCM_STEP = [7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107,
              118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
              1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894,
              6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767]


def adpcm(b, n):
    out = np.zeros(len(b) * 2, np.float32)
    p = i = k = 0
    for byte in b:
        for c in (byte & 15, byte >> 4):
            s = ADPCM_STEP[i]
            q = s >> 3
            if c & 4: q += s
            if c & 2: q += s >> 1
            if c & 1: q += s >> 2
            p = max(-32768, p - q) if c & 8 else min(32767, p + q)
            i = min(88, max(0, i + ADPCM_IDX[c & 7]))
            out[k] = p / 32768
            k += 1
    return out[:n]


def ok_xform(pos, quat, scale=(1, 1, 1)):
    return (abs(sum(x * x for x in quat) - 1) < 2e-2 and all(abs(x) < 1e6 for x in pos)
            and all(1e-7 < abs(x) < 1e6 for x in scale))


def read_tail(d):
    """Spawns and water sit at the very end; walk forward from each candidate and need an exact finish."""
    lo = max(0, len(d) - 200_000)
    for m in re.finditer(rb"(?=[\x01-\xff][\x00-\x03]\x00\x00[\x01-\x60])", d[lo:]):
        r = Reader(d, lo + m.start())
        try:
            spawns, water = [], []
            for _ in range(r.count(1000)):
                s = (r.st(), r.fs(3), r.fs(4), r.i32())
                if not ok_xform(s[1], s[2]) or not -1 <= s[3] < 64:
                    raise ValueError
                spawns.append(s)
            for _ in range(r.count(1000)):
                w = (r.st(), r.fs(3), r.fs(4), r.fs(3), r.i32())
                if not ok_xform(w[1], w[2], w[3]):
                    raise ValueError
                water.append(w)
            if r.p == len(d):
                return spawns, water
        except (ValueError, struct.error):
            pass
    return None


def name_at(d, q):
    """The length-prefixed name that ends right before offset q."""
    for n in range(1, 100):
        a = q - 1 - n
        if a >= 0 and d[a] == n:
            try:
                s = d[a + 1:q].decode("utf-8")
            except UnicodeDecodeError:
                continue
            if s.isprintable():
                return s
    return None


def read_props(d, start):
    out, p = [], d.find(b"base:", start)
    while p >= 0:
        n = d[p - 1]
        try:
            r = Reader(d, p - 1)
            cid = r.st()
            if not (5 < n < 100 and re.fullmatch(r"base:[\w .\-/]+", cid)):
                raise ValueError
            pos, quat = r.fs(3), r.fs(4)
            if not ok_xform(pos, quat):
                raise ValueError
            q, label = r.p, cid[5:].replace("_", " ").title()
            scale = r.fs(3) if q + 12 <= len(d) else (0, 0, 0)
            if ok_xform(pos, quat, scale):
                out.append((cid, label, pos, quat, scale))
            else:                       # loose prop: a flag and its display name instead of a scale
                r.p = q + 1
                label = r.st()
                if d[q] < 2 and label and label.isprintable():
                    out.append((cid, label, pos, quat, (1, 1, 1)))
        except (ValueError, struct.error):
            pass
        p = d.find(b"base:", p + 5)
    return out


def read_lights(d, start):
    """Point (0) and spot (1) lights. Types 2-4 are baked from glowing objects, which are converted anyway."""
    out, seen = [], set()
    for m in re.finditer(rb"(?=[\x00\x01][\x02\x03])", d[start:]):
        q = start + m.start()
        if q + 74 > len(d):
            break
        f = struct.unpack_from("<16f", d, q + 2)
        dr = f[3:6]
        if not abs(dr[0] ** 2 + dr[1] ** 2 + dr[2] ** 2 - 1) < 1e-3 or not all(abs(x) < 1e5 for x in f):
            continue
        if min(f[9:12]) < 0 or not 0 < f[12] < 1e4 or not 0 < f[13] < 1e4 or not 1 <= f[14] <= 180 or not 0 <= f[15] <= f[14]:
            continue
        nm = name_at(d, q)
        if nm and (nm, f) not in seen:
            seen.add((nm, f))
            out.append((nm, d[q], f))
    return out


def read_mirrors(d, start):
    out = []
    for m in re.finditer(rb"\x06Mirror", d[start:]):
        r = Reader(d, start + m.start())
        try:
            nm, pos, quat, scale, far, focus, sh = r.st(), r.fs(3), r.fs(4), r.fs(3), r.f32(), r.f32(), r.u8()
            if ok_xform(pos, quat, scale) and 0 < far < 1e5 and 0 <= focus < 1e5 and sh < 2:
                out.append((nm, pos, quat, scale, far, focus, bool(sh)))
        except (ValueError, struct.error):
            pass
    return out


def read_map(path, log):
    d = open(path, "rb").read()
    if d[:2] == b"\x1f\x8b":
        d = zlib.decompress(d, 31)
    r = Reader(d)
    if d[:4] != b"PMBG":
        raise ValueError("this is not a GoreBox 27 .gbmap file")
    r.skip(4)
    m = {"version": r.i32()}
    if not VERSIONS[0] <= m["version"] <= VERSIONS[1]:
        log(f"  Note: map format {m['version']} is untested (checked: {VERSIONS[0]}-{VERSIONS[1]}), trying anyway")
    m["mapVersion"], m["description"] = r.st(), r.st()
    m["icon"] = r.take(r.i32()) if r.u8() else b""
    m["creator"], m["players"] = r.st(), r.i32()
    m["tags"] = [r.st() for _ in range(r.count(1000))]
    [r.st() for _ in range(r.count(1000))]
    [r.take(r.i32()) for _ in range(r.count(1000))]

    m["tex"] = []
    for _ in range(r.count()):
        r.skip(8)
        linear, _, _ = r.take(3)
        m["tex"].append((bool(linear), r.st(), r.take(r.i32())))
    m["mats"] = []
    for _ in range(r.count()):
        r.st()
        kw = [r.st() for _ in range(r.count(1000))]
        r.i32()
        col = {r.st(): r.fs(4) for _ in range(r.count(1000))}
        flo = {r.st(): r.f32() for _ in range(r.count(1000))}
        tex = {r.st(): (r.i32(), r.fs(4)) for _ in range(r.count(1000))}
        m["mats"].append((kw, col, flo, tex))
    n = r.count()
    log(f"  Reading {n} meshes")
    m["meshes"] = [read_mesh(r) for _ in range(n)]
    m["phys"] = [r.st() for _ in range(r.count(10000))]
    m["objs"] = []
    for _ in range(r.count()):
        o = {"name": r.st(), "pos": r.fs(3), "quat": r.fs(4), "scale": r.fs(3), "mesh": r.i32()}
        if r.u8():
            k, mode = r.i32(), r.u8()
            r.skip(k * (4 if mode == 1 else 8))
        r.skip(20)
        o["mats"] = [r.i32() for _ in range(r.count(5000))]
        o["phys"], o["flags"] = r.i32(), r.u8()
        m["objs"].append(o)

    m["env"], r2 = read_env(d, r.p)
    m["clips"], m["audio"], m["amb"] = [], [], None
    rest = r2.p if r2 else r.p
    if r2:
        r = r2
        try:
            clips = []
            for _ in range(r.count(5000)):
                nm, _, rate, ns = r.st(), r.i32(), r.i32(), r.i32()
                clips.append((nm, rate, ns, r.take(r.i32())))
            m["clips"] = clips
            aud = [(r.st(), r.fs(3), r.fs(4), r.i32(), r.fs(4), r.take(3)) for _ in range(r.count(20000))]
            m["audio"] = aud
            m["amb"] = {"vol": r.fs(2), "clips": [r.i32() for _ in range(5)], "derive": bool(r.u8()), "cut": r.f32(), "duck": bool(r.u8())}
            rest = r.p
        except (ValueError, struct.error, UnicodeDecodeError) as e:
            log(f"  Warning: sounds could not be read completely ({e})")
    else:
        log("  Warning: sky settings not found, using the editor's default sky")
    m["props"] = read_props(d, rest)
    m["lights"] = read_lights(d, rest)
    m["mirrors"] = read_mirrors(d, rest)
    t = read_tail(d)
    if t is None:
        log("  Warning: spawn points not found; add your own in the editor")
    m["spawns"], m["water"] = t or ([], [])
    return m


# ------------------------------------------------------------------ writing
def rgba(c):
    return {"r": c[0], "g": c[1], "b": c[2], "a": c[3] if len(c) > 3 else 1.0}


def vec(v):
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def euler(q):
    """Unity quaternion to Z-X-Y Euler degrees."""
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    x, y, z, w = (c / n for c in q)
    s = 2 * (w * x - y * z)
    if abs(s) > 0.999999:
        e = (math.copysign(math.pi / 2, s), 2 * math.atan2(y, w) if abs(w) + abs(y) > 1e-6 else -2 * math.atan2(z, x) * math.copysign(1, s), 0.0)
        if abs(w) + abs(y) > 1e-6:
            e = (e[0], math.atan2(2 * (w * y - x * z), 1 - 2 * (y * y + z * z)), 0.0)
    else:
        e = (math.asin(s), math.atan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y)), math.atan2(2 * (x * y + w * z), 1 - 2 * (x * x + z * z)))
    return {k: math.degrees(v) % 360 for k, v in zip("xyz", e)}


def look_euler(fwd, right):
    """Euler angles for something that points along fwd."""
    f = np.array(fwd, float)
    r = np.array(right, float)
    if np.linalg.norm(r) < 0.5:
        r = np.cross([0, 1, 0], f)
        if np.linalg.norm(r) < 1e-3:
            r = np.array([1.0, 0, 0])
    r /= np.linalg.norm(r)
    u = np.cross(f, r)
    x = math.asin(max(-1, min(1, -f[1])))
    if abs(f[1]) > 0.999999:
        y, z = math.atan2(-r[2], r[0]), 0.0
    else:
        y, z = math.atan2(f[0], f[2]), math.atan2(r[1], u[1])
    return {"x": math.degrees(x) % 360, "y": math.degrees(y) % 360, "z": math.degrees(z) % 360}


def gstr(s):
    b, n, p = s.encode("utf-8"), 0, b""
    n = len(b)
    while True:
        c = n & 127
        n >>= 7
        p += bytes([c | (128 if n else 0)])
        if not n:
            return p + b


def tangents(P, N, UV, T):
    e1, e2 = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
    d1, d2 = UV[T[:, 1]] - UV[T[:, 0]], UV[T[:, 2]] - UV[T[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    k = np.where(np.abs(det) > 1e-12, 1 / np.where(np.abs(det) > 1e-12, det, 1), 0)[:, None]
    a, b = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) * k, (e2 * d1[:, :1] - e1 * d2[:, :1]) * k
    ta, tb = (np.stack([sum(np.bincount(T[:, j], v[:, c], len(P)) for j in range(3)) for c in range(3)], 1) for v in (a, b))
    t = ta - N * (N * ta).sum(1, keepdims=True)
    L = np.linalg.norm(t, axis=1, keepdims=True)
    alt = np.cross(N, np.where(np.abs(N[:, 1:2]) < 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]]))
    alt /= np.maximum(np.linalg.norm(alt, axis=1, keepdims=True), 1e-9)
    t = np.where(L > 1e-9, t / np.maximum(L, 1e-9), alt)
    w = np.where((np.cross(N, t) * tb).sum(1) < 0, -1.0, 1.0)
    return np.concatenate([t, w[:, None]], 1)


def f4(a):
    return np.nan_to_num(a).astype("<f4").tobytes()


def model_pack(project, name, me, idx):
    """One single-material model. The game reads this strictly in order; a wrong byte makes it
    allocate garbage sizes and crash, so only the layout seen in real files is written:
    vertices, then yes/no + data for normals, UV, UV2, tangents, colours, then the submeshes."""
    used, T = np.unique(idx, return_inverse=True)
    T = T.reshape(-1, 3)
    P, N, UV = me["P"][used], me["N"][used], me["UV"][used]
    nv = struct.pack("<i", len(P))
    out = [b"GBPK", struct.pack("<i", 1), gstr("$proj"), gstr(project), struct.pack("<4i", 0, 0, 0, 1), gstr(name), nv, f4(P)]
    out += [b"\x01", nv, f4(N), b"\x01", nv, f4(UV), b"\x00", b"\x01", nv, f4(tangents(P, N, UV, T)), b"\x00"]
    out += [struct.pack("<2i", 1, T.size), T.astype("<u4").tobytes(), b"\x00"]
    return gzip.compress(b"".join(out), 5)


def cube_info(me):
    """For a plain unit cube: (half u, half v, object axes of u and v) per face, else None."""
    P, UV, N = me["P"], me["UV"], me["N"]
    if len(P) != 24 or len(me["subs"]) != 1 or len(me["subs"][0]) != 36 or np.abs(np.abs(P) - 0.5).max() > 1e-3:
        return None
    ax = np.abs(N).argmax(1)
    if np.abs(np.abs(N).max(1) - 1).max() > 0.02:
        return None
    out = []
    for a, (ua, va) in enumerate(((2, 1), (0, 2), (0, 1))):
        for s in (1, -1):
            i = np.nonzero((ax == a) & (N[:, a] * s > 0))[0]
            if len(i) != 4 or np.abs(P[i, a] - s * 0.5).max() > 1e-3:
                return None
            u, v = UV[i, 0], UV[i, 1]
            hu, hv = (u.max() - u.min()) / 2, (v.max() - v.min()) / 2
            # the texture must run along the usual axes, otherwise only the exact mesh keeps the look
            if np.abs(np.abs(u - u.mean()) - hu).max() > 1e-3 + hu * .01 or np.abs(np.abs(v - v.mean()) - hv).max() > 1e-3 + hv * .01:
                return None
            if hu > 1e-6 and abs(np.corrcoef(P[i, ua], u)[0, 1]) < .99 or hv > 1e-6 and abs(np.corrcoef(P[i, va], v)[0, 1]) < .99:
                return None
            out.append((hu, hv, ua, va))
    return out


def cube_uv(info, scale):
    """Editor UV settings that reproduce a cube's texture size: (uvMode, tile, u, v) or None."""
    s = [abs(x) for x in scale]
    r = [s[a] / (2 * h) for hu, hv, ua, va in info for h, a in ((hu, ua), (hv, va)) if h > 1e-6]
    if len(r) == 12 and max(r) - min(r) < 0.02 * max(r):
        return 1, sum(r) / 12, 1.0, 1.0
    us, vs = [2 * i[0] for i in info], [2 * i[1] for i in info]
    if max(us) - min(us) < 1e-3 + 0.01 * max(us) and max(vs) - min(vs) < 1e-3 + 0.01 * max(vs):
        return 0, None, sum(us) / 6, sum(vs) / 6
    return None


def safe(s, fallback="Map"):
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", s).strip(" .")[:80].strip(" .")
    return fallback if not s or re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", s) else s


def image_file(blob, linear, log):
    """(extension, bytes). Normal maps saved in Unity's packed form are turned back into ordinary ones."""
    if linear and Image and blob[:4] == b"\x89PNG":
        im = Image.open(io.BytesIO(blob))
        if im.mode == "RGBA":
            a = np.asarray(im).astype(np.float32)
            if a[..., 0].mean() > 250 and a[..., 2].mean() > 250:
                x, y = a[..., 3] / 127.5 - 1, a[..., 1] / 127.5 - 1
                z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
                b = io.BytesIO()
                Image.fromarray(((np.stack([x, y, z], -1) + 1) * 127.5).round().astype(np.uint8)).save(b, "PNG")
                return ".png", b.getvalue()
    return (".jpg" if blob[:2] == b"\xff\xd8" else ".png"), blob


def convert(path, outroot, log=print):
    title = safe(os.path.splitext(os.path.basename(path))[0])
    log(f"{title}")
    m = read_map(path, log)
    os.makedirs(outroot, exist_ok=True)
    name, k = title, 2
    while os.path.exists(os.path.join(outroot, name)):
        name, k = f"{title} ({k})", k + 1
    tmp = os.path.join(outroot, name)
    os.mkdir(tmp)
    try:
        stats = write_project(m, name, tmp, log)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)      # only the folder created just above
        raise
    log("  " + ", ".join(f"{v} {k}" for k, v in stats.items() if v))
    log(f"  Saved: {tmp}")
    return tmp


def write_project(m, name, root, log):
    A = lambda *p: os.path.join(root, "assets", *p)
    for s in ("materials", "models", "sounds", "textures"):
        os.makedirs(A(s))
    with open(os.path.join(HERE, "template.json"), encoding="utf-8") as f:
        tpl = json.load(f)
    proj, base = tpl["project"], tpl["object"]
    names, objs = [], []

    def put(path, data):
        with open(path, "wb") as f:
            f.write(data)

    # textures and materials
    tref = []
    for i, (linear, ref, blob) in enumerate(m["tex"]):
        if blob:
            ext, data = image_file(blob, linear, log)
            put(A("textures", f"tex_{i:03d}{ext}"), data)
            tref.append(f"tex_{i:03d}")
        else:
            tref.append(ref)
    get = lambda t, k: tref[t[k][0]] if k in t and 0 <= t[k][0] < len(tref) else ""
    mids = []
    for i, (kw, col, flo, tex) in enumerate(m["mats"]):
        mid = f"mat_{i:03d}"
        alb = "_BaseMap" if get(tex, "_BaseMap") else "_MainTex"
        so = tex.get(alb, (0, (1.0, 1.0, 0.0, 0.0)))[1]
        glow = "_EMISSION" in kw
        ref = get(tex, alb)
        label = f"Material {i}" + (f" ({ref[5:].lstrip('@').split('/')[0]})" if ref.startswith("base:") else "")
        mat = {"id": mid, "name": label, "baseColor": rgba(col.get("_BaseColor", (1.0, 1.0, 1.0, 1.0))), "albedoTex": ref,
               "metallic": 0.0, "smoothness": flo.get("_Smoothness", 0.0), "metallicTex": "", "normalTex": get(tex, "_BumpMap"),
               "normalScale": flo.get("_BumpScale", 1.0), "normalFromAlbedo": False, "normalBumpiness": 1.0, "normalSharp": False,
               "variantOf": "", "grayscale": False, "occlusionTex": "", "occlusionStrength": 1.0,
               "emissionColor": rgba(col.get("_EmissionColor", (0.0, 0.0, 0.0, 1.0)) if glow else (0.0, 0.0, 0.0, 1.0)),
               "emissionTex": get(tex, "_EmissionMap") if glow else "",
               "tiling": {"x": so[0], "y": so[1]}, "offset": {"x": so[2], "y": so[3]},
               "alphaClip": flo.get("_AlphaClip", 0) > .5, "cutoff": flo.get("_Cutoff", .5), "transparent": flo.get("_Surface", 0) > .5,
               "doubleSided": flo.get("_Cull", 2) < 1, "growGrass": False, "grassMix": "", "flatShade": False, "surfaceId": ""}
        put(A("materials", mid + ".gbmat"), json.dumps(mat, ensure_ascii=False, indent=4).encode("utf-8"))
        names.append({"key": "material:" + mid, "name": label})
        mids.append(mid)

    def new(kind, nm, pos, eul, scale=(1, 1, 1), **kw):
        o = copy.deepcopy(base)
        o.update(name=nm, pos=vec(pos), euler=eul, scale=vec(scale), kind=kind)
        if kind not in ("shape", "content"):
            o.update(uvMode=0, worldTileSize=2.0, hasRenderer=False, materialIds=[], flatShaded=False, hasCollider=False)
        o.update(kw)
        objs.append(o)
        return o

    # geometry
    log(f"  Writing {len(m['objs'])} objects")
    cubes = [cube_info(me) for me in m["meshes"]]
    done, n_shape, n_model, n_empty = {}, 0, 0, 0
    for o in m["objs"]:
        if not 0 <= o["mesh"] < len(m["meshes"]):
            n_empty += 1
            continue
        me, fl = m["meshes"][o["mesh"]], o["flags"]
        ids = ["$proj:" + mids[i] if 0 <= i < len(mids) else "" for i in o["mats"]]
        see, hit = bool(fl & 1), bool(fl & 16)
        trig = not see and not hit and bool(fl & 32)            # invisible trigger volumes
        kw = dict(materialIds=ids, rendererEnabled=see, shadowCasting=1 if fl & 2 else 0, receiveShadows=bool(fl & 4),
                  hasCollider=hit or trig, colliderTrigger=trig,
                  surface=m["phys"][o["phys"]] if 0 <= o["phys"] < len(m["phys"]) else "")
        uv = cube_uv(cubes[o["mesh"]], o["scale"]) if cubes[o["mesh"]] else None
        if uv:
            kw.update(shape=0, uvMode=uv[0], worldTileSize=uv[1] or 1.0, uvScale={"x": uv[2], "y": uv[3]})
            new("shape", o["name"], o["pos"], euler(o["quat"]), o["scale"], **kw)
            n_shape += 1
            continue
        if not any(len(s) for s in me["subs"]):
            n_empty += 1
            continue
        parts = {}                      # one model per material, see model_pack
        for si, tri in enumerate(me["subs"]):
            if len(tri):
                parts.setdefault(ids[si] if si < len(ids) else "", []).append(si)
        for num, (mat, sis) in enumerate(parts.items(), 1):
            key = (o["mesh"], tuple(sis))
            label = (o["name"] or f"Model {o['mesh']}") + (f" part {num}" if len(parts) > 1 else "")
            if key not in done:
                mdir = f"mesh_{o['mesh']:08x}{len(done):08x}"
                os.makedirs(A("models", mdir))
                put(A("models", mdir, "model.gbpack"), model_pack(name, label, me, np.concatenate([me["subs"][x] for x in sis])))
                names.append({"key": "model:" + mdir, "name": label})
                done[key] = mdir
            kw["materialIds"] = [mat]
            new("content", label, o["pos"], euler(o["quat"]), o["scale"], contentId="$proj:" + done[key], uvMode=0, flatShaded=False, **kw)
            n_model += 1

    # built-in props, lights, mirrors, spawns, water
    for cid, label, pos, quat, scale in m["props"]:
        new("entity", label, pos, euler(quat), scale, contentId=cid)
    for nm, typ, f in m["lights"]:
        new("light", nm, f[0:3], look_euler(f[3:6], f[6:9]), lightType=typ, lightColor=rgba(f[9:12]), lightIntensity=f[12],
            lightRange=f[13], spotAngle=f[14])
    for nm, pos, quat, scale, far, focus, sh in m["mirrors"]:
        new("mirror", nm, pos, euler(quat), scale, mirrorMaxDistance=far, mirrorFocusDistance=focus, mirrorReflectShadows=sh)
    for nm, pos, quat, team in m["spawns"]:
        new("spawn", nm, pos, euler(quat), spawnTeam=team)
    for nm, pos, quat, size, _ in m["water"]:
        new("water", nm, pos, euler(quat), size)

    # sounds
    clip = []
    used = set()
    for i, (nm, rate, ns, data) in enumerate(m["clips"]):
        cid = safe(nm, f"sound_{i}")
        while cid.lower() in used:
            cid += "_"
        used.add(cid.lower())
        pcm = adpcm(data, ns).astype("<f4")
        pcm[-2:] = 0                    # keeps the file valid whether the 8 zero bytes belong before or after the samples
        pcm = pcm.tobytes()
        os.makedirs(A("sounds", cid))
        put(A("sounds", cid, "sound.gbpack"), gzip.compress(b"".join([
            b"GBPK", struct.pack("<i", 1), gstr("$proj"), gstr(name), struct.pack("<2i", 0, 1), gstr(cid),
            struct.pack("<5i", 1, rate, len(pcm), 0, 0), pcm]), 5))
        clip.append("$proj:" + cid)
    cref = lambda i: clip[i] if 0 <= i < len(clip) else ""
    for nm, pos, quat, ci, (vol, blend, near, far), (loop, awake, on) in m["audio"]:
        new("audio", nm, pos, euler(quat), audioClipId=cref(ci), volume=vol, spatialBlend=blend, minDistance=near,
            maxDistance=far, loop=bool(loop), playOnAwake=bool(awake), audioEnabled=bool(on))
    if m["amb"]:
        a = m["amb"]
        proj["amb"].update(zip(("dayClearId", "dayStormId", "nightClearId", "nightStormId", "highAirId"), map(cref, a["clips"])))
        proj["amb"].update(baseVolumeScale=a["vol"][0], highAirVolumeScale=a["vol"][1], deriveFromEnclosure=a["derive"],
                           indoorCutoffHz=a["cut"], windDucksIndoors=a["duck"])

    # sky
    if m["env"]:
        e, E = m["env"], proj["env"]
        E.update({k: v for k, v in e.items() if k in E})
        live = dict(zip(e["skyScalarNames"], e["skyScalarValues"]))
        live.update(timeOfDay=e["timeOfDay"], animate=float(e["animate"]), dayLengthSeconds=e["dayLength"], northYaw=e["northYaw"],
                    controlAmbient=float(e["controlAmbient"]), controlFog=float(e["controlFog"]),
                    controlReflections=float(e["controlReflections"]), reflectionResolution=float(e["reflectionResolution"]))
        for s in E["sky"]["state"]:
            s["v"] = live.get(s["n"], s["v"])

    proj.update(mapVersion=m["mapVersion"], description=m["description"], creator=m["creator"], preferredPlayers=m["players"],
                tags=m["tags"], iconBase64=base64.b64encode(m["icon"]).decode(), borderAuthored=False, borderOn=False, objects=objs)
    put(A("names.json"), json.dumps({"items": names}, ensure_ascii=False).encode("utf-8"))
    put(os.path.join(root, "project.gbproj"), json.dumps(proj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    fixed = sum(me["fixed"] for me in m["meshes"])
    return {"editable cubes": n_shape, "model objects": n_model, "unique models": len(done), "materials": len(mids),
            "built-in props": len(m["props"]), "lights": len(m["lights"]), "mirrors": len(m["mirrors"]), "sounds": len(clip),
            "sound sources": len(m["audio"]), "spawns": len(m["spawns"]), "water": len(m["water"]),
            "objects skipped (no geometry)": n_empty, "meshes with rebuilt normals": fixed}


# ------------------------------------------------------------------ window
def window():
    import queue
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk
    w = tk.Tk()
    w.title("GBMap Converter")
    w.geometry("760x560")
    w.minsize(560, 420)
    maps, out, q = [], tk.StringVar(value=os.path.join(DATA, "projects")), queue.Queue()
    fr = ttk.Frame(w, padding=12)
    fr.pack(fill="both", expand=True)
    ttk.Label(fr, text="Choose maps to convert (Ctrl or Shift selects several)").pack(anchor="w")
    box = ttk.Frame(fr)
    box.pack(fill="both", expand=True, pady=6)
    lb = tk.Listbox(box, selectmode="extended", activestyle="none")
    sb = ttk.Scrollbar(box, command=lb.yview)
    lb.config(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    lb.pack(side="left", fill="both", expand=True)

    def add(files):
        for f in files:
            f = os.path.normpath(f)
            if f not in maps:
                maps.append(f)
                lb.insert("end", os.path.basename(f))

    for base in ("maps", "workshop"):
        for dp, _, fs in os.walk(os.path.join(DATA, base)):
            add(os.path.join(dp, f) for f in sorted(fs) if f.lower().endswith(".gbmap"))
    row = ttk.Frame(fr)
    row.pack(fill="x")
    ttk.Label(row, text="Projects folder").pack(side="left")
    ttk.Entry(row, textvariable=out).pack(side="left", fill="x", expand=True, padx=6)
    ttk.Button(row, text="Change", command=lambda: out.set(filedialog.askdirectory(initialdir=out.get()) or out.get())).pack(side="left")
    row = ttk.Frame(fr)
    row.pack(fill="x", pady=8)
    ttk.Button(row, text="Add map files", command=lambda: add(filedialog.askopenfilenames(filetypes=[("GoreBox maps", "*.gbmap")]))).pack(side="left")
    go = ttk.Button(row, text="Convert")
    go.pack(side="right")
    log = scrolledtext.ScrolledText(fr, height=11, state="disabled", wrap="word")
    log.pack(fill="both")

    def run(files, dest):
        for f in files:
            try:
                convert(f, dest, q.put)
            except Exception as e:
                q.put(f"  FAILED: {e}")
        q.put(None)

    def start():
        files = [maps[i] for i in lb.curselection()]
        if not files:
            messagebox.showinfo("GBMap Converter", "Select at least one map first.")
            return
        go.config(state="disabled")
        threading.Thread(target=run, args=(files, out.get()), daemon=True).start()

    def poll():
        while not q.empty():
            s = q.get()
            log.config(state="normal")
            log.insert("end", ("Done. Open the project in the GoreBox 27 map editor.\n" if s is None else s + "\n"))
            log.see("end")
            log.config(state="disabled")
            if s is None:
                go.config(state="normal")
        w.after(100, poll)

    go.config(command=start)
    poll()
    w.mainloop()


def main():
    for s in (sys.stdout, sys.stderr):
        if s and hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Convert GoreBox 27 .gbmap files into .gbproj projects")
    ap.add_argument("maps", nargs="*")
    ap.add_argument("--out", default=os.path.join(DATA, "projects"), help="projects folder")
    ap.add_argument("--debug", action="store_true", help="show full error details")
    a = ap.parse_args()
    if not a.maps:
        return window()
    bad = 0
    for f in a.maps:
        try:
            convert(f, a.out)
        except Exception as e:
            bad += 1
            print(f"  FAILED: {e}")
            if a.debug:
                traceback.print_exc()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
