# GBMap Converter

Turns GoreBox 27 maps (`.gbmap`) into projects (`.gbproj`) that you can open and edit in the in-game map editor.

This is an unofficial fan tool. It is not made or endorsed by F2Games.

## Setup (once)

1. Install [Python](https://www.python.org/downloads/) 3.9 or newer. On the first installer screen, tick **Add python.exe to PATH**.
2. Open Command Prompt and run:

   ```
   python -m pip install numpy pillow
   ```

3. Download this project (**Code > Download ZIP**) and extract it. Keep all the files together.

Windows only. `numpy` is required. `pillow` is optional; without it some bump textures can look wrong.

## Convert a map

1. Double-click **GBMap Converter.bat**. Your installed maps are listed automatically. (everyone is welcome to look all through the code if you're worried about anything malicious)
2. Click a map, or hold Ctrl to pick several.
3. Click **Convert** and wait for "Done".
4. In GoreBox 27, open the Map Editor and open the project with the map's name.

You can also drag `.gbmap` files onto the `.bat`, or use the command line:

```
python gbmap2gbproj.py "My Map.gbmap" --out "C:\some\folder"
```

The original map is never changed, and existing projects are never overwritten. Converting a map twice gives you a second copy, such as `My Map (2)`.

## What gets converted

| Converted | Notes |
|---|---|
| Cubes | Normal, editable editor shapes |
| Other geometry | Models you can move, scale and re-material. Models with several materials are split into parts |
| Materials, textures, sky | Colors, bump maps, glow and transparency are kept. If the sky can't be read, the editor's default sky is used |
| Point and spot lights | Keep their position, color, brightness, range and spot angle |
| Built-in props, mirrors, water, sounds, team spawns | Placed where they were in the map. Sounds keep their volume, range and loop settings, and spawns keep their team |

| Not fully converted | What happens |
|---|---|
| Terrain | Comes in as solid models, so it can't be sculpted |
| Teleporters, sensors, TVs and similar | Placed with default settings |
| Grass, ambience zones, distant scenery, navigation data, shine maps, map border | Left out |

## Good to know

- Checked on map format versions 45 to 52 (16 maps). A game update may change the format.
- Maps with thousands of objects can take a while to open in the editor. Save your work first.
- If a map fails, open an issue with the map's name and the output of `python gbmap2gbproj.py "map.gbmap" --debug`.

## Please respect map makers

Maps belong to the people who made them. Use converted maps to learn and to play privately, and get the creator's permission before you publish an edited version.

## License

[GPL-3.0](LICENSE). You can use, change and share this tool. If you share a changed version, it has to stay open source under the same license.

This covers the converter only, not GoreBox 27 or anyone's maps.

## Credits

Notes on the `.gbpack` and `.gbmat` files come from [gorebox-gbmap-converter](https://github.com/NALANYB/gorebox-gbmap-converter) by NALANYB (MIT license).
