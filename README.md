# pcbscan

> **Text:** written by Claude, not yet fact-checked by the maintainer.\
> **Code:** AI-generated, tested by trying it on one real board scan plus a few unit tests, not reviewed line by line.

Reverse engineering an old board in KiCad usually means placing the scan as a reference image and then drawing every track by hand on top of it. pcbscan takes over the drawing part: it finds the copper in the scan and writes it into the board as real tracks (lines and arcs, with a width), connected to the pads that are already placed, and optionally with nets.

![pcbscan GUI: detected copper in green, tracks in red, pads in blue, free ends in yellow, an excluded area in red](docs/screenshot.png)

## Status

Work in progress, grown out of one job rather than planned.

- Tried on one board so far: the solder side of a 1970s core memory driver board, scanned at 1200 dpi (tinned tracks on green substrate). On that scan about 95 % of the detected copper ends up covered by tracks. The default parameters come from that scan; for other scans they are a starting point, nothing more.
- The component side of the same board has not been tried yet. Components, shadows and solder mask will make detection harder. The idea is to cover components with the exclude brush; whether the threshold approach is good enough there is open.
- KiCad 10 only (file format 20260206, nets referenced by name). Older formats with net numbers are not supported when writing nets.
- Linux only so far (GNOME/Wayland). Nothing in it is Linux-specific on purpose, but it has not been run elsewhere.

What comes out is a draft to clean up, not a finished layout: gaps in the scan stay gaps, and some tracks need to be nudged.

## Installation

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/mad-sol-dev/pcbscan.git
cd pcbscan
uv sync
```

Dependencies: numpy, scipy, scikit-image, opencv-python-headless, pillow, PySide6. The headless OpenCV build is deliberate; the regular one ships its own Qt plugins that clash with PySide6.

## Usage

```bash
uv run pcbscan gui project.json                       # GUI
uv run pcbscan run project.json                       # compute and export without the GUI
uv run pcbscan init project.json --scan scan.png --board board.kicad_pcb --layer B.Cu
```

A new project can also be created from the GUI (New …).

### What the board needs

The scan has to be embedded in the KiCad board as a reference image, aligned over the footprints. pcbscan reads position, scale and orientation from it and works out by itself whether the image is embedded mirrored or rotated (a solder-side scan is usually mirrored). Without a reference image, the 2x3 matrix from scan pixels to board millimetres has to go into the project file by hand (`transform`).

Footprints don't have to be complete. Tracks that end at a hole without a pad in the board end at the detected pad position instead.

### Workflow

1. **Tune the copper detection.** The parameters under "Copper detection" act immediately on the green preview, which is computed for the visible area only. Threshold and green subtraction are usually enough.
2. **Mask.**
   - Exclude (red) for anything that looks like copper but isn't: components, logos, stand-offs, the scanner edge.
   - Connect (blue) for copper areas that belong to a pad, for example edge contacts. Tracks ending there are pulled onto the pad inside the area.
   - Left button paints, right button erases, Ctrl+Z undoes.
3. **Compute (F5).** A full board of 7000x7000 px takes about 30 s. The layers and the assessment panel then show how good the result is (see below).
4. **Export.** Writes a copy of the board with the tracks in a group called `pcbscan B.Cu` (or `F.Cu`), with nets if enabled. The input board stays untouched. Exporting again from a board that already contains that group replaces the group.

### Reading the assessment

- **Copper without track (orange):** detected copper that no track covers. Orange along a track means a connection is missing; orange on logos or component edges means an exclusion is missing.
- **Free ends (yellow):** track ends without a pad. Either a gap in the scan, or a hole with no pad or via in the board. If a board pad sits just next to it, a larger snap radius helps.
- **Pads:** filled = connected, dotted = nothing attached. Blue are pads and vias from the board, cyan are detected pads without a board pad.
- **Nets with only 1 pad:** mostly a track running to a hole that has no pad or via in the board yet.

## How it works

1. **Copper mask:** brightness minus the local background (median over a large window) minus the green tint, against a threshold; then opening, closing, filling small holes and dropping small islands. Blue wires are excluded by colour.
2. **Pads:** pads and vias from the board, plus template matching with a template averaged from those board pads.
3. **Tracks:**
   - Pad zones and connect areas are removed from the mask, the mask is smoothed and skeletonised.
   - The skeleton becomes a graph. Nodes close to pads are pulled onto the pad, spurs and isolated pieces are dropped.
   - The track between two pads or junctions becomes one chain with one width: the length-weighted median, rounded to the nearest width from a list.
   - Each chain is smoothed and fitted with lines and circular arcs, within a tolerance. By default the pieces join without kinks: each piece starts in the direction in which the previous one ends, so corners become radii. How far a piece reaches is chosen with one step of look-ahead, so that the next piece can still join tangentially. Only the last piece before a pad may bend slightly so it ends exactly at the pad centre.
4. **Nets:** union-find over track end points and pad/via copper, names in KiCad style, `Net-(R1-Pad1)`.

How it came about: the maintainer (@mad-sol-dev) was reverse engineering a core memory driver board and had the solder-side scan placed in KiCad with the footprints on top. As I understood it, the goal was not a perfect automatic layout but to stop drawing every track by hand. I first wrote the steps above as separate scripts against that one scan, checking intermediate images along the way, and then moved them into this package. The tangential fitting was added after the first version, because the freely fitted pieces met with small kinks that had to be fixed by hand in KiCad.

### Tangential vs. free fitting

On the board described above, with default parameters:

| | free | tangential (default) |
|---|---|---|
| Elements | 1494 | 2388 |
| of which arcs | 995 | 1876 |
| Joints with a kink > 5° | 935 | 86 |
| Copper covered | 95.5 % | 95.5 % |
| Time | 15 s | 28 s |

The remaining kinks sit at pad entries and at places where no tangential piece fits. Long, nearly straight runs often become arcs with a large radius (up to 60 mm). A smaller "Max. radius" turns them into lines but increases the element count noticeably (3172 at 15 mm).

## Project file

JSON, paths relative to the project file. The masks are PNG files next to it, at scan resolution, white = set.

```json
{
  "scan": "scan_bottom.png",
  "board": "board.kicad_pcb",
  "layer": "B.Cu",
  "transform": null,
  "detect": { "threshold": 22.0, "...": "..." },
  "tracks": { "tolerance_mm": 0.056, "tangential": true, "...": "..." },
  "masks": { "exclude": "bottom_exclude.png", "connect": "bottom_connect.png" },
  "output": "",
  "nets": true
}
```

`transform: null` means: derive it from the reference image in the board. An empty `output` means `<board>_pcbscan.kicad_pcb`. Project files from the first, German-language version (keys like `erkennung`, `schwelle`) still load.

## Limits

- Only the copper preview is live; tracks need a full computation.
- Gaps in the scan (corrosion, specular highlights) are not bridged. They show up as free ends.
- Nets are assigned once on export. "Update PCB from Schematic" will overwrite them later.
- The parser assumes the board file was written by KiCad itself and does not handle arbitrary S-expression formatting.
- Memory: the scan is held several times; for 50 megapixels, roughly 1–2 GB.

## Development

```bash
uv run pytest
```

```
pcbscan/
├── cli.py       # pcbscan gui | run | init
├── gui.py       # PySide6 GUI
├── project.py   # project file, session, assessment, export
├── detect.py    # copper mask, pad detection
├── tracks.py    # skeleton, graph, lines and arcs
├── nets.py      # net assignment
└── kicad.py     # reading/writing .kicad_pcb, transform from the reference image
```

## Licence

MIT, see [LICENSE](LICENSE).
