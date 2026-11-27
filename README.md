# gcode-toolpath-check

Check the **real toolpaths** of a multi-colour G-code against the **intended design**, and
repair the design locally where the slicer drops or thins out details.

Multi-colour prints made from flat artwork (cards, signs, labels, logos) often look fine in the
slicer preview and still lose details: tiny islands vanish, letter counters disappear, hairlines
turn into very thin "gap infill" that a 0.4 mm nozzle barely prints. `gtc` rasterises every
extrusion move of the G-code with its real line width and compares it, layer by layer and colour
by colour, with per-colour design masks.

```
gtc check  print.gcode masks/ report/        # what does the slicer really print?
gtc repair --side front=front.png@0:0.6 ...   # slice -> check -> fix only the problem spots -> repeat
```

## Install

```
pip install .            # numpy, scipy, scikit-image, pillow
pip install .[test]      # + pytest
```

Python 3.9+. No slicer is needed for the check, the tests or the synthetic example.

## Part A: check

```
gtc check PRINT.gcode MASKS_DIR OUT_DIR [--offset X Y] [--exclude-types Ironing] [--pixel 0.1]
```

**G-code**: OrcaSlicer / PrusaSlicer comments (`;Z:`, `;HEIGHT:`, `;WIDTH:`, `;TYPE:`) or Bambu Studio
comments (`; Z_HEIGHT:`, `; LAYER_HEIGHT:`, `; LINE_WIDTH:`, `; FEATURE:`), tool changes `T0..Tn`,
relative (M83) or absolute (M82) extrusion, G2/G3 arcs with I/J.

**Design masks**: one PNG per colour and height range, named `t{tool}_{idx}_{z0}_{z1}.png`
(non-zero = design). Tool `n` is printed by extruder `T(n-1)`; the mask is used for every layer
whose middle lies between `z0` and `z1` (mm). One pixel = `--pixel` mm (default 0.1). Row 0 is the
smallest Y; `--offset X Y` is the G-code position of pixel (0, 0). Without `--offset` the tool
aligns the centre of the first-layer paths (skirt/brim/prime tower ignored) with the centre of the
design footprint.

**Report** (`report.md`, `result.json`), per layer and colour:

| column | meaning |
|---|---|
| Covered | share of the design area that has a path of this colour |
| Missing | design area without a path (magenta in the images) |
| Overflow | path of this colour inside another colour, beyond `--tolerance` (0.1 mm) (cyan) |
| Holes | part area without any path (yellow) |
| Dropped details | connected design islands with less than 50 % own coverage: size, position, coverage |

plus very thin extrusions (width < `--thin`, 0.30 mm) with length per type, paths outside the part,
pauses (M600/M601/PAUSE/M0/M1/M400 U1), tool changes, highest Z and number of G2/G3 arcs.
Images: `layer-NN-zZ.png` per layer and `contact-sheet.png` (colour = path, magenta = missing,
cyan = overflow, yellow = hole, blue = empty).

Things that are *not* errors and are handled on purpose:

* **Ironing** runs over the whole top surface with a tiny width - leave it out with
  `--exclude-types Ironing`, otherwise it shows up as overflow and as thin paths.
* **Elephant-foot compensation** pulls the first layer in by ~0.15 mm at the outer outline. An outer
  band of `--edge-band` mm (0.2) is ignored for missing/holes on the first layer.
* Edge noise below ~0.15 mm is removed before measuring areas.

## Part B: repair loop

Input: one **label image** per design side (8-bit PNG, `0` = outside, `1..n` = colour/tool, same
pixel grid as the masks) and a **build+slice command template**. `gtc` never calls a slicer by
itself - your command turns the label images into a model, slices it and writes the masks:

```
gtc repair \
  --side front=front_labels.png@0:0.6 --side back=back_labels.png@1.4:2.0 \
  --lock back=qr_lock.png --offset 100 80 --exclude-types Ironing --out repair/ \
  --cmd "bash build_and_slice.sh {labels_front} {labels_back} {out_gcode} {masks_dir}"
```

Placeholders: `{labels_NAME}` for every `--side NAME=...`, `{out_gcode}` (where the G-code must be
written), `{masks_dir}` (where the build should write the `t*_*.png` masks; if it stays empty the
masks are derived from the label images). A typical script builds a 3MF from the labels and runs
the slicer CLI, e.g. `orca-slicer --slice 0 --outputdir OUT model.3mf`, then copies the plate G-code.

Each round: slice -> check -> repair **only at the reported spots** -> slice again.

1. **Dropped islands** are grown to `--min-width` (0.45 mm) into the surrounding colour if that
   colour stays at least `--min-width` wide and connected there; otherwise the island is handed to
   the nearest other colour (`scipy.ndimage.distance_transform_edt(..., return_indices=True)`).
2. **Thin-path zones** (extrusions < 0.30 mm, located from the G-code segments) - the narrow part of
   that colour is widened locally to `--min-width`, or merged into the neighbour if widening would
   make the neighbour too thin or cut it apart. If the colour is not narrow by itself (gap fill
   between perimeters), its local edge is nudged by one pixel.
3. **Locked regions** (`--lock NAME=mask.png`, e.g. QR codes) are never changed.

`score = w_dropped × dropped area (mm²) + w_thin × thin path length (mm) + w_holes × hole area (mm²)`
(defaults 1, 0.1, 0.02). A round is kept only if the score improves; otherwise it is reverted and
the loop stops (also after `--rounds`, default 5, or when nothing is left to repair).

Output: `repair-report.md` (before/after table, every change with position and action),
`before-contact-sheet.png`, `after-contact-sheet.png`, `changes_<side>.png` (changed pixels in
magenta), `best/labels_<side>.png`, and one `round-N/` folder per round with its own check report.

### Why only local repairs?

Measured on a real two-sided four-colour card (0.4 mm nozzle, Arachne walls):

* a **global morphological opening** (r = 0.2 mm) on all colours made things worse: it shrank
  letter counters into 0.7 mm islands that the slicer dropped entirely, and thin gap fill grew from
  34 to 54 mm;
* a **global "thin pixels to nearest colour"** pass (r = 0.15 mm) also made gap fill worse
  (66 -> 85 mm).

Arachne removes polygons below roughly (outer wall width / 2)² (~0.044 mm²) and very short single
lines, and a change in one colour always changes its neighbours. So every repair here is local,
checked against its neighbours, and verified by slicing again.

## Synthetic example (no slicer needed)

```
bash examples/run_example.sh            # or: gtc example out/ && gtc check out/example.gcode out/masks out/check
```

It draws a 30 × 19 mm two-sided test card from code (block letters, a 0.2 mm hairline, 0.3 mm dots,
a 0.7 mm bar with a 0.3 mm counter, a locked QR-like block), "slices" it with a **toy slicer**
(`gtc fake-slice`, only for demos/tests: drops islands < 0.044 mm² or thinner than 0.35 mm, writes
thin regions as gap infill, adds ironing on top) and runs the check and the repair loop. On this
example the loop brings the score from about 12.0 to 3.3 (dropped details 20 -> 2: the one dot
inside the locked block, counted on both of its layers, stays as it is).

## Tests

```
pytest
```

## Limitations

* Masks must be in the model's XY frame (no rotation/mirroring is applied, only an offset).
* Arcs are interpolated; extrusion moves with G0 are ignored.
* The toy slicer is not a model of any real slicer; use it only to exercise the tool.

## Deutsch (kurz)

`gtc check` vergleicht die echten Werkzeugwege einer Mehrfarben-G-Code-Datei Schicht für Schicht
mit Farbmasken des Entwurfs (`t{werkzeug}_{nr}_{z0}_{z1}.png`, 1 Pixel = 0,1 mm, Werkzeug n =
Extruder T(n-1)). Der Bericht zeigt Abdeckung, fehlende Flächen, Überlauf in fremde Farben, Löcher,
verschwundene Details (Inseln mit < 50 % Abdeckung), sehr schmale Bahnen (< 0,30 mm) und Bahnen
außerhalb des Teils, dazu Bilder je Schicht und ein Übersichtsblatt.

`gtc repair` arbeitet mit Label-Bildern (0 = außen, 1..n = Farbe) und einem eigenen Bau-und-Slice-
Befehl mit Platzhaltern. Je Runde: slicen, prüfen, nur an den gemeldeten Stellen reparieren
(Inseln auf Mindestbreite wachsen lassen oder an die nächste Farbe geben, schmale Stellen lokal
verbreitern oder zusammenführen, gesperrte Bereiche wie QR-Codes nie ändern). Eine Runde bleibt nur,
wenn der Punktwert besser wird. Globale Glättung hat sich in Messungen als schädlich erwiesen.

## License

MIT, see [LICENSE](LICENSE).
