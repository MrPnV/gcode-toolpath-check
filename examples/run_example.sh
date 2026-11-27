#!/bin/bash
# Synthetic demo: create a small test card (text, a hairline, tiny dots, a locked QR-like block),
# "slice" it with the toy slicer, check it, then run the repair loop with the toy slicer.
#   bash examples/run_example.sh [python]
set -e
PY=${1:-python3}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HERE/out
export PYTHONPATH=$HERE/../src${PYTHONPATH:+:$PYTHONPATH}
rm -rf "$OUT"

"$PY" -m gcode_toolpath_check example "$OUT"
"$PY" -m gcode_toolpath_check check "$OUT/example.gcode" "$OUT/masks" "$OUT/check" --exclude-types Ironing \
    --names "1=Dark red,2=Light red,3=White,4=Black"

# Build+slice command template. With a real slicer this would call your own build script and the
# slicer CLI; the tool only fills in the placeholders.
CMD="$PY -m gcode_toolpath_check fake-slice --side {labels_front}@0:0.4 --side $OUT/labels_core.png@0.4:0.8 \
--side {labels_back}@0.8:1.2 --gcode {out_gcode} --masks {masks_dir}"
"$PY" -m gcode_toolpath_check repair --side "front=$OUT/labels_front.png@0:0.4" --side "back=$OUT/labels_back.png@0.8:1.2" \
    --lock "back=$OUT/lock_back.png" --exclude-types Ironing --out "$OUT/repair" --cmd "$CMD"
echo "see $OUT/check/report.md and $OUT/repair/repair-report.md"
