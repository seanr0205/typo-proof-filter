"""Fit the filter on the public data and save it where the command line tool looks for it."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
import data                          # noqa: E402
from typoproof import Filter         # noqa: E402

bad, ok, calib, _, _ = data.splits()
f = Filter().fit(bad + ok, [1] * len(bad) + [0] * len(ok)).calibrate(calib, 0.02)
out = ROOT / "model.json.gz"
f.save(out)
print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")
