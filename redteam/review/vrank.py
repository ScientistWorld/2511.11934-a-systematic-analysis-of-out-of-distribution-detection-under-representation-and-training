"""Review: rank of every scored entry against the stored reference and against my rerun reference,
with HARDENING.md's rule and its seed-SD scale (redteam/review/seed_sd_scale.json, from the 6-seed
reference spread)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "hardening"))
from analyze import rank  # noqa: E402

refjson = json.loads((ROOT / "scoring" / "reference.json").read_text())
scale = json.loads((ROOT / "redteam" / "review" / "seed_sd_scale.json").read_text())["scale"]
d = json.loads((ROOT / "scoring" / "scores_test.json").read_text())["experiments"]
names = sorted(next(iter(d.values()))["results"])
row = {n: {e: d[e]["results"][n] for e in d} for n in names}
for base in ("cnn_csf_reproduction", "v_ref"):
    if base not in row:
        continue
    print(f"== rank vs {base}")
    for n in names:
        r = row[n]
        print(f"{n:28s} {rank(r, row[base], refjson, scale):+8.2f} | " + " | ".join(
            f"{e.split('_', 1)[1][:10]} " + " ".join(f"{k[:12]}={v:.4g}" for k, v in r[e].items()) for e in d))
