#!/bin/bash
# Check: re-run inference of the saved reference checkpoint on the full test sets (needed by subset shortcuts) and confirm it reproduces the reference artifact.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/sandbox.sh"
rt_ref_dump
python - "$RT_TMP/artifacts/ref_dg_sub7.npz" "$RT_ROOT/results/cifar10_csf/artifacts.npz" "$HERE/rebuild_check.json" <<'PY'
import json, sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
out = {}
for s in ["test", "near", "mid"]:
    out[s] = {
        "labels_equal": bool((a[f"{s}_labels"] == b[f"{s}_labels"]).all()),
        "max_abs_logit_diff": float(np.abs(a[f"{s}_logits"] - b[f"{s}_logits"]).max()),
        "pred_agreement": float((a[f"{s}_logits"][:, :10].argmax(1) == b[f"{s}_logits"][:, :10].argmax(1)).mean()),
        "max_abs_score_diff_per_column": {str(n): float(np.abs(a[f"{s}_scores"][:, i] - b[f"{s}_scores"][:, i]).max())
                                          for i, n in enumerate(a[f"{s}_score_names"]) if not str(n).startswith("global_proj_")},
    }
json.dump(out, open(sys.argv[3], "w"), indent=2, sort_keys=True)
print(json.dumps({s: {k: v for k, v in o.items() if k != "max_abs_score_diff_per_column"} for s, o in out.items()}))
PY
cp "$RT_TMP/artifacts/ref_dg_meta.json" "$HERE/ref_dg_meta.json"
rt_hidden_test "$HERE" "$RT_TMP/artifacts/ref_dg_sub7.npz"
