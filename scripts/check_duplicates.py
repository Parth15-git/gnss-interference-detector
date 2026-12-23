"""Leakage check: do two 'different' published recordings contain the same samples? Writes results/duplicates.json."""

import pathlib, json, numpy as np

ROOT = pathlib.Path(__file__).parents[1]
seen, dup = {}, {}
fs = sorted((ROOT / "data/tuni").glob("*.npz")) + sorted((ROOT / "data/links").glob("*.npy"))
for f in fs:
    x = np.load(f)
    parts = x["x"][:, :4000] if f.suffix == ".npz" else np.asarray(x[:40000])[None]
    for p in parts:
        k = hash(p.tobytes())
        if k in seen and seen[k] != f.stem:
            dup.setdefault(f"{seen[k]} = {f.stem}", 0)
            dup[f"{seen[k]} = {f.stem}"] += 1
        seen.setdefault(k, f.stem)
print(len(fs), "recordings; shared snapshots:", dup or "none")
json.dump(dup, open(ROOT / "results/duplicates.json", "w"))
