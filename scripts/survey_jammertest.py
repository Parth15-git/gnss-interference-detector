"""Read only the label tables of the Fraunhofer Jammertest 2025 HDF5 files (range requests)."""

import json, collections, numpy as np, h5py, requests, sys
from httprange import ConcatHttp

R = "FelixOtt94/FraunhoferIIS_Jammertest2025"
t = requests.get(f"https://api.github.com/repos/{R}/git/trees/master?recursive=1", timeout=60).json()["tree"]
g = collections.defaultdict(list)
for e in t:
    if e["path"].startswith("dataset/") and ".part-" in e["path"]:
        g[e["path"].split(".part-")[0]].append(e["path"])
print(len(g), "files")
out = {}
names = sorted(g)
if len(sys.argv) > 1:
    names = names[:: int(sys.argv[1])]
for k in names:
    f = ConcatHttp([f"https://media.githubusercontent.com/media/{R}/master/{p}" for p in sorted(g[k])])
    with h5py.File(f, "r") as h:
        L = h["label"][:] if "label" in h else None
        u, c = np.unique(L, axis=0, return_counts=True)
        print(
            k,
            {n: (d.shape, str(d.dtype), d.chunks, d.compression) for n, d in h.items()},
            "MB",
            round(f.nbytes / 1e6, 1),
            flush=True,
        )
        for a, b in zip(u, c):
            print("   ", a.tolist(), b)
        out[k] = dict(parts=sorted(g[k]), labels=[a.tolist() + [int(b)] for a, b in zip(u, c)])
json.dump(out, open("results/jammertest_labels.json", "w"))
