"""Train on SIMULATED data only: CNN (jamming), random forest on statistics (jamming), logistic regression (spoofing).
All choices are made on the simulated validation set. CPU, 3 threads."""

import sys, pathlib, time, json, copy, pickle, numpy as np, torch

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from rfi import core as c, gnss as g

torch.set_num_threads(3)
torch.manual_seed(0)
D = ROOT / "data/sim"
M = ROOT / "models"
M.mkdir(exist_ok=True)
tr, va = np.load(D / "jam_train.npz"), np.load(D / "jam_val.npz")
y, yv = tr["y"], va["y"]
rf = RandomForestClassifier(300, min_samples_leaf=5, n_jobs=3, random_state=0).fit(tr["F"], y)
pickle.dump(rf, open(M / "forest.pkl", "wb"))


def pd(s, y):
    return float((s[y > 0] > c.threshold(s[y == 0])).mean()), float(roc_auc_score(y > 0, s))


rs = 1 - rf.predict_proba(va["F"])[:, 0]
print("forest  val Pd@1%%FA %.3f AUC %.3f" % pd(rs, yv))
S, Sv = tr["S"].astype(np.float32), va["S"].astype(np.float32)
net = c.SpecCNN(len(g.JAM))
print("CNN parameters", sum(p.numel() for p in net.parameters()))
E, B = 14, 64
opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, E * (len(y) // B))
best = (9,)
gen = np.random.default_rng(0)
t = time.time()
lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.02)
for e in range(E):
    net.train()
    o = gen.permutation(len(y))
    for i in range(len(y) // B):
        k = o[i * B : (i + 1) * B]
        x = S[k]
        if gen.random() < 0.5:
            x = x[:, ::-1].copy()  # mirrored spectrum is equally valid
        x = np.roll(x, gen.integers(256), 2)
        opt.zero_grad()
        L = lossf(net(torch.from_numpy(x)), torch.from_numpy(y[k]))
        L.backward()
        opt.step()
        sch.step()
    q = c.cnn_logits(net, Sv)
    vl = float(torch.nn.functional.cross_entropy(torch.from_numpy(q), torch.from_numpy(yv)))
    r = pd(c.detection_score(q), yv)
    if vl < best[0]:
        best = (vl, e, r, copy.deepcopy(net.state_dict()))
    print(f"epoch {e} val loss {vl:.3f} Pd@1%FA {r[0]:.3f} AUC {r[1]:.3f} {time.time() - t:.0f}s", flush=True)
torch.save(best[3], M / "cnn.pt")
z = np.load(D / "spoof.npz")
F = g.spoof_features(z["R"])
lr = make_pipeline(StandardScaler(), LogisticRegression()).fit(F[:600], z["y"][:600])
pickle.dump(lr, open(M / "spoof_lr.pkl", "wb"))
s = lr.decision_function(F[600:])
print("spoof LR sim held-out Pd@1%%FA %.3f AUC %.3f" % pd(s, z["y"][600:]))
print(dict(zip(g.SPOOF_FEATURES, lr[-1].coef_[0].round(2))))
