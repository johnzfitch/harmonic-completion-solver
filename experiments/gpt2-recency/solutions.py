"""H2b of DESIGN.md: the share of the residual stream outside the solutions A + B y^(1-k), and the relative norm at k = 3/2.
usage: solutions.py WEIGHTS.bin DATADIR OUT.json [CONDITION,...]     (reads the token ids that run.py wrote and repeats the forward passes; about 15 minutes)"""
import sys, json, glob, numpy as np
from run import load, untrained, forward, L
W, DATA, OUT = sys.argv[1:4]
fit = set(json.load(open(f'{DATA}/meta.json'))['fit']); w = load(W); w0 = untrained(w, 0); a = np.log(100) / L; kappa = (1 - 1.5) * a
y = np.exp(-a * np.arange(L)[::-1]); y *= .01 / y[0]                    # recency 1/100 at the first position
Q = np.linalg.qr(np.stack([np.ones(L), y ** -.5], 1))[0]; out = json.load(open(OUT)) if len(sys.argv) > 4 else {}
for c in sys.argv[4].split(',') if len(sys.argv) > 4 else ('text', 'shuffled', 'untrained'):
    S = []
    for f in sorted(glob.glob(f'{DATA}/{c}_*.npz')):
        if c == 'text' and int(f[-7:-4]) in fit: continue
        X = forward(w0 if c == 'untrained' else w, np.load(f)['ids'].astype(int))[0].astype('f8'); n2 = (X ** 2).sum((1, 2))
        P = np.einsum('jm,ljd->lmd', Q, X); one = P[:, 0]; d = -(X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]) + kappa / 2 * (X[:, 2:] - X[:, :-2])
        S.append([1 - (P ** 2).sum((1, 2)) / n2, 1 - (one ** 2).sum(1) / n2, np.sqrt((d ** 2).sum((1, 2)) / (X[:, 1:-1] ** 2).sum((1, 2)))])
    m = np.median(S, 0); out[c] = dict(texts=len(S))
    for name, v in zip(('outside_solutions', 'outside_constants', 'relative_norm'), m):
        t = [v[:3].mean(), v[3:10].mean(), v[10:].mean()]
        out[c][name] = dict(by_layer=v.round(4).tolist(), first_three_middle_seven_last_three=np.round(t, 4).tolist(), trend=bool(t[2] < min(t[:2])))
    print(c, json.dumps(out[c]), flush=True); json.dump(out, open(OUT, 'w'), indent=1)
