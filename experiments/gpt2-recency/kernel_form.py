"""K1 of DESIGN.md: which form does the decay of a head have?
usage: kernel_form.py halves DATADIR HALVES.npz      (mean profile of each head on each half of the texts, from the raw files of run.py)
       kernel_form.py fit HALVES.npz OUT.json"""
import sys, json, glob, numpy as np
from scipy.optimize import least_squares
K, D = 1.5, np.arange(1, 256).astype(float)


def halves(data, out):
    fit = set(json.load(open(f'{data}/meta.json'))['fit']); o = {}
    for c in ('text', 'shuffled', 'untrained'):
        P = [np.load(f)['p1'] for f in sorted(glob.glob(f'{data}/{c}_*.npz')) if not (c == 'text' and int(f[-7:-4]) in fit)]
        for h in (0, 1): o[f'{c}_{h}'] = np.mean(P[h::2], 0, dtype='f8')[..., :256].astype('f4')
        print(c, len(P[0::2]), len(P[1::2]))
    np.savez_compressed(out, **o)


def shape(form, g):
    """log of the decaying factor, equal to 0 at distance 0; g is the logarithm of alpha, p or m"""
    x = np.exp(g)
    if form == 'kernel': return -K * (np.logaddexp(x * D / 2, -x * D / 2) - np.log(2))
    return -x * np.log(D) if form == 'power' else -x * D


def curve(form, th):
    """th: log C and log of the rate, then log b, or the second exponential"""
    a = th[0] + shape(form if form != 'two' else 'exponential', th[1])
    return np.exp(np.logaddexp(a, th[2] if form != 'two' else th[2] + shape('exponential', th[3])))


def fit(form, p, log):
    lo, hi = (np.log(1e-5), np.log(20.)); s = 1 / p.std(); best = None
    f = (lambda th: np.log(curve(form, th)) - np.log(p)) if log else (lambda th: (curve(form, th) - p) * s)
    rates = dict(kernel=(.01, .05, .3, 2), power=(.3, .8, 1.5, 3), exponential=(.005, .03, .2, 1), two=(.03, .2, 1))[form]
    starts = [[np.log(p[0]), np.log(r), np.log(p.min() * q + 1e-12)] for r in rates for q in (.9, 1e-2)] if form != 'two' else \
             [[np.log(p[0]), np.log(r), np.log(p[20]), np.log(r * q)] for r in rates for q in (.03, .2)]
    B = ([-40, lo, -40], [10, hi, 1]) if form != 'two' else ([-40, lo, -40, lo], [10, hi, 10, hi])
    for x in starts:
        h = least_squares(f, np.clip(x, np.array(B[0]) + 1e-6, np.array(B[1]) - 1e-6), bounds=B, x_scale='jac', max_nfev=400)
        if best is None or h.cost < best.cost: best = h
    return best.x


def main(src, out):
    z = np.load(src); forms = ('kernel', 'power', 'exponential', 'two'); R = {}
    for c in ('text', 'shuffled', 'untrained'):
        R[c] = {}
        for log in (True, False):
            H = []
            for l in range(12):
                for h in range(12):
                    a, b = (np.maximum(z[f'{c}_{i}'][l, h, 1:].astype(float), 1e-12) for i in (0, 1)); r = dict(layer=l, head=h)
                    for f in forms:
                        th = fit(f, a, log); q = curve(f, th); e = ((np.log(q) - np.log(b)) ** 2).mean() if log else ((q - b) ** 2).mean()
                        v = np.log(b).var() if log else b.var(); r[f] = dict(R2=round(1 - e / v, 4), parameters=np.exp(th).tolist())
                    H.append(r)
            e = np.array([[1 - r[f]['R2'] for f in forms] for r in H]); w = e.argmin(1)
            R[c]['log p' if log else 'p'] = dict(wins={f: int((w == i).sum()) for i, f in enumerate(forms)},
                wins_without_two_exponentials={f: int((e[:, :3].argmin(1) == i).sum()) for i, f in enumerate(forms[:3])},
                kernel_better_than={f: int((e[:, 0] < e[:, i]).sum()) for i, f in enumerate(forms) if i},
                median_R2={f: round(float(np.median(1 - e[:, i])), 3) for i, f in enumerate(forms)}, heads=H)
            print(c, 'log p' if log else 'p', {k: v for k, v in R[c]['log p' if log else 'p'].items() if k != 'heads'}, flush=True)
    json.dump(R, open(out, 'w'))


if __name__ == '__main__': (halves if sys.argv[1] == 'halves' else main)(*sys.argv[2:])
