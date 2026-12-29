"""Phase of the two leading singular modes of GPT-2 heads. GPT-2 has learned absolute positions and no RoPE.
usage: phase.py WEIGHTS.bin DATADIR OUT.json [first/parts]
`phase_pair_test` is the function of the same name in nak_diagnostics_v10 (core/diagnostics.py), unchanged in what it computes."""
import sys, json, numpy as np
from run import load, forward
W, D, OUT = sys.argv[1:4]
w = load(W); ids = np.load(f'{D}/ids.npz')['ids'].astype(int); meta = json.load(open(f'{D}/meta.json')); rng = np.random.default_rng(3)

def measure(u1, u2):
    a, b = u1 - u1.mean(), u2 - u2.mean(); f1, f2 = np.fft.rfft(a), np.fft.rfft(b); m1, m2 = abs(f1), abs(f2)
    pk = int(np.argmax(m1[1:] * m2[1:]) + 1); d = np.angle(f2[pk] * np.conj(f1[pk])); d = abs((d + np.pi) % (2 * np.pi) - np.pi)
    n = len(u1); dbl = np.where((np.arange(len(m1)) == 0) | ((n % 2 == 0) & (np.arange(len(m1)) == n // 2)), 1, 2)
    e = lambda m: float(dbl[pk] * m[pk] ** 2 / (dbl * m ** 2)[1:].sum())       # share of the energy (without the mean) at the common peak
    return dict(peak=pk, dphi_over_pi=float(d / np.pi), near=bool(abs(d - np.pi / 2) <= np.pi / 8), mag_sim=float(m1[1:] @ m2[1:] / (np.linalg.norm(m1[1:]) * np.linalg.norm(m2[1:]))), e1=e(m1), e2=e(m2))

def random_pair(u1, u2, orth):
    """same magnitudes as (u1, u2) at every frequency, random phases, same means; with orth=True made orthogonal afterwards"""
    o = []
    for u in (u1, u2):
        f = np.fft.rfft(u); g = abs(f) * np.exp(1j * rng.uniform(-np.pi, np.pi, len(f))); g[0] = f[0]
        if len(u) % 2 == 0: g[-1] = abs(f[-1]) * rng.choice([-1, 1])
        o.append(np.fft.irfft(g, n=len(u)))
    if orth: o[1] = o[1] - (o[0] @ o[1]) / (o[0] @ o[0]) * o[0]
    return o

def gain(s): t = (s ** 2).sum(); return float(np.sqrt(max(1 - s[0] ** 2 / t, 0)) - np.sqrt(max(1 - (s[:2] ** 2).sum() / t, 0)))
def heads(A, draws):
    n = A.shape[-1]; causal = np.tril(np.ones((n, n))) / np.arange(1, n + 1)[:, None]; g0 = gain(np.linalg.svd(causal, compute_uv=False)); out = []
    for l in range(12):
        for h in range(12):
            _, s, V = np.linalg.svd(A[l, h].astype(float), full_matrices=False)
            if s[1] / s[0] < 0.10: continue                       # the validity rule of the package
            r = measure(V[0], V[1]); r.update(layer=l, head=h, sigma_ratio=float(s[1] / s[0]), rank2_gain=gain(s), gain_minus_causal=gain(s) - g0)
            for name, o in (('null_phase', False), ('null_orth', True)): r[name] = float(np.mean([measure(*random_pair(V[0], V[1], o))['near'] for _ in range(draws)]))
            out.append(r)
    return out

rows = {}; te = [i for i in range(len(ids)) if i not in set(meta['fit'])][:12]
full = np.load(f'{D}/eos_000.npz')['attention']
for T in (64, 128, 256): rows[f'eos_{T}'] = heads(full[:, :, :T, :T], 200)
for cond in ('text', 'random_tokens'):
    for T in (128,):
        o = []
        for i in te:
            x = ids[i][:T] if cond == 'text' else np.random.default_rng([7, i]).integers(0, 50256, T)
            o += [dict(r, prompt=i) for r in heads(forward(w, x)[1], 40)]
        rows[f'{cond}_{T}'] = o
S = {}
for k, R in rows.items():
    sel = {'all valid heads': R, 'rank-two gain above the causal baseline': [r for r in R if r['gain_minus_causal'] > 0.005], 'both energies at least 0.5': [r for r in R if min(r['e1'], r['e2']) >= .5]}
    S[k] = {n: dict(heads=len(v), near_pi2=round(float(np.mean([r['near'] for r in v])), 3), random_phase=round(float(np.mean([r['null_phase'] for r in v])), 3), random_phase_orthogonal=round(float(np.mean([r['null_orth'] for r in v])), 3), median_energy=round(float(np.median([min(r['e1'], r['e2']) for r in v])), 3)) if v else dict(heads=0) for n, v in sel.items()}
json.dump(dict(summary=S, heads=rows), open(OUT, 'w')); print(json.dumps(S, indent=1))
