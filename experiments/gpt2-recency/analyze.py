"""Reads the files that run.py wrote and computes the numbers of RESULTS.md. usage: analyze.py DATADIR OUT.json"""
import sys, json, glob, numpy as np
from scipy.optimize import least_squares
D, OUT = sys.argv[1:3]
meta = json.load(open(f'{D}/meta.json')); fit = set(meta['fit'])
def get(c, keys):
    r = {k: [] for k in keys}; ix = []
    for f in sorted(glob.glob(f'{D}/{c}_*.npz')):
        z = np.load(f); ix.append(int(f[-7:-4]))
        for k in keys: r[k].append(z[k])
    return np.array(ix), {k: np.array(v) for k, v in r.items()}
ix, T = get('text', ['dots', 'dots_perm', 'p', 'p1', 'a0', 'logprob', 'value_norm', 'output_norm'])
isfit = np.array([i in fit for i in ix]); ev = ~isfit
_, S = get('shuffled', ['dots', 'p', 'p1', 'logprob', 'a0']); _, U = get('untrained', ['dots', 'dots_perm', 'p', 'p1', 'logprob', 'a0'])
_, Eo = get('eos', ['p', 'p1', 'a0', 'dots'])
res = dict(prompts_fit=int(isfit.sum()), prompts_test=int(ev.sum()), prompts_shuffled=len(S['p']), prompts_untrained=len(U['p']),
           loss={k: float(-v.mean()) for k, v in dict(text=T['logprob'][ev], shuffled=S['logprob'], untrained=U['logprob']).items()})

# ---- H1 and H2 ----
def parts(d, j0=1):
    """|D2|^2, <D2,D1>, |D1|^2, |x|^2 summed over the inner positions j0 .. n-2; d has the shape (prompt, layer, 3, n)"""
    n = d.shape[-1]; j = np.arange(j0, n - 1)
    aa, bb, cc = d[:, :, 0, j - 1], d[:, :, 0, j], d[:, :, 0, j + 1]; ab, bc, ac = d[:, :, 1, j - 1], d[:, :, 1, j], d[:, :, 2, j - 1]
    return [x.sum(-1) for x in (cc + 4 * bb + aa - 4 * bc - 4 * ab + 2 * ac, (cc - aa) / 2 - bc + ab, (cc - 2 * ac + aa) / 4, bb)]
def norms(d, kap, j0=1):
    q, c, o, x = parts(d, j0); return np.sqrt(q - 2 * kap * c + kap ** 2 * o), np.sqrt(x)
q, c, o, x = parts(T['dots'][isfit]); kappa = float(c.sum() / o.sum()); res['kappa'] = kappa
nr = np.sqrt(T['dots'][:, :, 0]); sink = (nr[..., 0] > nr[..., 1:].max(-1))
res['H1_share_of_prompts_by_layer'] = sink[ev].mean(0).round(3).tolist(); res['H1_layers_that_count'] = int((sink[ev].mean(0) > .5).sum())
for n_, v in (('shuffled', S), ('untrained', U), ('eos', Eo)):
    m = np.sqrt(v['dots'][:, :, 0]); res['H1_share_' + n_] = (m[..., 0] > m[..., 1:].max(-1)).mean(0).round(3).tolist()
res['norm_at_0_over_median_norm_elsewhere'] = np.median(nr[ev][..., 0] / np.median(nr[ev][..., 1:], -1), 0).round(2).tolist()
for name, d, j0 in [('registered', T['dots'][ev], 1), ('without_position_0', T['dots'][ev], 2), ('untrained', U['dots'], 1), ('shuffled_text', S['dots'], 1)]:
    a, b = norms(d, kappa, j0); res['H2_' + name] = dict(norm=np.median(a, 0).round(2).tolist(), relative=np.median(a / b, 0).round(4).tolist(),
        share_of_prompts_that_fall_at_each_step=(np.diff(a, axis=1) < 0).mean(0).round(2).tolist(), relative_share_falling=(np.diff(a / b, axis=1) < 0).mean(0).round(2).tolist())
a, _ = norms(T['dots'][ev], kappa, 2); b, _ = norms(T['dots_perm'][ev], kappa, 2); res['H2_ratio_to_permuted_positions'] = np.median(a / b, 0).round(4).tolist()
b0 = {}                                                          # other values of kappa: does the direction depend on the fit?
for kap in (-1, -.5, 0, .5, 1): b0[str(kap)] = np.median(norms(T['dots'][ev], kap)[0], 0).round(1).tolist()
res['H2_other_kappa'] = b0

# ---- decay of the heads ----
dl = np.arange(1, 256).astype(float)
def nls(p, basis, grid):
    """min |p - C f_g - b|^2 with C, b >= 0, over the grid of g; returns g, C, b, R2"""
    F = basis(grid[:, None]); n = len(p); sf, sff, sp, sfp = F.sum(1), (F * F).sum(1), p.sum(), F @ p
    det = n * sff - sf ** 2; C = (n * sfp - sf * sp) / det; b = (sff * sp - sf * sfp) / det
    neg = b < 0; C[neg] = (sfp / sff)[neg]; b[neg] = 0; bad = C < 0; C[bad] = 0; b[bad] = sp / n
    e = ((p - C[:, None] * F - b[:, None]) ** 2).sum(1); i = int(e.argmin())
    return float(grid[i]), float(C[i]), float(b[i]), float(1 - e[i] / ((p - p.mean()) ** 2).sum())
kg = np.arange(0.02, 8, 0.02); mg = np.exp(np.linspace(np.log(1e-3), np.log(5), 400))
pw = lambda g: dl ** -g; ex = lambda g: np.exp(-g * dl)
def logfit(p, f, starts):
    p = np.maximum(p, 1e-12); best = None; y = np.log(p)          # on the repeated token single weights underflow to 0
    for s in starts:
        for r in (1e-1, 1e-3, 1e-6):
            g = lambda th: np.log(np.exp(th[0]) * f(np.exp(th[1])) + np.exp(th[2])) - y
            h = least_squares(g, [np.log(max(p[0], 1e-9)), np.log(s), np.log(p.min() * r + 1e-12)], bounds=([-40, np.log(1e-4), -40], [10, np.log(20), 0]))
            if best is None or h.cost < best.cost: best = h
    return float(np.exp(best.x[1])), float(1 - 2 * best.cost / ((y - y.mean()) ** 2).sum())
def heads(P, logs=True):
    """P: (12, 12, n), the mean profile of each head"""
    out = []
    for l in range(12):
        for h in range(12):
            p = P[l, h, 1:256].astype(float); a, b = nls(p, pw, kg), nls(p, ex, mg); r = dict(layer=l, head=h, k=a[0], R2_power=a[3], floor=a[2], m=b[0], R2_exp=b[3])
            if logs: (r['k_log'], r['R2log_power']), (r['m_log'], r['R2log_exp']) = logfit(p, pw, (.5, 1.5)), logfit(p, ex, (.01, .1))
            out.append(r)
    return out
def count(H, tag=''):
    k, r, e = (np.array([h[x] for h in H]) for x in ('k', 'R2_power', 'R2_exp')); s = (k >= 1.2) & (k <= 1.8) & (r >= .5)
    return dict(in_band=int(s.sum()), of_these_exponential_fits_better=int((s & (e > r)).sum()), R2_at_least_half=int((r >= .5).sum()), exponential_better_all=int((e > r).sum()), quartiles_of_k=np.percentile(k[r >= .5], [0, 25, 50, 75, 100]).round(2).tolist() if (r >= .5).any() else None)
full = {}
for key in ('p', 'p1'):
    full[key] = {n: heads(v[key].mean(0), logs=(n in ('text', 'eos'))) for n, v in dict(text={key: T[key][ev]}, shuffled=S, untrained=U, eos=Eo).items()}
    res['R2_' + key] = {n: count(H) for n, H in full[key].items()}
rng = np.random.default_rng(0); P = T['p1'][ev]; cnt = []
for _ in range(60):
    H = heads(P[rng.integers(0, len(P), len(P))].mean(0), logs=False); cnt.append(count(H)['in_band'])
res['R2_p1_text_bootstrap_of_the_count_5_50_95'] = np.percentile(cnt, [5, 50, 95]).tolist()
# how many heads would fall into any band of the same width? the largest count over all bands [x, x + 0.6]
k = np.array([h['k'] for h in full['p1']['text'] if h['R2_power'] >= .5]); w = [(int(((k >= x) & (k <= x + .6)).sum()), round(float(x), 2)) for x in np.arange(0, 4, .1)]; res['R2_p1_text_count_by_band_start'] = w
H = full['p1']['text']; res['R1'] = dict(power_better_in_log=int(sum(h['R2log_power'] > h['R2log_exp'] for h in H)),
    median_R2log_power=float(np.median([h['R2log_power'] for h in H])), median_R2log_exp=float(np.median([h['R2log_exp'] for h in H])),
    k_log_by_layer=[round(float(np.median([h['k_log'] for h in H if h['layer'] == l])), 2) for l in range(12)],
    k_nls_by_layer=[round(float(np.median([h['k'] for h in H if h['layer'] == l])), 2) for l in range(12)])
lay = {}
for key in ('p', 'p1'):                                          # one fit for the mean profile of a layer
    M = T[key][ev].mean((0, 2)); lay[key] = [dict(k_nls=nls(M[l, 1:256].astype(float), pw, kg)[0], R2=round(nls(M[l, 1:256].astype(float), pw, kg)[3], 3), k_log=round(logfit(M[l, 1:256].astype(float), pw, (.5, 1.5))[0], 2),
        loglog_slope_without_floor=round(float(-np.polyfit(np.log(dl), np.log(M[l, 1:256]), 1)[0]), 2)) for l in range(12)]
res['R1_mean_profile_of_each_layer'] = lay

# ---- R3 ----
n = T['p'].shape[-1]; X = np.arange(32, n + 1); lx = np.log(X)
def slope(v):                                                    # v (prompt, 12, 12, n): exponent of the partial sums of |v|^2
    s = np.log((v.astype(float) ** 2).mean(0).cumsum(-1)[..., 31:]); return ((s - s.mean(-1, keepdims=True)) * (lx - lx.mean())).sum(-1) / ((lx - lx.mean()) ** 2).sum()
so, sv = slope(T['output_norm'][ev]), slope(T['value_norm'][ev])
res['R3'] = dict(output_exponent_quartiles=np.percentile(so, [0, 25, 50, 75, 100]).round(3).tolist(), value_exponent_quartiles=np.percentile(sv, [0, 25, 50, 75, 100]).round(3).tolist(), heads_with_output_exponent_at_least_1_25=int((so >= 1.25).sum()))
res['attention_to_position_0_by_layer'] = {n_: v['a0'].mean((0, 2))[:, 1:].mean(-1).round(3).tolist() for n_, v in dict(text={'a0': T['a0'][ev]}, shuffled=S, untrained=U, eos=Eo).items()}
np.savez_compressed(OUT.replace('.json', '-summary.npz'), prompts=ix, is_fit=isfit, norm_x=nr.astype('f4'),      # small enough for git
    **{f'{c_}_{k_}': v[k_].mean(0) for c_, v in dict(text={x: T[x][ev] for x in ('p', 'p1', 'a0')}, shuffled=S, untrained=U, eos=Eo).items() for k_ in ('p', 'p1', 'a0')},
    **{f'parts{j}_{c_}': np.array(parts(d_, j)) for j in (1, 2) for c_, d_ in dict(text=T['dots'], permuted=T['dots_perm'], shuffled=S['dots'], untrained=U['dots']).items()})
json.dump(res, open(OUT, 'w'), indent=1); json.dump(full, open(OUT.replace('.json', '-heads.json'), 'w'))
print(json.dumps(res, indent=0)[:9000])
