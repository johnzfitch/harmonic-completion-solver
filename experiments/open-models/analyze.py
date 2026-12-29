"""Answers Q1 to Q7 of DESIGN.md from the files of measure.py.
usage: analyze.py model DIR OUT.json [--untrained DIR0] [--jobs 4]      DIR0: the run of an untrained checkpoint (its condition `text`)
       analyze.py course OUT.json DIR DIR ...                           Q5 over the checkpoints of one model, in the order of training"""
import argparse, glob, importlib.util, json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.special import loggamma
HERE = os.path.dirname(os.path.abspath(__file__)); K, ALPHA = 1.5, np.log(100)
spec = importlib.util.spec_from_file_location('kf', f'{HERE}/../gpt2-recency/kernel_form.py'); kf = importlib.util.module_from_spec(spec); spec.loader.exec_module(kf)
FORMS = ('kernel', 'power', 'exponential', 'two'); BINS = [5, 6, 7, 19, 20, 21]


def read(d, c, key): return np.array([np.load(f)[key] for f in sorted(glob.glob(f'{d}/{c}_[0-9]*.npz'))])


def q1_head(ab):
    a, b = (np.maximum(x.astype(float), 1e-12) for x in ab); v = np.log(b).var(); r = {}
    for f in FORMS: th = kf.fit(f, a, True); r[f] = float(((np.log(kf.curve(f, th)) - np.log(b)) ** 2).mean() / v)
    return r


def q1(P, pool):
    H = [(P[0::2, l, h, 1:256].mean(0), P[1::2, l, h, 1:256].mean(0)) for l in range(P.shape[1]) for h in range(P.shape[2])]; R = pool.map(q1_head, H, chunksize=4); e = np.array([[r[f] for f in FORMS] for r in R])
    return dict(heads=len(H), best={f: int((e.argmin(1) == i).sum()) for i, f in enumerate(FORMS)}, median_R2={f: round(float(np.median(1 - e[:, i])), 3) for i, f in enumerate(FORMS)},
                kernel_better_than={f: int((e[:, 0] < e[:, i]).sum()) for i, f in enumerate(FORMS) if i}), e


def nls(p, F, grid):
    n = len(p); sf, sff, sp, sfp = F.sum(1), (F * F).sum(1), p.sum(), F @ p; det = n * sff - sf ** 2; C = (n * sfp - sf * sp) / det; b = (sff * sp - sf * sfp) / det
    neg = b < 0; C[neg] = (sfp / sff)[neg]; b[neg] = 0; bad = C < 0; C[bad] = 0; b[bad] = sp / n
    e = ((p - C[:, None] * F - b[:, None]) ** 2).sum(1); i = int(e.argmin()); return float(grid[i]), float(1 - e[i] / ((p - p.mean()) ** 2).sum())


def q2(P):
    d = np.arange(1., 256); kg = np.arange(.02, 8, .02); mg = np.exp(np.linspace(np.log(1e-3), np.log(5), 400)); Fk, Fm = d ** -kg[:, None], np.exp(-mg[:, None] * d); M = P[..., 1:256].mean(0).astype(float).reshape(-1, 255)
    r = np.array([nls(p, Fk, kg) + nls(p, Fm, mg) for p in M]); s = (r[:, 0] >= 1.2) & (r[:, 0] <= 1.8) & (r[:, 1] >= .5)
    return dict(in_band=int(s.sum()), of_these_power_law_better=int((s & (r[:, 1] > r[:, 3])).sum()), power_law_better_in_all=int((r[:, 1] > r[:, 3]).sum()), quartiles_of_k=np.percentile(r[:, 0], [0, 25, 50, 75, 100]).round(2).tolist())


def q3(d, c):
    D, C, H = (read(d, c, k) for k in ('dots', 'cos', 'harm')); D, C, H = D.astype(float), C.astype(float), H.astype(float); n = D.shape[-1]; kap = (1 - K) * ALPHA / n; j = np.arange(1, n - 1)
    aa, bb, cc, ab, bc, ac = D[:, :, 0, j - 1], D[:, :, 0, j], D[:, :, 0, j + 1], D[:, :, 1, j - 1], D[:, :, 1, j], D[:, :, 2, j - 1]
    q, m, o = cc + 4 * bb + aa - 4 * bc - 4 * ab + 2 * ac, (cc - aa) / 2 - bc + ab, (cc - 2 * ac + aa) / 4
    rel = np.sqrt((q - 2 * kap * m + kap ** 2 * o).sum(-1) / bb.sum(-1)); out = 1 - ((C[:, :, 0] ** 2).sum(-1) + (H ** 2).sum(-1)) / D[:, :, 0].sum(-1); r = dict(position_0_has_the_largest_norm=(D[:, :, 0, 0] > D[:, :, 0, 1:].max(-1)).mean(0).round(2).tolist())
    for name, v in (('relative_norm', rel), ('outside_solutions', out)):
        v = np.median(v, 0); u = max(1, len(v) // 4); t = v[:u].mean(), v[u:-u].mean(), v[-u:].mean(); r[name] = dict(by_layer=v.round(4).tolist(), first_quarter_middle_last_quarter=np.round(t, 4).tolist(), trend=bool(t[2] < min(t[:2])))
    return r


def spectrum(V):
    """V (..., 2, n): common peak, phase difference / pi, the smaller energy share at the peak"""
    n = V.shape[-1]; f = np.fft.rfft(V - V.mean(-1, keepdims=True)); m = abs(f)[..., 1:]; w = np.full(n // 2, 2.); w[-1] = 1 if n % 2 == 0 else 2; pk = (m[..., 0, :] * m[..., 1, :]).argmax(-1)
    t = lambda x: np.take_along_axis(x, pk[..., None], -1)[..., 0]; e = [t(w * m[..., i, :] ** 2) / (w * m[..., i, :] ** 2).sum(-1) for i in (0, 1)]; ph = np.angle(t(f[..., 1, 1:]) * np.conj(t(f[..., 0, 1:])))
    return pk + 1, abs(ph) / np.pi, np.minimum(*e)


def q4(d, c):
    V = read(d, c, 'att1_v').astype(float); r = np.random.default_rng(4); pk, ph, e = spectrum(V); E = np.median(e, 0); near = (abs(ph - .5) <= 1 / 8).mean(0); peak = np.array([np.bincount(x).argmax() for x in pk.reshape(len(pk), -1).T]).reshape(E.shape)
    N = np.array([np.median(spectrum(V[..., r.permutation(V.shape[-1])])[2], 0) for _ in range(200)]); up = E > np.percentile(N, 95, axis=0); band = up & np.isin(peak, BINS)
    return dict(texts=len(V), heads=int(E.size), heads_with_a_band=int(band.sum()), share_with_a_band=round(float(band.mean()), 3), above_the_null_at_any_frequency=round(float(up.mean()), 3), median_energy=round(float(np.median(E)), 3), null_energy=round(float(np.median(N)), 3), phase_near_quarter=round(float(near.mean()), 3),
                energy_at_least_half=int((E >= .5).sum()), peaks={int(k): int(v) for k, v in zip(*np.unique(peak, return_counts=True))}), dict(energy=E, peak=peak, near=near)


def line(A):
    """A (texts, ..., 129, 129): attention. l(d) is the mean of log A(i, i-d) over the texts and the rows 65 to 128, d = 1 to 64, so every row has every distance.
    Returns l, the frequencies from 0.8 to pi, for each of them the share of l that it explains after a smooth trend and the waves of the lower RoPE frequencies,
    and the amplitude of the wave with 1 radian for each token."""
    i, d = np.arange(65, 129), np.arange(1, 65); x = d.astype(float); w = np.arange(.8, np.pi, .01); L = np.log(np.maximum(A[..., i[:, None], i[:, None] - d[None]].astype(float), 1e-30)).mean((0, -2)); wave = lambda f: [np.cos(f * x), np.sin(f * x)]
    Q = np.linalg.qr(np.stack([np.ones(64), x, np.log(x), 1 / x] + wave(10 ** -.5) + wave(.1), 1))[0]; R = L - (L @ Q) @ Q.T; S = []
    for f in w: B = np.stack(wave(f), 1); q = np.linalg.qr(B - Q @ (Q.T @ B))[0]; S.append(((R @ q) ** 2).sum(-1))
    B = np.stack(wave(1.), 1); B = B - Q @ (Q.T @ B)
    return L, w, np.moveaxis(np.array(S), 0, -1) / (R ** 2).sum(-1)[..., None], np.sqrt((np.linalg.lstsq(B, np.moveaxis(R, -1, 0).reshape(64, -1), rcond=None)[0] ** 2).sum(0)).reshape(R.shape[:-1])


def cut(A):
    """For each head the share of the entries in line() that are below 1e-30. There the logarithm is cut, and it is no longer the score up to a constant."""
    i, d = np.arange(65, 129), np.arange(1, 65); return (A[..., i[:, None], i[:, None] - d[None]] < 1e-30).mean((0, -2, -1))


def q4b(d, c):
    A = np.array([z['attention'] for z in map(np.load, sorted(glob.glob(f'{d}/{c}_[0-9]*.npz'))) if 'attention' in z.files]); h = [A[0::2], A[1::2]] if len(A) > 1 else [A]; r = [line(x) for x in h]; w = r[0][1]; pk = np.array([w[x[2].argmax(-1)] for x in r]); top, amp = np.array([x[2].max(-1) for x in r]), np.array([x[3] for x in r]); at = (abs(pk - 1) <= .05).all(0); k = cut(A); ok = k == 0
    return dict(texts=len(A), heads=int(at.size), heads_with_a_line=int(at.sum()), share_with_a_line=round(float(at.mean()), 3), by_layer=at.sum(1).tolist(), share_explained_in_these=round(float(np.median(top[:, at])), 3) if at.any() else None, share_explained_in_the_others=round(float(np.median(top[:, ~at])), 3) if (~at).any() else None,
                amplitude_quartiles=np.percentile(amp.mean(0), [25, 50, 75]).round(4).tolist(), amplitude_by_layer=np.median(amp.mean(0), 1).round(4).tolist(), heads_with_cut_entries=int((~ok).sum()), heads_with_more_than_half_cut=int((k > .5).sum()),
                without_cut_entries=dict(heads=int(ok.sum()), with_a_line=int(at[ok].sum()), median_amplitude=round(float(np.median(amp.mean(0)[ok])), 4))), dict(line_cut_share=k, line_peak=pk, line_share=top, line_amplitude=amp, line_profile=np.array([x[0] for x in r]).astype('f4'))


def q5(d, c):
    C = read(d, c, 'cos').astype(float); m = C.mean(0); E = ((C - m) ** 2).sum(-1).mean(0); xi = np.arange(7) * np.pi / ALPHA; g = 2 * loggamma(.75 + 1j * xi).real; L = max(1, (E.shape[0] - 1) // 4); y = np.log(E[:, :7]); x = g - g.mean(); b = ((y - y.mean(1, keepdims=True)) * x).sum(1) / (x * x).sum()
    r = np.array([np.corrcoef(x, v)[0, 1] for v in y]); tot = (C ** 2).sum((2, 3)).mean(0)
    return dict(slope_last_quarter=round(float(b[-L:].mean()), 3), correlation_last_quarter=round(float(r[-L:].mean()), 3), slope_by_layer=b.round(3).tolist(), share_of_modes_0_to_6_last_quarter=(E[-L:, :7] / E[-L:].sum(1, keepdims=True)).mean(0).round(3).tolist(), share_of_the_common_part_in_mode_0=((m[:, 0] ** 2).sum(-1) / (C[:, :, 0] ** 2).sum(-1).mean(0)).round(3).tolist(), loss=round(float(-read(d, c, 'logprob').mean()), 3))


def root(u):
    """b, a and the smaller root of z^2 = b z + a for the best fit of u_{n+1} = b u_n + a u_{n-1}"""
    A = np.stack([u[1:-1], u[:-2]], 1); (b, a), *_ = np.linalg.lstsq(A, u[2:], rcond=None); z = np.roots([1, -b, -a]); return float(b), float(a), float(np.sort(abs(z))[0]) if np.isreal(z).all() else float('nan')


def q6(d, c, bare):
    U, z = read(d, c, 'sv').astype(float), np.load(f'{d}/moments_{c}.npz'); r = np.random.default_rng(6); out = []
    for l in range(U.shape[1]):
        R, T = np.array([root(u) for u in U[:, l]]), np.array([root(u[3:]) for u in U[:, l]]); u = U[:, l].mean(0); n = np.arange(1, len(u) + 1.); al = -np.polyfit(np.log(n), np.log(u), 1)[0]; ev, mu = np.sqrt(np.maximum(z['cov_eigenvalues'][l], 0)), z['mean_in_eigenbasis'][l]
        W = [np.linalg.svd(r.normal(size=(len(u), len(ev))) * ev + mu, compute_uv=False) for _ in range(20)]; G, H = np.array([root(x) for x in W]), np.array([root(x[3:]) for x in W]); o = dict(layer=l, b=R[:, 0].mean(), a=R[:, 1].mean(), second_root=np.nanmean(R[:, 2]), gaussian_rows=[np.nanmin(G[:, 2]), np.nanmax(G[:, 2])], power_law=root(n ** -al)[2], b_from_the_fourth_value=T[:, 0].mean(), second_root_from_the_fourth_value=np.nanmean(T[:, 2]), gaussian_rows_from_the_fourth_value=[np.nanmin(H[:, 2]), np.nanmax(H[:, 2])], averaged_from_the_fourth_value=root(u[3:])[2])
        if bare is not None: o['untrained'] = float(np.nanmean([root(u)[2] for u in bare[:, l]])); o['untrained_from_the_fourth_value'] = float(np.nanmean([root(x[3:])[2] for x in bare[:, l]])); o['untrained_averaged_from_the_fourth_value'] = root(bare[:, l].mean(0)[3:])[2]
        v = o['gaussian_rows'] + [o['power_law']] + ([o['untrained']] if bare is not None else []); o['outside_all_nulls'] = bool(o['second_root'] < min(v) or o['second_root'] > max(v)); out.append({k: (np.round(x, 3).tolist() if not isinstance(x, bool) else x) for k, x in o.items()})
    ok = sum(o['outside_all_nulls'] and .7 <= o['second_root'] <= .9 for o in out)
    fourth = {k: sum(.7 <= o[k + '_from_the_fourth_value'] <= .9 for o in out) for k in ('second_root', 'untrained', 'averaged', 'untrained_averaged') if k + '_from_the_fourth_value' in out[0]}
    return dict(layers_between_0_7_and_0_9_from_the_fourth_value=fourth, layers_outside_all_nulls=sum(o['outside_all_nulls'] for o in out), of_these_between_0_7_and_0_9=ok, passes=bool(2 * ok > len(out)), layers=out)


def eta(PS, PT):
    R = [P - np.eye(len(P)) for P in (PS, PT, PS @ PT)]; R = [x / np.linalg.norm(x) for x in R]; C = (R[0] @ R[1] - R[1] @ R[0]).ravel(); Q = np.linalg.qr(np.stack([x.ravel() for x in R], 1))[0]; return float(np.linalg.norm(C - Q @ (Q.T @ C)) / np.linalg.norm(C))


def q7(f, draws=40):
    z = np.load(f); r = np.random.default_rng(7); out = []
    for i, l in enumerate(z['layers']):
        for h in (0, 1):
            G = z[f'0_0_half{h}'][i]; n = int(z['tokens_per_half'][h]); w, U = np.linalg.eigh(G); w = np.maximum(w, w[-1] * 1e-10); inv = (U / w) @ U.T; S = (U / np.sqrt(w)) @ U.T; P, N = {}, {}
            for k in ('S', 'T', 'ST'):
                C = z[f'0_{k}_half{h}'][i]; P[k] = (inv @ C).T; e, V = np.linalg.eigh((z[f'{k}_{k}_half{h}'][i] - C - C.T + G) / n); N[k] = np.sqrt(np.maximum(e, 0))[:, None] * V.T
            fake = lambda k: np.eye(len(G)) + (S @ r.normal(size=G.shape) @ N[k]).T
            nul = [eta(fake('S'), fake('T')) for _ in range(draws)]; e = eta(P['S'], P['T']); I = np.eye(len(G))
            out.append(dict(layer=int(l), half=h, tokens=n, eta=round(e, 4), null_5_50_95=np.percentile(nul, [5, 50, 95]).round(4).tolist(), below=bool(e < np.percentile(nul, 5)), product_against_direct=round(float(np.linalg.norm(P['S'] @ P['T'] - P['ST']) / np.linalg.norm(P['ST'] - I)), 3)))
    return out


def model(a):
    has = lambda d, c: d is not None and len(glob.glob(f'{d}/{c}_[0-9]*.npz')) > 1; src = {'text': (a.dir, 'text'), 'shuffled': (a.dir, 'shuffled'), 'untrained': (a.untrained, 'text') if a.untrained else (a.dir, 'untrained'), 'random': (a.dir, 'random')}
    src = {k: v for k, v in src.items() if has(*v)}; meta = json.load(open(f'{a.dir}/meta.json')); res = dict(model=meta['model'], revision=meta['revision'], texts=len(meta['files']), loss={k: round(float(-read(*v, 'logprob').mean()), 3) for k, v in src.items()}); keep = {}
    with Pool(a.jobs) as pool:
        for k in ('text', 'shuffled', 'untrained'):
            if k in src: P = read(*src[k], 'p1'); res.setdefault('Q1', {})[k], keep[f'Q1_{k}'] = q1(P, pool); res.setdefault('Q2', {})[k] = q2(P)
    for k, v in dict(src, repeated=(a.dir, 'repeated')).items():
        if glob.glob(f'{v[0]}/{v[1]}_[0-9]*.npz'): res.setdefault('Q4b', {})[k], x = q4b(*v); keep.update({f'Q4b_{k}_{n}': y for n, y in x.items()})
    for k in src:
        if k != 'random': res.setdefault('Q3', {})[k] = q3(*src[k]); res.setdefault('Q5', {})[k] = q5(*src[k])
        res.setdefault('Q4', {})[k], x = q4(*src[k]); keep.update({f'Q4_{k}_{n}': v for n, v in x.items()})
    res['Q6'] = q6(*src['text'], read(*src['untrained'], 'sv').astype(float) if 'untrained' in src else None)
    if os.path.exists(f'{a.dir}/closure.npz'): res['Q7'] = q7(f'{a.dir}/closure.npz')
    np.savez_compressed(a.out.replace('.json', '-heads.npz'), **keep, **{f'profile_{k}_half{h}': read(*src[k], 'p1')[h::2].mean(0)[..., :256].astype('f4') for k in src for h in (0, 1)}); json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ('Q3', 'Q5', 'Q6')}, indent=1)[:6000])


def course(a):
    from scipy.stats import spearmanr
    R = []
    for d in a.dirs: m = json.load(open(f'{d}/meta.json')); R.append(dict(revision=m['revision'], **{c: q5(d, c) for c in ('text', 'shuffled') if glob.glob(f'{d}/{c}_[0-9]*.npz')}))
    x = [r['text']['correlation_last_quarter'] for r in R]; s = float(spearmanr(range(len(x)), x)[0]); last = R[-1]; ok = lambda c: .5 <= last[c]['slope_last_quarter'] <= 2 if c in last else None
    out = dict(rank_correlation_with_the_step=round(s, 3), slope_in_range_on_text=ok('text'), slope_in_range_on_shuffled=ok('shuffled'), passes=bool(s >= .7 and ok('text') and not ok('shuffled')), checkpoints=R); json.dump(out, open(a.out, 'w'), indent=1)
    for r in R: print(r['revision'], {c: (r[c]['loss'], r[c]['slope_last_quarter'], r[c]['correlation_last_quarter'], r[c]['share_of_modes_0_to_6_last_quarter'][:3]) for c in r if c != 'revision'})
    print({k: v for k, v in out.items() if k != 'checkpoints'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='what', required=True); m = s.add_parser('model'); m.add_argument('dir'); m.add_argument('out'); m.add_argument('--untrained'); m.add_argument('--jobs', type=int, default=4)
    c = s.add_parser('course'); c.add_argument('out'); c.add_argument('dirs', nargs='+'); a = p.parse_args(); (model if a.what == 'model' else course)(a)
