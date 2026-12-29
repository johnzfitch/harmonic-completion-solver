"""One forward pass through a causal language model of Hugging Face; saves what analyze.py needs. See DESIGN.md.
usage: measure.py MODEL OUT --corpus brown.zip [--revision step1000] [--conditions text,shuffled,random,repeated,untrained,closure]
       [--texts 100] [--length 512] [--device cuda] [--dtype float32]
MODEL is a name on the Hub or a folder. brown.zip is the Brown corpus as NLTK distributes it. Files that exist are not written again."""
import argparse, collections, hashlib, importlib.util, json, os, platform, time, zipfile
import numpy as np, scipy.linalg, torch, transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

SEED, N0, MODES, FULL = 20261225, 128, 32, 12
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('g', f'{HERE}/../gpt2-recency/run.py'); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)


def corpus(path, tok, length, count):
    """count texts, spread over the genres"""
    z = zipfile.ZipFile(path); cat = collections.defaultdict(list)
    for line in z.read('brown/cats.txt').decode().split('\n'):
        if line.strip(): f, c = line.split(); cat[c].append(f)
    r = np.random.default_rng(SEED); per = collections.defaultdict(list)
    for c in sorted(cat):
        fs = sorted(cat[c]); r.shuffle(fs)
        for f in fs:
            if len(per[c]) * len(cat) >= count + len(cat): break
            ids = tok(g.detok(z.read('brown/' + f).decode()), add_special_tokens=False)['input_ids']
            if len(ids) >= length: per[c].append((f, c, ids[:length]))
    out = [per[c][i] for i in range(max(map(len, per.values()))) for c in sorted(per) if i < len(per[c])]
    return out[:count]


def save(path, d):
    np.savez(path + '.tmp.npz', **{k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in d.items()}); os.replace(path + '.tmp.npz', path)


def residual(model, ids, **kw):
    """Output of the model, and the residual stream before the first block and after each block.
    The last entry of hidden_states has the final normalization in it, so we read the last block itself."""
    n = model.config.num_hidden_layers; last = next(m for m in model.modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n)[-1]; got = []
    h = last.register_forward_hook(lambda m, i, o: got.append(o[0] if isinstance(o, tuple) else o))
    try: o = model(ids, output_hidden_states=True, use_cache=False, **kw)
    finally: h.remove()
    return o, torch.cat([torch.cat(o.hidden_states[:n]), got[0].reshape(o.hidden_states[0].shape)])


def svd(M):
    """Singular values and V^T of a batch. If the fast LAPACK routine does not converge (it happens with entries near 1e-45), gesvd does each matrix."""
    try: return torch.linalg.svd(M, full_matrices=False)[1:]
    except torch.linalg.LinAlgError:
        r = [scipy.linalg.svd(m.numpy(), full_matrices=False, lapack_driver='gesvd') for m in M.reshape(-1, *M.shape[-2:])]
        return torch.tensor(np.array([x[1] for x in r])).reshape(*M.shape[:-2], -1), torch.tensor(np.array([x[2] for x in r])).reshape(*M.shape[:-2], -1, M.shape[-1])


def one(model, x, full):
    """x: token ids. Everything that is kept for one text, and the residual stream."""
    ids = torch.as_tensor(np.asarray(x, dtype='i8'), device=model.device)[None]
    o, X = residual(model, ids, output_attentions=True); X = X.float(); A = torch.stack([a[0] for a in o.attentions]).float(); n = len(x)
    assert torch.isfinite(X).all() and float((A.sum(-1) - 1).abs().max()) < 1e-2
    lp = torch.log_softmax(o.logits[0, :-1].float(), -1).gather(1, ids[0, 1:, None])[:, 0]
    p = torch.zeros(A.shape[0], A.shape[1], n); p1 = torch.full_like(p, float('nan'))
    for d in range(n):
        e = torch.diagonal(A, -d, 2, 3); p[..., d] = e.mean(-1).cpu()
        if e.shape[-1] > 1: p1[..., d] = e[..., 1:].mean(-1).cpu()
    D = X.double(); dots = torch.full((X.shape[0], 3, n), float('nan'), dtype=torch.float64)
    for s in range(3): dots[:, s, :n - s] = (D[:, :n - s] * D[:, s:]).sum(-1).cpu()
    t = (torch.arange(n, dtype=torch.float64, device=X.device) + .5) / n
    C = torch.cos(torch.pi * torch.arange(MODES, device=X.device)[:, None] * t) * (2 / n) ** .5; C[0] /= 2 ** .5
    y = 100 ** (torch.arange(n, dtype=torch.float64, device=X.device) / n - 1)      # recency, 1/100 at the first position
    h = y ** -.5; h = h - h.mean(); h = h / h.norm()
    d = dict(ids=np.asarray(x), p=p, p1=p1, a0=A[..., 0], logprob=lp, dots=dots, cos=torch.einsum('mj,ljd->lmd', C, D).float(), harm=torch.einsum('j,ljd->ld', h, D).float())
    if n > N0:
        B = A[:, :, :N0 + 1, :N0 + 1]
        for k, M in (('att', B[..., :N0, :N0]), ('att1', B[..., 1:, 1:])):          # with position 0 and without it
            s, V = svd(M.double().cpu()); d[f'{k}_s'], d[f'{k}_v'] = s[..., :8].float(), V[..., :2, :].float()
        d.update(sv=torch.linalg.svdvals(D[:, :N0].cpu()))
        if full: d['attention'] = B
    return d, D


class Moments:
    """mean and eigenvalues of the covariance of the residual stream, layer by layer"""
    def __init__(self): self.n = 0
    def add(self, D):
        if not self.n: self.m = torch.zeros(D.shape[0], D.shape[2], dtype=torch.float64); self.S = torch.zeros(D.shape[0], D.shape[2], D.shape[2], dtype=torch.float64)
        self.n += D.shape[1]; self.m += D.sum(1).cpu(); self.S += torch.einsum('ljd,lje->lde', D, D).cpu()
    def out(self):
        m = self.m / self.n; ev = []; co = []
        for l in range(len(m)):
            w, U = torch.linalg.eigh(self.S[l] / self.n - torch.outer(m[l], m[l])); ev.append(w.flip(0)); co.append((U.T @ m[l]).flip(0))
        return dict(tokens=self.n, mean=m, cov_eigenvalues=torch.stack(ev), mean_in_eigenbasis=torch.stack(co))


def closure(model, T, tok, out, layers):
    """normal matrices of the fits H_S ~ H, H_T ~ H, H_ST ~ H at the last 256 tokens, for each half of the texts"""
    r = np.random.default_rng([SEED, 7]); neutral = tok.eos_token_id if tok.eos_token_id is not None else 0; acc = {}
    for i, t in enumerate(T):
        others = r.choice([j for j in range(len(T)) if j != i], 8, replace=False); ses = [T[j][2][64:96] for j in others]; q = t[2][:256]
        seq = {'0': sum(ses, []) + q, 'S': sum(ses[::-1], []) + q}; seq['T'] = [neutral] * 10 + seq['0']; seq['ST'] = [neutral] * 10 + seq['S']
        H = {}
        for k, x in seq.items():
            H[k] = residual(model, torch.tensor([x], device=model.device))[1][layers, -256:].double()
        for a, b in [('0', '0')] + [(a, b) for b in ('S', 'T', 'ST') for a in ('0', b)]:
            m = torch.einsum('ljd,lje->lde', H[a], H[b]).cpu(); key = f'{a}_{b}_half{i % 2}'; acc[key] = acc[key] + m if key in acc else m
    save(out, dict(acc, layers=np.array(layers), tokens_per_half=np.array([256 * len(T[h::2]) for h in (0, 1)])))


def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('out'); a.add_argument('--corpus', required=True); a.add_argument('--revision')
    a.add_argument('--conditions', default='text,shuffled,random,repeated,untrained,closure'); a.add_argument('--texts', type=int, default=100); a.add_argument('--length', type=int, default=512)
    a.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu'); a.add_argument('--dtype', default='float32'); a = a.parse_args(); os.makedirs(a.out, exist_ok=True)
    kw = {} if a.revision is None else dict(revision=a.revision)
    tok = AutoTokenizer.from_pretrained(a.model, **kw); cfg = AutoConfig.from_pretrained(a.model, **kw); dt = getattr(torch, a.dtype); T = corpus(a.corpus, tok, a.length, a.texts); V = cfg.vocab_size
    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    meta = dict(model=a.model, revision=a.revision, commit=getattr(cfg, '_commit_hash', None), config=cfg.to_dict(), files=[t[0] for t in T], genres=[t[1] for t in T], length=a.length, seed=SEED, dtype=a.dtype,
                device=a.device, torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version(), corpus=sha(a.corpus), script=sha(__file__))
    if not os.path.exists(f'{a.out}/meta.json'): json.dump(meta, open(f'{a.out}/meta.json', 'w'), indent=1, default=str)
    trained = None; torch.set_grad_enabled(False)
    def load(untrained):
        if untrained: torch.manual_seed(0); m = AutoModelForCausalLM.from_config(cfg, attn_implementation='eager')
        else: m = AutoModelForCausalLM.from_pretrained(a.model, attn_implementation='eager', **kw)
        return m.to(dtype=dt, device=a.device).eval()
    for c in a.conditions.split(','):
        if c == 'untrained': trained = None; m = load(True)
        else: trained = trained or load(False); m = trained
        if c == 'closure':
            L = cfg.num_hidden_layers
            if not os.path.exists(f'{a.out}/closure.npz'): closure(m, T, tok, f'{a.out}/closure.npz', sorted({round(L * f) for f in (.2, .4, .6, .8, 1)}))
            print('closure done', flush=True); continue
        jobs = dict(text=range(len(T)), shuffled=range(len(T)), random=range(12), repeated=range(1), untrained=range(0, len(T), 5))[c]; mom = Moments(); new = False
        for k, i in enumerate(jobs):
            f = f'{a.out}/{c}_{i:03d}.npz'; r = np.random.default_rng([SEED, i]); x = np.array(T[i][2]); t0 = time.time()
            if os.path.exists(f) and os.path.exists(f'{a.out}/moments_{c}.npz'): continue
            if c == 'shuffled': x = r.permutation(x)
            if c == 'random': x = r.integers(0, min(V, len(tok)), a.length)
            if c == 'repeated': x = np.full(a.length, tok.eos_token_id if tok.eos_token_id is not None else 0)
            d, D = one(m, x, k < FULL); mom.add(D); new = True
            if not os.path.exists(f): save(f, d)
            print(c, i, round(time.time() - t0, 1), 's  loss', round(float(-d['logprob'].mean()), 3), flush=True)
        if new: save(f'{a.out}/moments_{c}.npz', mom.out())


if __name__ == '__main__': main()
