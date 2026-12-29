"""GPT-2 small in numpy: residual stream and attention by position. See DESIGN.md.
usage: run.py WEIGHTS.bin VOCAB.json MERGES.txt BROWN.zip OUTDIR [part/parts]
Needs numpy only. No GPU. Writes one .npz for each prompt and condition; nothing is overwritten."""
import sys, os, json, zipfile, pickle, collections, re, hashlib, time, platform
import numpy as np

L, SEED = 512, 20261225
NL, NH, D = 12, 12, 768


# ---- weights: the file is in the old format of torch.save (four pickles, then the storages) ----
class _Unpickler(pickle.Unpickler):
    """Allows only what a file of plain float tensors needs."""
    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return collections.OrderedDict
        if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
            return lambda st, off, size, stride, *a: ('T', st, off, size, stride)
        if (module, name) == ('torch', 'FloatStorage'):
            return 'f4'
        if (module, name) == ('torch', 'ByteStorage'):
            return 'u1'
        raise pickle.UnpicklingError(f'{module}.{name} is not allowed')

    def persistent_load(self, pid):
        kind, dtype, key, _loc, numel = pid[:5]
        assert kind == 'storage'
        return (dtype, key, numel)


def load(path):
    with open(path, 'rb') as f:
        assert _Unpickler(f).load() == 0x1950a86a20f9469cfc6c      # magic number of the format
        assert _Unpickler(f).load() == 1001
        _Unpickler(f).load()
        obj = _Unpickler(f).load()
        keys = _Unpickler(f).load()
        dtypes = {v[1][1]: v[1][0] for v in obj.values()}
        store = {}
        for k in keys:
            n = int(np.frombuffer(f.read(8), '<i8')[0])
            dt = np.dtype('<' + dtypes[k]) if dtypes[k] != 'u1' else np.dtype('u1')
            store[k] = np.frombuffer(f.read(n * dt.itemsize), dt)
    out = {}
    for name, (_, st, off, size, stride) in obj.items():
        n = int(np.prod(size)) if size else 1
        c = 1
        for s, t in zip(reversed(size), reversed(stride)):       # the tensors are contiguous
            assert t == c or s == 1; c *= s
        out[name] = store[st[1]][off:off + n].reshape(size)
    return out


def untrained(w, seed):
    """Same shapes, initial distribution of GPT-2."""
    r = np.random.default_rng(seed); o = {}
    for k, v in w.items():
        if k.endswith('.attn.bias'): o[k] = v                      # the causal mask, not a weight
        elif k.endswith('.bias'): o[k] = np.zeros_like(v)
        elif 'ln_' in k: o[k] = np.ones_like(v)
        else:
            s = 0.02 / np.sqrt(2 * NL) if k.endswith('c_proj.weight') else 0.02
            o[k] = (r.standard_normal(v.shape) * s).astype('f4')
    return o


# ---- the model ----
def ln(x, g, b):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * g + b


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.float32(np.sqrt(2 / np.pi)) * (x + 0.044715 * x ** 3)))


def forward(w, ids):
    n = len(ids); x = w['wte.weight'][ids] + w['wpe.weight'][:n]
    vn = np.empty((NL, NH, n), 'f4'); on = np.empty((NL, NH, n), 'f4'); res = [x]; att = np.empty((NL, NH, n, n), 'f4'); up = np.triu(np.ones((n, n), bool), 1)
    for l in range(NL):
        p = f'h.{l}.'
        a = ln(x, w[p + 'ln_1.weight'], w[p + 'ln_1.bias']) @ w[p + 'attn.c_attn.weight'] + w[p + 'attn.c_attn.bias']
        q, k, v = (t.reshape(n, NH, D // NH).transpose(1, 0, 2) for t in np.split(a, 3, -1))
        s = q @ k.transpose(0, 2, 1) / np.float32(np.sqrt(D // NH))
        s[:, up] = -np.inf
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True); att[l] = s
        o = s @ v; vn[l] = np.sqrt((v ** 2).sum(-1)); on[l] = np.sqrt((o ** 2).sum(-1))
        x = x + o.transpose(1, 0, 2).reshape(n, D) @ w[p + 'attn.c_proj.weight'] + w[p + 'attn.c_proj.bias']
        m = gelu(ln(x, w[p + 'ln_2.weight'], w[p + 'ln_2.bias']) @ w[p + 'mlp.c_fc.weight'] + w[p + 'mlp.c_fc.bias'])
        x = x + m @ w[p + 'mlp.c_proj.weight'] + w[p + 'mlp.c_proj.bias']
        res.append(x)
    z = ln(x, w['ln_f.weight'], w['ln_f.bias']) @ w['wte.weight'].T
    zt = z[np.arange(n - 1), ids[1:]]; mx = z[:-1].max(-1)
    lp = zt - mx - np.log(np.exp(z[:-1] - mx[:, None]).sum(-1))
    return np.stack(res), att, lp.astype('f4'), vn, on


def dots(X):
    """<x_j, x_{j+s}> for s = 0, 1, 2 in double precision: shape (layers, 3, n), padded with nan."""
    X = X.astype('f8'); o = np.full((X.shape[0], 3, X.shape[1]), np.nan)
    for s in range(3):
        o[:, s, :X.shape[1] - s] = np.einsum('ljd,ljd->lj', X[:, :X.shape[1] - s], X[:, s:])
    return o


def profiles(A):
    """Mean attention at distance d; the same with position 0 left out as a target; attention to position 0."""
    n = A.shape[-1]; p = np.zeros((NL, NH, n), 'f4'); p1 = np.full((NL, NH, n), np.nan, 'f4')
    for d in range(n):
        g = np.diagonal(A, -d, 2, 3)                              # entries (i, i-d), i = d .. n-1
        p[..., d] = g.mean(-1)
        if g.shape[-1] > 1: p1[..., d] = g[..., 1:].mean(-1)
    return p, p1, A[..., 0].astype('f4')


# ---- the texts ----
class BPE:
    """The byte-pair encoding of GPT-2 for ASCII text (the Brown corpus is ASCII)."""
    pat = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")

    def __init__(self, vocab, merges):
        self.v = json.load(open(vocab))
        ls = open(merges, encoding='utf8').read().split('\n')[1:]
        self.rank = {tuple(x.split()): i for i, x in enumerate(ls) if len(x.split()) == 2}
        self.byte = {b: chr(b) if 33 <= b < 127 else chr(256 + b) for b in range(127)}   # space becomes chr(288)
        self.cache = {}

    def word(self, s):
        if s not in self.cache:
            w = [self.byte[b] for b in s.encode('ascii')]
            while len(w) > 1:
                r, i = min((self.rank.get(p, 1 << 30), i) for i, p in enumerate(zip(w, w[1:])))
                if r == 1 << 30: break
                a, b = w[i], w[i + 1]; o = []; j = 0
                while j < len(w):
                    if w[j:j + 2] == [a, b]: o.append(a + b); j += 2
                    else: o.append(w[j]); j += 1
                w = o
            self.cache[s] = [self.v[x] for x in w]
        return self.cache[s]

    def encode(self, s):
        return [i for m in self.pat.findall(s) for i in self.word(m)]


def detok(s):
    ws = [t.rsplit('/', 1)[0] for t in s.split()]
    t = ' '.join(ws).replace('``', '"').replace("''", '"')
    t = re.sub(r' ([.,;:?!)\]])', r'\1', t); t = re.sub(r'([(\[]) ', r'\1', t)
    t = re.sub(r'([.;:?!])\1', r'\1', t)
    out, op = [], True                                            # quotation marks: opening, closing, opening ...
    for part in re.split(r'( ?" ?)', t):
        if part.strip() == '"': out.append(' "' if op else '" '); op = not op
        else: out.append(part)
    return ''.join(out).strip()


def texts(zpath, tok):
    z = zipfile.ZipFile(zpath); cat = collections.defaultdict(list)
    for line in z.read('brown/cats.txt').decode().split('\n'):
        if line.strip(): f, c = line.split(); cat[c].append(f)
    r = np.random.default_rng(SEED); out = []
    for c in sorted(cat):
        fs = sorted(cat[c]); r.shuffle(fs); n = 0
        for f in fs:
            ids = tok.encode(detok(z.read('brown/' + f).decode()))
            if len(ids) >= L and n < 8: out.append((f, c, ids[:L])); n += 1
    return out


def main():
    wpath, vocab, merges, brown, out = sys.argv[1:6]
    part, parts = map(int, (sys.argv[6] if len(sys.argv) > 6 else '0/1').split('/'))
    os.makedirs(out, exist_ok=True)
    T = texts(brown, BPE(vocab, merges))
    ids = np.array([t[2] for t in T]); order = np.random.default_rng(1).permutation(len(T)); fit = set(order[:20].tolist())
    w = load(wpath); w0 = None
    jobs = [('text', i) for i in range(len(T))] + [('shuffled', i) for i in range(len(T)) if i not in fit]
    jobs += [('untrained', i) for i in sorted(set(range(len(T))) - fit)[::5]] + [('eos', 0)]
    if part == 0:
        sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
        json.dump(dict(weights=sha(wpath), brown=sha(brown), vocab=sha(vocab), merges=sha(merges), script=sha(__file__), L=L, seed=SEED,
                       files=[t[0] for t in T], genres=[t[1] for t in T], fit=sorted(fit), numpy=np.__version__, python=platform.python_version(),
                       machine=platform.machine()), open(f'{out}/meta.json', 'w'), indent=1)
        np.savez_compressed(f'{out}/ids.npz', ids=ids.astype('u2'))
    for c, i in jobs[part::parts]:
        f = f'{out}/{c}_{i:03d}.npz'
        if os.path.exists(f): continue
        r = np.random.default_rng([SEED, i]); t0 = time.time(); x = ids[i]
        if c == 'shuffled': x = r.permutation(x)
        if c == 'eos': x = np.full(L, 50256)
        if c == 'untrained' and w0 is None: w0 = untrained(w, 0)
        R, A, lp, vn, on = forward(w0 if c == 'untrained' else w, x)
        assert np.isfinite(R).all() and abs(A.sum(-1) - 1).max() < 1e-4
        p, p1, a0 = profiles(A); perm = r.permutation(L)
        d = dict(dots=dots(R), dots_perm=dots(R[:, perm]), perm=perm, p=p, p1=p1, a0=a0, logprob=lp, ids=x, value_norm=vn, output_norm=on)
        if c == 'eos': d['attention'] = A[:, :, :256, :256]
        np.savez(f + '.tmp.npz', **d); os.replace(f + '.tmp.npz', f)
        print(c, i, round(time.time() - t0, 1), 's  loss', round(float(-lp.mean()), 3), flush=True)


if __name__ == '__main__':
    main()
