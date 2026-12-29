"""Made-up heads for Q4 and Q4b of DESIGN.md: which rule finds a RoPE band that is there? usage: check_line.py
Scores: noise for each pair and each key, a decay, and a wave c cos(w d + phase). `rope` has the frequencies 1 and 0.316, `other` has 1.7."""
import numpy as np
import analyze as a

r = np.random.default_rng(3); n = 129; i = np.arange(n); d = (i[:, None] - i[None]).astype(float)


def head(kind, c, noise, phase, texts=12):
    out = []
    for _ in range(texts):
        S = noise * (r.normal(size=(n, n)) + r.normal(size=n)[None]) - (.06 * abs(d) if kind == 'alibi' else 1.2 * np.log1p(abs(d)))
        if kind == 'rope': S = S + c * (np.cos(d + phase) + np.cos(10 ** -.5 * d + 1))
        if kind == 'other': S = S + c * np.cos(1.7 * d + phase)
        S = np.where(d >= 0, S, -np.inf); A = np.exp(S - S.max(1, keepdims=True)); out.append(A / A.sum(1, keepdims=True))
    return np.array(out)


if __name__ == '__main__':
    print('kind    noise  amplitude  Q4: band  Q4b: line   (of 40 heads)')
    for kind in ('rope', 'plain', 'alibi', 'other'):
        for noise in (1, 3):
            for c in ((.03, .1, .3, 1, 3) if kind in ('rope', 'other') else (0,)):
                A = np.stack([head(kind, c, noise, r.uniform(0, 2 * np.pi)) for _ in range(40)], 1)            # texts, heads, n, n
                a.read = lambda *_: np.linalg.svd(A[..., 1:, 1:], full_matrices=False)[2][:, None, :, :2]
                pk = np.array([w[S.argmax(-1)] for _, w, S, _ in (a.line(A[0::2]), a.line(A[1::2]))])
                print(f"{kind:7s} {noise:5d}  {c:9.2f}  {a.q4('', '')[0]['heads_with_a_band']:8d}  {int((abs(pk - 1) <= .05).all(0).sum()):9d}", flush=True)
