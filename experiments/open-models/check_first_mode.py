"""How much of a wave is left in the first singular modes of an attention matrix. Made-up scores c cos(w (i - j)) of a head that uses one RoPE band and
nothing else, causal, 128 tokens. For each of the first four key-side modes the share of its energy at w, with the mean counted.
Then the example of Three Models, Section 9: 1 + cos wn and cos wn - 1/2 are orthogonal, and without their means their phases agree."""
import numpy as np
n, i = 128, np.arange(128)
for w in (1., 2 * np.pi * 20 / n):
    for c in (.3, 1, 3, 8, 16):
        s = np.where(i[:, None] >= i, c * np.cos(w * (i[:, None] - i)), -np.inf); A = np.exp(s - s.max(1, keepdims=True)); A /= A.sum(1, keepdims=True); V = np.linalg.svd(A)[2]
        print(f'w {w:.3f}  c {c:>4}  share of the energy at w in modes 1 to 4:', *(2 * abs(V[:4] @ np.exp(-1j * w * i)) ** 2 / n).round(3))
u, v, w = 1 + np.cos(w * i), np.cos(w * i) - .5, 20
f, g = np.fft.rfft(u - u.mean()), np.fft.rfft(v - v.mean()); print(f'example: inner product {abs(u @ v):.1e}, phase difference {np.angle(f[w] * g[w].conj()):.1e}, share at w {abs(f[w]) ** 2 / (abs(f) ** 2).sum():.3f} and {abs(g[w]) ** 2 / (abs(g) ** 2).sum():.3f}')
