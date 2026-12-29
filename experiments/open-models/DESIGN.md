# One pass through open models: design

> **Correction, 26 December 2026.** The mean by distance used in Q1 and Q2 is not right, because it takes other query positions at each distance. See
> [`../kernel-recheck/DESIGN.md`](../kernel-recheck/DESIGN.md).

Written on 25 December 2026, before any run of a model named here. Only Q4b is later, as said there. GPT-2 small was used to test the programs. Its results were known before, from [`../gpt2-recency`](../gpt2-recency).

The results for Pythia-160m and BLOOM-560m are in [RESULTS.md](RESULTS.md).

One pass through a model answers seven questions of eight papers. Forward passes only. `measure.py` makes the pass and saves, `analyze.py` reads only what was saved.

## Models

| Model | Position | Heads | Why |
|---|---|---|---|
| `EleutherAI/pythia-160m` | RoPE | 144 | the model of the papers; its checkpoint `step0` is the true untrained model |
| the same at steps 1, 4, 16, 64, 256, 512, 1000, 2000, 4000, 16000, 64000, 143000 | RoPE | 144 | the course of training |
| `bigscience/bloom-560m` | ALiBi | 384 | the control without rotation |
| `meta-llama/Llama-3.2-1B`, `mistralai/Mistral-7B-v0.3` | RoPE | 512, 1024 | the models of older runs, if a GPU is at hand |

## Texts and conditions

100 texts of the Brown corpus with 512 tokens, spread over its 15 genres, seed 20261225. The even texts are the first half and the odd ones the second.

| Condition | What it shows |
|---|---|
| `text` | the measurement |
| `shuffled` | the same tokens in random order: what is left comes from the positions |
| `random` | random tokens, 12 sequences |
| `repeated` | one token repeated: only the position can matter |
| `untrained` | the same architecture with random weights, 20 of the texts; for Pythia `step0`, all 100 |

## Questions and rules

**Q1. Which form has the decay of a head?** (*Every Context* 8.1, *Shadow KV* 7.1.) The four forms and the rule of `../gpt2-recency/DESIGN.md`, K1: fit on one half, compare on the other. *Passes* if the kernel `C (2 cosh(αδ/2))^{-3/2} + b` has the smallest error in more than half of the heads on text, and in more heads than on shuffled text and in the untrained model.

**Q2. Do heads single out `k = 3/2`?** (*Three Models*, Hypothesis 10.8 and Remark 10.10.) `C δ^{-k} + b` by least squares, distances 1 to 255, without position 0. *Passes* if at least 1.5 times as many heads have `k` in [1.2, 1.8] and `R² ≥ 0.5` on text as on shuffled text and in the untrained model, and the power law beats the exponential in more than half of them.

**Q3. Does the residual stream approach the harmonic solutions with depth?** (*Every Context*, the harmonic completion note, *The Bridge*.) The two numbers of H2b in `../gpt2-recency/DESIGN.md`, and the rule of Hypothesis 5.1 of the note: the last quarter of the layers against the first quarter and the middle half. Also the share of the texts in which position 0 has the largest norm.

**Q4. Does the phase show RoPE?** (*Three Models*, Section 9.) Positions 1 to 128. Position 0 is left out, because a head that looks at it has a first mode with one peak, and the energy of a peak is spread over all frequencies. For the two leading key-side singular modes: the share of the texts in which the phase difference at the common peak is within π/8 of π/2, and the median over the texts of the smaller of the two energy shares at that frequency. The null permutes the 128 positions of both modes in the same way, 200 draws. A head *has a band* if its energy share is above the 95 % level of the null and the peak is within one step of a RoPE frequency of Pythia-160m, that is, at 5 to 7 or 19 to 21 periods in 128 tokens (0.32 and 1 radian for each token). *Supported* if at least twice as large a share of the heads has a band in Pythia as in BLOOM, and more than in Pythia before training. The lower RoPE frequencies are left out, because a smooth decay also puts its energy there. GPT-2 has learned positions and no rotation, so it is a second control. We changed this rule after the test on GPT-2 and before any other model: with position 0 and with 1 to 3 periods, 56 % of the heads of GPT-2 had a "band".

**Q4b. Is there a line at a RoPE frequency in the logarithm of the attention?** We added this on 25 December, after Q4 was computed for Pythia-160m and before Q4b was computed for any model. Q4 can hardly find what it looks for. In a head that uses one RoPE band and nothing else, the first singular mode has only a small part of its energy at that frequency, because attention has no negative entries. For the scores `c cos(i-j)` with `c` from 0.3 to 16 it is less than 1 % (`check_first_mode.py`). And in most heads the common peak of the two modes is at one period in 128 tokens, where a slow decay has its energy, and the rule does not count this peak. (Proposition 9.5 of *Three Models* bounds the energy of the first mode with its mean. Q4 takes the mean away, so the bound does not hold for its numbers.) On made-up heads with a RoPE band (`check_line.py`, 40 for each case), Q4 found the band only in the strongest case, in 13 of 40. The new measure is `l(d)`, the mean of `log A(i, i-d)` over the texts and over the rows `i` = 65 to 128, for `d` = 1 to 64. Softmax adds a constant to each row of the scores, and here every row has every distance, so `l(d)` is the mean score at distance `d` up to one constant. Entries below 1e-30 are set to 1e-30, because single precision does not hold the smallest ones. For these heads the statement on the constant is not exact, and we count them. We remove `1, d, log d, 1/d` and the waves with 0.316 and 0.1 radian for each token. Then `ω` runs from 0.8 to π, and we look for the `ω` that explains the largest share of what is left. Pythia-160m rotates with eight frequencies, and the largest is 1 radian for each token. So all frequencies above 1 are a control. A head *has a line* if the peak is within 0.05 of 1 on both halves of the 12 texts whose attention is stored. In the made-up heads with noise 1 in the scores, Q4b finds a wave with amplitude 0.1 or more in 40 of 40, and with noise 3 one with amplitude 0.3 or more. Without a wave, or with a wave of 1.7 radian, it finds a line in 0 of 40. All cases are in [`results/check_line.txt`](results/check_line.txt). *Supported* if at least twice as large a share of the heads has a line in Pythia on text as in BLOOM, in GPT-2 and in Pythia before training. After the runs we corrected the reason given here and added the sentences on the entries below 1e-30. The rule did not change.

**Q5. Does mode 0 grow in training, and does the spectrum approach `|Γ(3/4 + iξ)|²`?** (*Three Models*, Hypothesis 10.6 and Remark 10.7.) Cosine modes 0 to 31 of the residual stream in the position, with `ξ_n = nπ / log 100`. First subtract the mean over the texts. *Passes* if, averaged over the last quarter of the layers, the correlation between the log energies of modes 0 to 6 and `log |Γ(3/4 + iξ_n)|²` rises over the checkpoints, with a rank correlation with the step of at least 0.7, and in the last checkpoint the slope between them is in [0.5, 2]. On shuffled text the slope must not be in this range.

**Q6. Do the singular values obey `u_{n+1} = b u_n + a u_{n-1}` with a second root near 0.80?** (*The Reversal Curse*, *The Two-Hop Curse*.) The first 128 positions, all layers. *Passes* if in more than half of the layers the second root in the trained model lies between 0.7 and 0.9 and outside the range of three nulls: Gaussian rows with the mean and the covariance of the layer, the power law fitted to the values, the untrained model. The interval and the share of the layers were added after the test on GPT-2 and before any other model.

**Q7. Do the shifts of the context close like `sl(2)`?** (*Every Context* 8.3, *Classical Foundations* 10.2.) Eight sessions of 32 tokens from other texts, then 256 tokens of a text. `T` puts 10 neutral tokens in front, `S` reverses the order of the sessions. `P_S` and `P_T` are fitted at the 256 tokens, at five layers and for each half of the texts alone, so each fit has 12,800 tokens. `η` is the part of the commutator outside the span of `R_S, R_T, R_ST`. *Passes* if on both halves `η` is below the 5 % level of its null in the same layers. The null: the differences `H_S - H` and `H_T - H` are replaced by independent noise with the same covariance, 40 draws. *What differs from the paper:* there the sessions are an injected shadow and `S` changes their weights. Here `S` changes their order. Five tokens for each dimension allow at most 2,560 dimensions. Mistral-7B has 4,096 and gets about three tokens for each, so it needs more texts.

## What is kept

| Object | Kept |
|---|---|
| Token ids, configuration, versions, checksum of `measure.py` | in full |
| Mean attention by distance, with and without position 0; attention to position 0 | each text and head, float32 |
| Attention, first 129 positions | the first 12 texts of each condition in full; for all texts eight singular values and the first two key-side singular vectors |
| Residual stream (Pythia-160m: 20 MB for each text) | not stored. For each text and layer: 32 cosine coefficients with all components, the part along `y^{1-k}`, the inner products of neighbors, 128 singular values. For each condition and layer: mean and eigenvalues of the covariance. The rest can be made again from the ids. |
| Closure test | for each layer and half the matrices `HᵀH`, `HᵀH_γ`, `H_γᵀH_γ` in float64 |
| Log probability of the next token | in full |
