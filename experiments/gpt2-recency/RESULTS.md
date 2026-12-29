# Recency and harmonicity in GPT-2 small: results

> **Correction, 26 December 2026.** R1, R2, K1 and the section "k by layer" rest on a mean that was not taken correctly. For each distance `δ` it ran over all query
> positions. The queries near the start of a text have few keys, so each key gets much, and they occur only at short distances. So the mean falls with `δ`
> even when attention does not depend on `δ`. The numbers stay here as the record of what was run. The test with the same queries at every distance, and a new form of the
> hypothesis, are in [`../kernel-recheck`](../kernel-recheck). H1, H2, H2b, R3 and the phase test do not use this mean and are not affected.

Run on 25 December 2026 on a CPU, as planned in [DESIGN.md](DESIGN.md). One change: the Brown corpus has only six texts of science fiction, so there are 118 texts and not 120. Twenty are for the fit of κ, 98 for the tests. Check of the model: it continues "The dog" with "was found in a field near the intersection of West and West Streets.", and its loss is 3.68 on the texts, 7.58 on shuffled tokens and 10.99 untrained (log 50257 = 10.82).

| Test | Result |
|---|---|
| **H1, sink** | Holds. In 12 of the 13 layers the first token has the largest norm in every one of the 98 texts, up to 43 times the median norm. In the last layer it never has. But the untrained model shows it as well, in 12 of the 13 layers and in 90% or more of the texts. The first position can attend only to itself, so its attention output is one vector, while later positions average many. So this result does not support the maximum principle. What training adds is the size: the factor 43. |
| **H2, harmonicity** | Fails. The registered norm grows at every one of the 12 steps, in every text: the medians go from 156 to 9703. The fitted κ is -0.97. The norm also grows for κ = -1, -0.5, 0, 0.5 and 1. |
| **R1, form of the decay** | An exponential with a floor fits 133 of the 144 heads better than a power law with a floor (median R² in log p: 0.975 and 0.915). |
| **R2, Eichler band** | 16 heads of 144 have k in [1.2, 1.8] and R² ≥ 0.5 (19 without position 0). So the condition in the papers is met. But shuffled text gives 17 (22), an exponential fits 11 of the 16 (12 of the 19) better, and the number of heads falls steadily as the band moves up, with no gathering near 3/2. So this count is no evidence for the Eichler kernel. The untrained model has no head in the band. |
| **R3, growth of the coefficients** | The exponent of the partial sums of \|a_l\|² has the quartiles 1.02, 1.08 and 1.19; 32 of the 144 heads reach 1.25, the largest 1.64. The value vectors have the quartiles 1.01, 1.03 and 1.04. So most heads show the flat growth that *Every Context* expects. |
| **Phase of the leading singular modes** (`phase.py`) | No quadrature. Among the heads that the rule of the earlier package admits, 27% of the phase differences on text lie within π/8 of π/2, and 25% under random phases. On the repeated token it is 39%, 12% and 15% for 64, 128 and 256 positions. In no head do both modes hold half of their energy at one frequency. |

## What the relative norm says

The residual stream grows with depth, so we also divided by its norm. The quotient rises from 1.36 after the first layer to 1.77 after the fifth and then falls to 0.91. This is not evidence for harmonicity either. In the untrained model the quotient falls at every step (2.55 to 1.76), and on shuffled text it falls further (to 0.40) than on text. Neighboring positions are more alike than two random ones: the norm is 0.29 to 0.87 of its value after a random permutation, and in the last layer the advantage is almost gone.

## Added after the run: the form of the kernel (K1)

The rule is in [DESIGN.md](DESIGN.md), written before the fits. Each head is fitted on one half of the texts and judged on the other, by the error in log p. The table counts the heads, of 144, in which each form has the smallest error.

| | kernel (2 cosh(αδ/2))^(-3/2) + b | power law + b | exponential + b | two exponentials |
|---|---|---|---|---|
| text | 14 | 7 | 65 | 58 |
| shuffled text | 19 | 1 | 85 | 39 |
| untrained | 0 | 0 | 0 | 144 |

**K1 fails.** The kernel wins in 14 heads and not in more than half, and in fewer heads than on shuffled text. One against one on text, it beats the power law in 119 heads and the exponential in 11. The median R² in log p is 0.953 for the kernel, 0.905 for the power law, 0.967 for the exponential and 0.972 for two exponentials. The kernel is flat at short distances and attention is not: at distance 1 the attention is above the fitted kernel in 97% of the heads, by a factor of 2.1 in the median.

The second reading, with the error in p, agrees: the kernel wins in 5 heads on text, 4 on shuffled text and 0 untrained.

## Added after the run: the layer test with controls (H2b)

Medians over the texts, averaged over the first three, the middle seven and the last three of the 13 layers.

| | norm of Δx over norm of x, κ = (1-k)α | share of \|x\|² outside span(1, y^(1-k)) |
|---|---|---|
| text | 1.40, 2.14, 1.27 | 0.54, 0.84, 0.45 |
| shuffled text | 1.40, 2.21, 1.01 | 0.54, 0.83, 0.36 |
| untrained | 2.29, 1.89, 1.71 | 0.88, 0.61, 0.50 |

**H2b fails.** The last layers are lowest on text, but they are lowest in both controls too. So neither number supports harmonicity.

## k by layer

`results/results.json` has several definitions side by side, since "the k of a layer" depends on them. For the mean profile of a layer, fitted in p with a floor and without position 0: 0.74, 0.72, 1.16, 1.24, 1.34, 0.96, 0.92, 0.92, 0.84, 0.76, 0.64, 0.54. A straight line in log-log scale gives values from 0.63 to 1.14.

## A bound for the phase test

Let u1 and u2 be real vectors, orthogonal to each other, and let e1 and e2 be the shares of their energy, with the mean counted, at a common frequency ω with 0 < ω < π. Then their phase difference there satisfies

    |cos Δφ| ≤ sqrt((1 - e1)(1 - e2) / (e1 e2)).

By Parseval the inner product is zero: the part at ω, which is sqrt(e1 e2) cos Δφ for unit vectors, cancels the rest, and the rest is at most sqrt((1 - e1)(1 - e2)). Two singular vectors of a matrix are orthogonal. So if both hold more than 72.4% of their energy at one frequency, their phases differ by π/2 up to π/8, for every matrix. `phase.py` takes the mean away first. Then the two vectors need not be orthogonal, and the bound does not hold for its energies. The phase alone says nothing about RoPE; what can say something is that both modes hold their energy at one frequency.

## A correction

In the first run the untrained control was not fully random. An error in `run.py` left the trained bias vectors of the queries, keys and values in it, twelve vectors in all. A final check of the round found this. The program is corrected, and the control ran again with the same seed. All numbers of this control here are from the second run. The other conditions did not run again. The changes are small: in the middle layers the relative norm goes from 1.85 to 1.89 and the share from 0.58 to 0.61. No verdict changed, and no count in the table of K1. The first results are in the history of this folder, up to commit bec152a.

## What is not settled here

GPT-2 has learned absolute positions, 12 layers and 124 million weights. Nothing here speaks about models with RoPE or ALiBi, or about larger ones. The same questions for a small model with RoPE and one with ALiBi are in [`../open-models/RESULTS.md`](../open-models/RESULTS.md).

## Files

`results/results.json` (all numbers), `results/results-heads.json` (the fits of each head), `results/phase.json` (each head of the phase test), `results/results-summary.npz` (mean profiles of each head, norms by text, layer and position, and the sums that give the norms for every κ), `results/ids.npz` (the tokens), `results/meta.json` (checksums). Added after the run: `kernel_form.py` with `results/profiles-halves.npz` (mean profiles of each half) and `results/kernel-form.json`, and `solutions.py` with `results/solutions.json`. `solutions.py` runs the model again and needs the weights. The raw file of each text (446 MB in all) is not in git. The files are in the private dataset [jzfitch/papers-model-tests-raw](https://huggingface.co/datasets/jzfitch/papers-model-tests-raw), in `gpt2/data`. `run.py` writes the same files again in about ten minutes from the weights with the checksum in `meta.json`.
