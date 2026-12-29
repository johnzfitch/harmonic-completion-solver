# Recency and harmonicity in GPT-2 small: design

> **Correction, 26 December 2026.** The mean by distance used in R1, R2 and K1 is not right, because it takes other query positions at each distance. See
> [`../kernel-recheck/DESIGN.md`](../kernel-recheck/DESIGN.md).

Written on 25 December 2026 before the run. R2 and R3 were added after the first 25 prompts had run and before any output was read; the run was then started again from the beginning. Forward passes only, on a CPU.

## What is tested

The protocol is the one in Section 5 of *The Transformer as Harmonic Completion Solver* (steps 1 to 5), on GPT-2 small instead of a larger model. The same forward passes give the decay of each head with the distance, which *Shadow KV*, *Two Apparatuses* and *Three Models* speak about.

- **H1, sink (Hypothesis 3.2 of the note).** In most of the layers the activation at position 0 has a larger norm than at every other position. *Test:* for each layer, the share of prompts with `|x_0| > max_{j>0} |x_j|`. The layer counts if the share is above one half. H1 fails if at least half of the layers do not count.
- **H2, harmonicity (Hypothesis 3.1).** `|Δ^κ x|` falls with every layer, where `Δ^κ x_j = -(x_{j+1} - 2 x_j + x_{j-1}) + (κ/2)(x_{j+1} - x_{j-1})`. One κ for the model, by least squares over all layers on 20 prompts that are used for nothing else. *Test:* the median over the 100 other prompts of the Frobenius norm over the inner positions, layer by layer. H2 holds if the 13 medians decrease. It fails if they increase from the first to the last layer.
- **R1, decay of the heads (step 5).** `p_h(δ)` is the mean attention at distance δ. Two fits for each head, on δ = 1 .. 255: a power law `C δ^{-k} + b` and an exponential `C e^{-m δ} + b`, both by least squares in log p with b ≥ 0. We report which one is better, and k by layer. *Two Apparatuses* gives k ≈ 1.57 for layer 2.

- **R2, the Eichler band (*Every Context*, Hypothesis on kernel decay; *Shadow KV*, the test of Hypothesis 7.1).** `C δ^{-k} + b` by nonlinear least squares in p itself, as these papers say. They call it a confirmation if a significant subpopulation of the heads has k in [1.2, 1.8] and R² ≥ 0.5. *What we add:* a count alone says little, since exponents spread over some range and part of them falls into any band. So we count the same thing for the shuffled text and for the untrained model, and we count how many of the heads in the band are fitted better by the exponential.
- **R3, growth of the coefficients (*Every Context*, Hypothesis on the coefficient growth).** `sum_{l ≤ X} |a_l|^2 ~ X^k`, where a_l is the output of a head at position l. A cusp form of weight 3/2 needs k = 1.5, and bounded value vectors allow at most 1. We fit the slope for X from 32 to 512, together with the growth of the norms of the value vectors.

*The Measure Deformation Bridge* names H2 as "the one experiment"; the same numbers answer it.

## What is also reported, and is not a test

The registered norm grows when the residual stream grows. So we also report the norm divided by `|x|`, and the same with position 0 left out. We chose these before the run, but the note does not name them.

## Controls

- **Order of positions.** The columns of the residual stream are permuted at random. This shows how large `|Δ x|` is when neighboring positions have nothing to do with each other.
- **Untrained model.** The same architecture with the initial distribution of GPT-2 (normal, standard deviation 0.02, residual projections divided by sqrt(24)), one seed, 20 prompts. *Corrected after the run:* in the first run the bias vectors of the queries, keys and values had kept their trained values, because of an error in `run.py`. A final check found it. We corrected the program and ran this control again, with the same seed.
- **Text without order.** The tokens of each prompt shuffled. What is left of the decay comes from the positions.
- **One token repeated.** 512 times the end-of-text token, the setting in which *Three Models* reports BLOOM-560m.

## Data

120 texts of the Brown corpus, eight from each of its 15 genres, chosen with seed 20261225, the first 512 tokens of each. Twenty of them (seed 1) are only for the fit of κ. GPT-2 small, the file `gpt2-pytorch_model.bin` that Hugging Face published in 2019; its SHA-256 is in `data/meta.json`. No start token is added, so position 0 holds the first token of the text.

## What is kept

| Object | Kept |
|---|---|
| Token ids of all prompts | in full |
| Residual stream, 13 layers x 512 x 768 for each prompt | not stored (18 MB for each prompt, 2.2 GB in all). For each prompt, layer and position we store the six inner products of `x_{j-1}, x_j, x_{j+1}`; they give every norm above for every κ. The rest can be regenerated from the weights, the ids and the script. |
| Permuted control | the same inner products |
| Attention, 144 heads x 512 x 512 for each prompt | not stored (151 MB for each prompt, 18 GB in all). For each prompt, head and distance we store the mean, with and without the first position as target, and the attention to position 0 for each query. |
| Attention on the repeated token | first 256 positions, in full, single precision |
| Norms of the value vectors and of the outputs | in full, for each prompt, head and position |
| Logits | log probability of the next token, for each position |

Files over a few megabytes stay out of git; `RESULTS.md` names them with their checksums.

## Added after the run: the form of the kernel, and the layer test with nulls

Written on 25 December 2026, after the results for H1 to R3 were known and before any fit or pass described in this section.

**Why.** The papers put the present at `y = 1` and content of age `A` at `y = e^{-αA}`. The balanced Eichler kernel `(yy')^{k/2} (y + y')^{-k}` between two positions at distance `δ` is then `(2 cosh(αδ/2))^{-k}`. It is flat for `δ` far below `1/α` and falls like `e^{-kαδ/2}` beyond. So a power law in `δ`, which R1 and R2 fitted, is not the prediction of the kernel.

**K1, form of the decay (`kernel_form.py`).** The curve is `p1`, the mean attention at distance `δ = 1 .. 255` without position 0 as target. The 98 test texts are split into two halves of 49, every second one; the shuffled texts in the same way, the 20 untrained runs into 10 and 10. For each head, four forms are fitted on the first half and compared on the second:

- the kernel: `C (2 cosh(αδ/2))^{-3/2} + b`
- a power law: `C δ^{-p} + b`
- an exponential: `C e^{-mδ} + b`
- two exponentials: `C1 e^{-m1 δ} + C2 e^{-m2 δ}`

The first three have three parameters, the last has four. All constants are at least 0. The error is the mean square of the difference in log p, in the fit and in the comparison. The same is done with squared error in p itself, as a second reading and not as the test.

*Rule.* The kernel wins in a head if it has the smallest error of the four on the second half. The hypothesis passes if the kernel wins in more than half of the heads on text and in more heads than on shuffled text and in the untrained model. It fails otherwise. We also report the comparison with the power law and the exponential alone.

**H2b, the layer test with nulls (`solutions.py`).** For each of the 13 layers, two numbers: the norm of `Δ^κ x` divided by the norm of `x` over the inner positions, now with `κ = (1-k)α`, `k = 3/2`, `α = log(100)/512`; and the share of `|x|²` outside the solutions of `L_k u = 0`, that is outside the span of `1` and `y^{1-k}` over the 512 positions, with `y = 1/100` at the first position. The second number needs a new pass, since the residual stream was not stored.

*Rule.* Either number supports the hypothesis if the median over the texts, averaged over the last three layers, is below its average over the first three layers and below its average over the seven layers between, and if this is not so on shuffled text and in the untrained model.
