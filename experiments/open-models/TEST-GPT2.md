# Test of the programs on GPT-2 small

> **Correction, 26 December 2026.** The mean by distance used in Q1 and Q2 is not right, because it takes other query positions at each distance. See
> [`../kernel-recheck/DESIGN.md`](../kernel-recheck/DESIGN.md).

Run on 25 December 2026 on a CPU, before any model of [DESIGN.md](DESIGN.md). GPT-2 has learned positions and no rotation. Its results were known from [`../gpt2-recency`](../gpt2-recency), so this is a test of the programs and a second control for Q4. The results are in [`results/gpt2.json`](results/gpt2.json), and for each head the errors of the four fits of Q1, the energies and peaks of Q4 and the mean profiles are in `results/gpt2-heads.npz`.

| Question | Result on GPT-2 small | Known before |
|---|---|---|
| Q1, form of the decay | The kernel is best in 12 of 144 heads on text, 18 on shuffled text, 0 untrained. Fails. | 14, 19, 0 |
| Q2, `k = 3/2` | In the band: 19 heads on text, 22 on shuffled text, 0 untrained. The power law beats the exponential in 7 of the 19. Fails. | 19, 22, 0 and 7 |
| Q3, harmonic solutions | The last layers are lowest on text and in both controls. No support. | the same |
| Q4, phase | No head has a band, on text, on shuffled text, on random tokens or untrained. As it should be for a model without rotation. | new rule |
| Q4b, line in the log attention | No head of 144 has a line on text or untrained, and one has it on shuffled text, on random tokens and on one token repeated. As it should be. One head has entries below 1e-30, which the program cuts. We computed this after the test, when Q4b was added. | new rule |
| Q5, mode 0 | The slope is 0.17 on text, 0.25 on shuffled text and 0.30 untrained. None is in [0.5, 2]. There are no checkpoints, so the course of training is not tested. | |
| Q6, recurrence | The second root is at most 0.34, and never near 0.80. It is outside all nulls in 2 of 13 layers, in both cases just below the smallest null. In layer 11 the roots are complex. Fails. | |
| Q7, closure | On both halves `η` is above the 95 % level of its null in layers 2, 5, 7 and 10 (0.49 to 0.74, null 0.26 to 0.53), and inside the null in layer 12. Fails. | |

## What the test changed

- **The last layer.** The library gives the last hidden state after the final normalization. The inner products of the last layer were therefore 4 % off at first. The program now reads the output of the last block itself.
- **The rule of Q6.** It did not say in how many layers, or that the root has to be near 0.80. Both are in it now.
- **The rule of Q4.** With position 0 and with 1 to 3 periods in 128 tokens, 56 % of the heads of GPT-2 had a "band". So the rule was wrong, and we changed it before any other model. [DESIGN.md](DESIGN.md) has the new rule.

## Agreement with the earlier program

The forward pass in `../gpt2-recency` is written in numpy and shares no code with the one here. Two things are shared: the function that turns the files of the corpus into text, and the fits of Q1. So the agreement in Q1 is no test of the fits. On the same texts the mean attention by distance agrees to 4·10⁻⁶, the attention to position 0 to 8·10⁻⁶, the log probabilities to 1.1·10⁻⁴, and the inner products of the residual stream to a relative 10⁻⁶. The counts in the table differ a little, because the texts were chosen differently, 100 here and 98 there.

The raw files (1.1 GB) are not in git. `measure.py` makes them again in about 15 minutes, with three processes on four processor cores.
