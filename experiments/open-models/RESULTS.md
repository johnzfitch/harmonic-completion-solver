# Results for Pythia-160m and BLOOM-560m

> **Correction, 26 December 2026.** The rows Q1 and Q2 rest on a mean that was not taken correctly. For each distance `d` it ran over all query
> positions. The queries near the start of a text have few keys, so each key gets much, and they occur only at short distances. So the mean falls with `d`
> even when attention does not depend on `d`. The numbers of Q1 and Q2 stay here as the record of what was run. The test with the same queries at every distance, and a new form of the
> hypothesis, are in [`../kernel-recheck`](../kernel-recheck). Q3 to Q7 do not use this mean and are not affected.

Run on 25 December 2026 on a CPU, after the design was committed. Forward passes only. GPT-2 small is the test model of [TEST-GPT2.md](TEST-GPT2.md) and stands here for comparison. The three models have three position encodings: RoPE, ALiBi and learned positions. The rules are in [DESIGN.md](DESIGN.md).

**In short.** The six questions of the first design (Q1 to Q3, Q5 to Q7) fail in both models, as they did in GPT-2. (Q5 needs checkpoints, so for BLOOM and GPT-2 we saw only its slope.) Q4 cannot be answered with its first rule, because that rule can hardly find a band. The new rule Q4b finds the RoPE frequency in 76 % of the heads of Pythia, 4 % of BLOOM and none of GPT-2. One part of its rule is not met: Pythia before training already has 71 %.

| Question | Pythia-160m, 144 heads | BLOOM-560m, 384 heads | GPT-2 small, 144 heads |
|---|---|---|---|
| Q1: the kernel is the best of four forms (text, shuffled, untrained) | 24, 22, 0. **Fails** | 119, 115, 0. **Fails** | 12, 18, 0. Fails |
| Q2: exponent in [1.2, 1.8] (text, shuffled, untrained) | 24, 18, 0; the power law is better in 13 of the 24. **Fails**, 1.5 times 18 is 27 | 36, 44, 48. **Fails** | 19, 22, 0. Fails |
| Q3: the last quarter of the layers is lowest | on text and in both controls. **No support** | the same. **No support** | the same |
| Q3: position 0 has the largest norm in more than half of the texts | in 0 of 13 layers; before training in 12 | in 21 of 25 layers; before training in 24 | in 12 of 13; before training in 12 |
| Q4: heads with a band in the first two modes | 0 | 0 | 0 |
| Q4b: heads with a line at 1 radian (text, shuffled, random tokens, one token, untrained) | 109, 127, 134, 142, 102 | 15, 3, 6, 20, 1 | 0, 1, 1, 1, 0 |
| Q5: slope and correlation in the last quarter | 0.17 and 0.75. **Fails** | 0.18 and 0.76 | 0.17 and 0.76 |
| Q6: layers with a second root between 0.7 and 0.9 | 0 of 13; the largest root is 0.53. **Fails** | 0 of 25; the largest is 0.42. **Fails** | 0 of 13. Fails |
| Q7: `η` below the 5 % level of its null on both halves | at none of 5 layers. **Fails** | at none of 5; at two layers on one half. **Fails** | at none of 5. Fails |

## What each question gave

**Q1.** In Pythia two exponentials are best in 47 heads and an exponential with a floor in 46. In BLOOM two exponentials are best in 197. The kernel has a flat top, and this is what the heads do not show. In BLOOM the kernel is best in 31 % of the heads, but it is best on shuffled text in 30 %, so it is not about the text.

**Q3.** The numbers of the relative norm in the first quarter, the middle and the last quarter are 2.12, 1.99, 1.27 for Pythia on text, 2.11, 1.93, 0.84 on shuffled text and 2.31, 1.96, 1.83 before training. For BLOOM they are 2.20, 2.15, 1.16, then 2.21, 2.17, 0.91, then 2.36, 2.17, 2.05. The fall with depth is there without training and without the order of the words.

**Q3, position 0.** In Pythia before training the first token has the largest norm in 12 of 13 layers, because it attends only to itself. Training removes this. At step 16 it is so in 6 layers, at step 64 in one, at step 256 in two, and from step 512 on in none. In the trained model the norm is largest at the last token in no text. In BLOOM and GPT-2 it stays.

**Q4 and Q4b.** The first rule finds no band, because the common peak of the two modes is outside its bins in all but one of the 672 heads. In 639 it is at the lowest frequency, one period in 128 tokens. For the second, BLOOM and GPT-2 have 4 % and 0 % on text, and Pythia has 76 %. We had also asked for twice the share of Pythia before training, which is 71 %. **By this part the rule is not met.** RoPE is in the untrained model too, so for the question of the encoding it was the wrong control. What training changes is the strength of the line, the amplitude of the wave in `l(d)`:

| Step | 0 | 1 | 4 | 16 | 64 | 256 | 512 | 1000 | 2000 | 4000 | 16000 | 64000 | 143000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Median amplitude over the heads | 0.018 | 0.018 | 0.017 | 0.027 | 0.022 | 0.028 | 0.026 | 0.025 | 0.034 | 0.047 | 0.067 | 0.104 | 0.159 |
| Heads with a line | 102 | 102 | 102 | 117 | 110 | 99 | 86 | 73 | 84 | 88 | 109 | 110 | 109 |

In BLOOM and GPT-2 the median is 0.014 and 0.013 on text, and 0.004 and 0.003 before training.

The program sets entries below 1e-30 to 1e-30 before it takes the logarithm. In the trained Pythia 43 heads have such entries on text, and in 19 of them it is more than half. Of the other 101 heads 82 have a line, with the median amplitude 0.12. At step 64,000 there are 8 such heads and before that none. BLOOM and GPT-2 have one or two in each condition, or none.

**Q5.** Over the thirteen checkpoints the correlation with the predicted spectrum does not rise. It falls from 0.83 to 0.75, with a rank correlation with the step of -0.86. The slope stays near 0.2. The predicted value is 1.

**Q6.** The second root is far from 0.80 in every layer. *The Reversal Curse* reports `b` = 1.80 for the residual stream of Pythia-160m, which means a second root near 0.8. We get `b` between 0.97 and 1.40. At least a part of the difference comes from the fit. If we average the spectra over the texts first and start at the fourth value, the second root is between 0.7 and 0.9 in 5 of the 13 layers of Pythia, 5 of 13 of GPT-2 and 12 of 25 of BLOOM. For Pythia `b` is then between 1.30 and 1.85. But before training it is so in 13, 10 and 0 layers, and with another first value these counts change. So such a root is no sign of what a model has learned. If we fit each text alone, it is so in no layer. We tried this with the first values 1, 2, 3, 4, 6 and 9 on 20 texts.

**Q7.** In Pythia `η` is above the 95 % level of the null at layers 2, 5, 7 and 10 (0.49 to 0.75), so the commutator lies further outside the span than for noise. At layer 12 it is inside the null. In BLOOM it is below the 5 % level at layers 14 and 19 for one half of the texts (0.33 and 0.35 against 0.35 and 0.40), but not for the other half.

## What was not run

`Llama-3.2-1B` and `Mistral-7B` need a GPU. So nothing here is about large models.

## Notes

- The conditions `text` and `shuffled` have 100 texts. Pythia before training has 100 as well, BLOOM and GPT-2 before training have 20.
- Steps 0 and 1 of Pythia give identical outputs. So the thirteen checkpoints are twelve different models.
- For the last checkpoint we took the revision `main` of Pythia-160m, which by its model card holds the weights after step 143,000, stored in half precision. The other checkpoints are stored in single precision. All runs were in single precision. Commits and checksums of all weights are in [`results/weights.json`](results/weights.json).
- The fast SVD of LAPACK did not converge for one attention matrix of Pythia with entries near 1e-45. The program then uses the slower `gesvd`. We added this after the first start and started all runs again.
- One run of BLOOM was stopped for lack of memory before it wrote a file, and ran again alone.
- `results/` has for each model the numbers of all questions and, in the `npz` files, the fits, peaks and mean profiles of each head. The saved data of the runs (about 10 GB) are not in the repository. They are in the private dataset [jzfitch/papers-model-tests-raw](https://huggingface.co/datasets/jzfitch/papers-model-tests-raw), in `open/gpt2-final`, `open/pythia`, `open/bloom` and `open/pythia-step*`. `measure.py` also makes them again.
