# Research Note: The Transformer as Harmonic Completion Solver

*MLP as holomorphic part, attention as Eichler integral*

John Zachary Fitch (zack@internetuniverse.org) · ORCID [0009-0007-7953-1531](https://orcid.org/0009-0007-7953-1531)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25740864.svg)](https://doi.org/10.5281/zenodo.25740864)

**DOI:** [10.5281/zenodo.25740864](https://doi.org/10.5281/zenodo.25740864) (all versions; resolves to the latest). Release `v1.0.0` is archived as [10.5281/zenodo.25740865](https://doi.org/10.5281/zenodo.25740865).

The paper is [`research-note-harmonic-completion.pdf`](research-note-harmonic-completion.pdf), 10 pages. This repository also has the LaTeX source and the code.

## Abstract

Up to normalization, a transformer layer combines two operations. The MLP applies a nonlinear function at each position, and attention takes a kernel-weighted sum over the positions. A harmonic Maass form, an object from the theory of modular forms, has two parts: a holomorphic function, and an Eichler integral, which is not holomorphic. We set out the analogy between the two decompositions. We say which facts about harmonic Maass forms it draws on, what it predicts, what it does not say, and what one experiment can settle. The predictions are hypotheses about trained models. We ran the experiment on three small models. The first prediction, that the residual stream becomes harmonic with depth, fails in all three. The second, that the first token has the largest activations in most layers, holds in two of them and fails in the third. Where it holds, it holds with random weights too, so it is no evidence for the analogy.

## Files

| Path | What it is |
|---|---|
| `research-note-harmonic-completion.pdf` | the paper |
| `research-note-harmonic-completion.tex` | its LaTeX source |
| `experiments/` | the measurements on trained models: plan, programs, results |
| `shadow_series.bib` | the bibliography |

## Running the programs

The two folders in `experiments/` hold the measurements on trained models. In each, `DESIGN.md` has the plan, `RESULTS.md` the results, and `results/` the numbers. The saved data of the runs are too large for this repository (about 10 GB for `open-models`) and are in a private dataset; the programs make them again from public models.

## Lean proofs

Results of this paper are proved in Lean 4 with Mathlib, in [`lean/HarmonicCompletion`](https://github.com/johnzfitch/lean-proofs/tree/main/lean/HarmonicCompletion) of the repository [`lean-proofs`](https://github.com/johnzfitch/lean-proofs). The `README.md` there says which statements are proved, where the formal statement differs from the paper, and what is not formalized.

## The source

The LaTeX source uses Etch & Sketch, my own LaTeX style, which is not public. So the PDF in this repository is the reference copy, and the source is here to be read.

## Use of AI

The paper says in its text what language models did in this work.

## License

The paper, its figures, the stored outputs and the data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the code is under the MIT License. See [`LICENSE`](LICENSE).
