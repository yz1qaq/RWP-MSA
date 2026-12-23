# Reversible Weight Programming for Multimodal Sentiment Analysis in Pretrained Language Models

[中文说明](README.zh-CN.md) · [Reproduce the paper](followup/README.md) · [Input files](docs/inputs.md) · [Environments](docs/experiments.md) · [Prompts](docs/prompts.md) · [Method](docs/method.md)

**Can two programs agree on every class prediction and still respond differently when two units are restored?** This repository tests that question by writing the same fitted sentiment rule into different groups of existing feed-forward units. A dedicated pair carries a single modality and contrast. Mixed pairs share acoustic and visual coordinates. The intervention restores the saved input rows, biases and output columns and clears the added inputs to those units.

Version **v1.2.0** includes the [calibration and layout experiments](followup/addon), [pair assignments](followup/pairs), [controlled transfers and placement tests](followup/transfer), [decoder controls](followup/addon/code/q8eval.py), their protocols and the aggregate measurements. The encoder rule uses supervised fits on frozen features and no encoder backpropagation. Speech and vision require input projections. The LoRA, fine-tuning and learned fusion comparisons use gradients.

## Check the main claims on a CPU

Use standard Python 3.10+ without `-O`. After cloning, the following checks work offline with no dataset, model, API account or extra Python package. The output directory must be new. Omit `--out` for a read-only check.

```bash
git clone --branch v1.2.0 https://github.com/yz1qaq/RWP-MSA.git
cd RWP-MSA
python3 -B paper.py --out ../rwp-report
python3 -B -m unittest discover -s tests
```

[paper.py](paper.py) checks digests and runs both aggregate verifiers. It reconstructs headline comparisons from the axis and fold records. The output contains `headline.json`, `followup.json`, `figures/figure6.csv` and `figures/figure8.tsv`. The [small pair example](examples/pairs.py) uses synthetic inputs. The [model workflow](followup/README.md#model-replay) regenerates predictions and bootstrap inputs on a compute host.

### What the measurements mean

| Standard split | Clips | Eligible for response probes | Dedicated VP error | Median mixed VP error |
|---|---:|---:|---:|---:|
| CH-SIMS v2 | 1,034 | 1,022 | 1.05% | 50.01% |
| CMU-MOSEI | 4,659 | 4,569 | 1.68% | 50.05% |
| MELD | 2,608 | 2,595 | 1.05% | 50.06% |
| CREMA-D | 2,453 | 2,453 | 0.80% | 50.13% |

**Visual polarity (VP).** Each cell uses the largest relative error across the targeted response, three other audiovisual responses and two text scores. The mixed column takes the median over ten layouts per dataset. Lower is better. Each mixture agrees with the dedicated layout on every tested class before restoration. Restoring a dedicated pair and deleting the ideal term differ in 103 of 43,016 decisions across four withdrawal targets. A model with separate access to each additive coefficient can remove a term directly.

**Video-disjoint evaluation.** On CH-SIMS v2 the analytically calibrated program gains 2.96 macro-F1 points and 3.32 accuracy points over its text-only state. Of 478 clips with conflicting text and visual ratings, the visual effect agrees with the fitted term on 476 and with the human visual rating on 358. Fidelity to the rule and agreement with people are separate outcomes.

## Recompute from licensed inputs

1. Obtain inputs on the compute host using the [input manifest and access instructions](docs/inputs.md). Create the [encoder and decoder environments](docs/experiments.md#environments). Keep assets and run directories outside this checkout.
2. Follow the [complete sequence](followup/README.md#model-replay) for the base run, analytic calibration, disjoint assignments, transfer, placement and matched controls. Inspect the plan with `python3 -B reproduce.py full --plan` and `bash followup/replay_all.sh --plan`. The optional [image–text and example checks](docs/experiments.md#earlier-supplementary-analyses) run separately.
3. Compare regenerated results with the released tables. To compute the headline and Figures 6 and 8 from your own completed workspace, run `python3 -B paper.py --replay "$OUT" --out ../local-report`. Keep each run and its diagnostic reports. Resource measurements, low-precision outputs and statistical estimates have different comparison rules.

## Which version produced a number?

[The paper guide](followup/README.md) maps the current results and supplementary table numbers to files. The [v1.1.0 snapshot](https://github.com/yz1qaq/RWP-MSA/tree/v1.1.0) remains available. `verify.py --tables` and the [base index](docs/results.md) keep the earlier numbering and finite-difference controls. Their video-disjoint gains of 2.80 and 3.29 points use a different text-only score. The `abstract` profile name is also historical. Use `paper.py` for the present headline results.

Raw dataset records, transcripts, media, model weights, fitted patches, per-example outputs and manuscript sources are excluded. All model evaluations run without a language-model API. Original code and instructions are publicly available for inspection. No additional license is granted. Third-party materials retain their own terms.
