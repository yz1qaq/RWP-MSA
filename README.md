# Reversible Weight Programming for Multimodal Sentiment Analysis in Pretrained Language Models

[中文说明](README.zh-CN.md) · [Native edits](native/README.md) · [Control experiments](followup/README.md) · [Paper index](native/results.md) · [Input files](docs/inputs.md) · [Environments](docs/experiments.md) · [Prompts](docs/prompts.md) · [Method](docs/method.md)

**When can one change to a sentiment score be undone without losing another?** The controlled experiment writes a fixed sentiment rule into existing feed-forward units of pretrained encoders. The native experiment changes selected columns in Qwen3-VL to approximate the effects of replacing or omitting an image. Both keep the pretrained model outside backpropagation.

**v1.5.0** exports all eleven article tables. [Tables VII and IX](native/results.md) report five grouped refits and errors against common input targets. These tables reuse the [v1.4.0](https://github.com/yz1qaq/RWP-MSA/releases/tag/v1.4.0) measurements. All six article figures and previous table values are retained.

**v1.4.0** adds [column sharing and replay](sharing/README.md). The 48 measured programs cover two selection procedures, two image references and ten intermediate penalties per path. Additional controls vary the test groups, edit location and arithmetic. The [v1.3.0 release](https://github.com/yz1qaq/RWP-MSA/releases/tag/v1.3.0) remains available.

The base workflow includes [native column edits](native/code/fit.py), a [bound over all subsets](native/code/bound.py), [full BF16 inference](native/code/forward.py), [paired image exchanges](native/code/exchange.py), [text decoder generation](native/code/qprobe.py) and [temporal comparisons](native/code/temporal.py). It keeps the [earlier calibration, layout and transfer controls](followup/README.md). The controlled classifier uses supervised fits and additional speech and vision projections. Separately trained comparisons use gradients.

The [repeated-fit comparison](native/results.md#repeatability) records variation in the trained sequence control. A strict model replay reports those differences even when the aggregate-only checks pass.

## Check the main claims on a CPU

Use standard Python 3.10+ without `-O`. After cloning, the following checks work offline with no dataset, model, API account or extra Python package. The output directory must be new. Omit `--out` for a read-only check.

```bash
git clone --branch v1.5.0 https://github.com/yz1qaq/RWP-MSA.git
cd RWP-MSA
python3 -B paper.py --out ../rwp-report
python3 -B native/article.py --out ../rwp-article
python3 -B native/figure_data.py --out ../rwp-plots
python3 -B native/audit.py --out ../rwp-native-report
python3 -B sharing/audit.py
python3 -B sharing/tables.py --out ../rwp-rows
python3 -B -m unittest discover -s tests
```

[Export the article tables](native/article.py) to compare the rounded values. Twelve CSV files cover eleven tables, with one file per panel of Table II. [The map](native/results.md) identifies which rows are recomputed and which reuse archived measurements.

[Plot data](native/figure_data.py) gives all 32 point estimates and paired intervals in Figure 5 and companion Figure S1. [Figure 4](sharing/data/paths.csv) uses 48 measured settings and a [standalone plotting script](sharing/figure.py). Figure 6 reuses `rwp-report/figures/figure8.tsv`, which keeps its original filename.

The [controlled audit](paper.py) reconstructs the encoder comparisons. The [native audit](native/audit.py) checks the new results and exports `native.csv`, including model conditions, restoration errors, intervals and lower bounds. The [small example](examples/pairs.py) uses synthetic inputs.

### What the measurements mean

| 4,088 Qwen3-VL posts, Q1, alternating OMP | Fit error | Worst restoration by copying | Worst restoration by coefficient rewrite |
|---|---:|---:|---:|
| Gray, separate | 53.22% | 2.49% | — |
| Gray, joint | 52.55% | 19.18% | 2.45% |
| No image, separate | 71.93% | 3.21% | — |
| No image, joint | 70.93% | 20.24% | 3.20% |

Writing one contrast per column permits exact restoration with a fixed normalization divisor and exact arithmetic. The measured question is how this constraint affects fit to an image intervention. For gray replacement, the fit gap is 0.66 points with alternating selection and 3.67 points with simultaneous selection and its assignment rule. Differences use unrounded scores. Low restoration error alone cannot establish fidelity to an image change or locate a visual mechanism in the unedited model.

Within each reference the two programs modify the same 64 columns. Fit error is relative to the input intervention. Restoration error is relative to the change actually written. The last column uses both coefficients to rebuild new weights. A dash means the control was run only for the joint fit.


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
3. For Qwen3-VL, complete the [independent VL workflow](native/README.md#native-model-run). After the earlier controlled run, the [additional checks](native/README.md#additional-controlled-checks) reuse its states. Keep each run in its own directory. Compare results with `native/audit.py` using the corresponding `--native-run` or `--controlled-run` option.

## Which version produced a number?

Use the [current index](native/results.md) for figures and tables. The [v1.2.0 workflow](followup/README.md) retains its old numbering, including `figure6.csv` and `figure8.tsv`. In [v1.1.0](https://github.com/yz1qaq/RWP-MSA/tree/v1.1.0) the video-disjoint gains of 2.80 and 3.29 points use a finite-difference text score. One near-tied text prediction changes with analytic calibration. The `abstract` profile name also refers to an earlier experiment.

Raw dataset records, transcripts, media, model weights, fitted patches, per-example outputs and manuscript sources are excluded. All model evaluations run without a language-model API. Original code and instructions are publicly available for inspection. No additional license is granted. Third-party materials retain their own terms.
