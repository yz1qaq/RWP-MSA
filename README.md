# Reversible Weight Programming for Multimodal Sentiment Analysis in Pretrained Language Models

[中文说明](README.zh-CN.md) · [Method](docs/method.md) · [Prompts](docs/prompts.md) · [Inputs](docs/inputs.md) · [Runs](docs/experiments.md) · [Tables and evidence](docs/results.md)

**Can two programs make the same predictions but respond differently when two feed-forward units are restored?** This repository contains the experiments used to test that question. A supervised rule is fitted to frozen representations using forward probes and linear solves. The program writes its contributions into pairs of pretrained feed-forward units. A saved copy of each overwritten row, bias and column makes it possible to restore selected pairs or undo the whole intervention.

The main program needs labels, frozen features and a calibration sample. It uses no backpropagation. The separately named LoRA, fine-tuning and learned fusion controls do use gradients.

## Start without a GPU

A standard Python 3.10 installation is sufficient for these commands. No checkpoints, data, API key or network connection are needed after cloning.

```bash
git clone https://github.com/yz1qaq/RWP-MSA.git
cd RWP-MSA
python3 -B examples/pairs.py
python3 -B verify.py --tables ../rwp-tables
python3 -B -m unittest discover -s tests
```

The small example uses synthetic numbers. The verifier checks the file manifest and recomputes results from **released aggregates**. It reconstructs the numerical rows for main Tables II–XI and selected supplementary Tables S2–S28 in both languages. Another 51 entries refer to the full supplement, with overlap between editions. Individual cases in selected Table S1 stay private. A [separate local command](docs/experiments.md#earlier-supplementary-analyses) repeats their selection on the validation split. The export directory must be new. Run `python3 -B verify.py` without `--tables` for a read-only check.

## Rebuild a model result

Use a Linux compute host. Follow the [input guide](docs/inputs.md) for dataset access and the [environment guide](docs/experiments.md) for pinned dependencies. Keep data, models and generated results outside the checkout.

```bash
python3 -B reproduce.py sims2 --plan
python3 -B inputs.py sims2 --list
python3 -B inputs.py sims2 --assets ../assets --verify
python3 -B reproduce.py sims2 --assets ../assets --work ../rwp-run
python3 -B verify.py --work ../rwp-run --scope sims2
python3 -B inspect_pair.py --work ../rwp-run --dataset sims2 --row 0 --pair VP
```

The last command installs the full program and then restores its visual polarity pair for one local example. It checks both the saved scores and the original parameter digest. It prints no utterance.

To include MELD, CREMA-D and the five video-disjoint CH-SIMS v2 folds, prepare the additional inputs listed by `python3 -B inputs.py abstract --list`. Reuse the same work directory and run the following commands.

```bash
python3 -B reproduce.py abstract --assets ../assets --work ../rwp-run
python3 -B verify.py --work ../rwp-run --scope abstract
```

The [complete command sequence](docs/experiments.md#full-registered-run) includes the trained baselines and decoder rollback. It checks 326 result tables and the fixed fields in 21 additional tables that also contain hardware measurements.

The model pipeline never reads `reference/` to fit a program or choose its parameters. The [run guide](docs/experiments.md) covers the earlier binary and three-class experiments, layout controls, exhaustive interventions, learned baselines, Qwen3-8B and off-task rollback. There is no runtime call to a language-model service.

For the earlier address and cue studies, run `score_support.py` after `disjoint` or `full`. The optional `mvsa` profile adds the MVSA-Multiple text and image control. Its archive is needed only for that profile. The [table index](docs/results.md#selected-supplement) links the local checks to the selected supplement.

Add `--report ../strict.json` to the verification command to record differences by table, row and field. Use the strict result first. The [comparison guide](docs/experiments.md#inspect-differences) explains how to examine floating-point diagnostics separately. Classification counts must match.

## What to look for

| Three-class evaluation | Calibrated text F1 / Acc. | Audio + vision added | Gain in points |
|---|---:|---:|---:|
| CH-SIMS v2, standard | 52.73 / 73.89 | 57.86 / 78.43 | +5.13 / +4.55 |
| CH-SIMS v2, video-disjoint | 54.26 / 75.13 | 57.05 / 78.42 | +2.80 / +3.29 |
| MELD, standard | 64.35 / 68.29 | 65.94 / 69.33 | +1.58 / +1.04 |
| CREMA-D, actor-disjoint proxy | 23.67 / 55.03 | 74.95 / 77.66 | +51.29 / +22.63 |

F1 is macro-F1. Both metrics are percentages. Differences use unrounded scores. The standard CH-SIMS v2 split shares 127 of 142 test videos with training. CREMA-D uses scripted speech and an acted-emotion proxy, so its large gain has a different interpretation.

- **Same initial predictions.** On disjoint videos, restoring two units for visual polarity gives 1.14% joint response error for the dedicated layout. The median over ten mixed layouts is 50.02%. This comparison fixes the whole-unit restoration budget.
- **Decision fidelity.** Across the three standard evaluations, restoration and ideal term subtraction disagree in 67 of 24,380 decisions. Each example contributes four interventions.
- **Direction of the effect.** The visual polarity contribution agrees with the visual rating in 101 of 123 CH-SIMS v2 test clips with opposite text and visual ratings. The measure concerns a score shift, not final sentiment accuracy.

An external additive rule can delete a term exactly and costs less to construct. The experiments study when a localized intervention **inside the network** can approximate that operation. [Definitions, controls and limitations](docs/method.md) explain what is held fixed.

## Contents and terms

- [Experiments](experiments) contain the fitting, installation, intervention and evaluation programs.
- [Protocol](protocol) records input revisions, digests, prompt strings, label words, token IDs and table mappings.
- [Reference](reference) contains aggregate measurements. [Checks](checks) and [tests](tests) verify the release.
- Original data, utterances, audiovisual files, model weights, learned patches, example-level predictions and manuscript files are excluded. The release covers the main numerical evidence and mapped supporting analyses. The [coverage index](docs/results.md) identifies its limits.

The code and reproduction instructions are publicly accessible for inspection. No additional license is granted by this release. Third-party datasets, models and software retain their own terms.
