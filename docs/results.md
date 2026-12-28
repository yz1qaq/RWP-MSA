# Evidence and table index

[Overview](../README.md) · [Method](method.md) · [Runs](experiments.md)

**Base table numbering (v1.1.0).** This exporter preserves the original table set and finite-difference experiment. For the current article, run `python3 -B native/article.py --out ../rwp-article` and use the [current table and figure map](../native/results.md). Its analytic calibration changes one video-fold text prediction.

## Reading the export

```bash
python3 -B verify.py --tables ../rwp-tables
```

The exporter writes `claims.json` and numbered CSV bodies under `en/` and `zh/`. Use `main/` for the article and `selected/` or `full/` for the corresponding supplementary edition. Read the cells in the order shown in the article. The export preserves display rounding, intervals and occasional mathematical markup. Row counts for Table VIII differ because its two panels are stacked in English and joined in Chinese. Use the headered CSVs under [reference](../reference) for unrounded analysis.

The [numbering map](../protocol/table_ids.json) contains 88 entries per language. Ten correspond to numerical main tables. The rest are 27 entries in the selected edition and 51 in the full edition. Some present the same evidence under different numbers. Table I is conceptual. Unmapped historical tables, hand-authored figures, manuscript sources, review notes and individual case records are outside the exporter. There is no claim that all 167 tables in the long working supplement have public reconstruction scripts.

## Article tables

| Number | Cells in reading order | Rebuild profile and aggregate sources |
|---|---|---|
| II | Corpus, training and development sizes, binary and three-class test sizes, neutral count | `compact`. [Split sizes](../reference/text/splits.json), [class counts](../reference/text/class_counts.csv) |
| III | Task, calibrated readout, external rule, internal compact program, label agreement, LoRA, full fine-tuning | `text` plus `text-tuned`. [Scores](../reference/text/main.csv), [agreement](../reference/text/teacher_agreement.csv) |
| IV | Task, test count, before/after F1, gain and interval, corresponding accuracy fields, corrected/new errors, adjusted joint probability | `compact`. [Original four contrasts](../reference/text/primary.csv), [MOSEI replication](../reference/text/extension_pairs.csv) |
| V | Corpus, predicted/measured visual-polarity error before and after calibration, compact and mixed four-unit limits, dedicated one- and four-unit limits | `budgets`. [Mechanism](../reference/matched/sims2/mechanism_prediction.csv), [candidate budgets](../reference/withdrawal/sims2/budget.csv) |
| VI | Corpus, encoder, classified and response-eligible counts, text and full scores, joint error, pre-existing, resolved and new disagreements, post-restoration and ideal gaps | `abstract`. [Classification](../reference/matched/sims2/classification.csv), [responses](../reference/matched/sims2/responses.csv), [decisions](../reference/withdrawal/sims2/decisions.csv) |
| VII | Corpus, removed term, response error, disagreement count and rate, wins across resampled source groups | `budgets`. [Protected terms](../reference/withdrawal/sims2/protected.csv), [gate comparisons](../reference/withdrawal/sims2/gate.csv) |
| VIII | Disjoint groups, pooled scores and decision gaps, then dedicated and median mixed errors and paired differences | `disjoint`. [Video folds](../reference/withdrawal/sims2_group5), [screened subset](../reference/withdrawal/sims2_new5), [episode folds](../reference/withdrawal/meld_group5), [matched scores](../reference/controls/matched) |
| IX | Split, target, sign agreements, rate, permutation mean and probability | `disjoint`. [Standard](../reference/matched/sims2/permutation.csv), [held-out groups](../reference/withdrawal/sims2_group5/cv_cues.csv) |
| X | Method, then F1/accuracy, worst response error and construction time in seconds for each of v2, MOSEI and MELD | `trained`. [CH-SIMS v2](../reference/controls/sims2), [MOSEI](../reference/controls/mosei), [MELD](../reference/controls/meld) |
| XI | Task, FP32-last F1/accuracy and 12-unit error, BF16 F1/accuracy and 12- and 14-unit errors | `qwen`. [Centering](../reference/controls/centering), [native replay](../reference/controls/centering_native.csv) |

Paths for the three standard matched evaluations use `sims2`, `meld` and `crema` under [matched](../reference/matched) and [withdrawal](../reference/withdrawal). In the historical **text** tables only, `sims2` is the binary task on **v1** with the multimodal target, while `simt2` uses the v1 text-specific target. In the later matched, withdrawal and control directories, `sims2` denotes the **v2 corpus**. The table exporter labels the early tasks SIMS-M and SIMS-T to avoid ambiguity.

## Selected supplement

The [table map](../protocol/table_ids.json) connects each published number to a stable key. The offline export starts at S2. A [separate opt-in procedure](experiments.md#earlier-supplementary-analyses) selects the two validation cases for S1 on the compute host. The [early comparison exports](../checks/support.py) use the following evidence.

| Selected tables | What can be checked |
|---|---|
| S1 | The `illustrations` profile and [local selector](../score_support.py) check 647 validation clips, 37 corrected errors, 15 introduced errors and 7 switches between two incorrect classes. The two examples stay local. |
| S2 | Test counts for each class. The three matched datasets use row sums of the released confusion matrices. The MVSA-M counts come from the [historical labels summary](../reference/support/mvsa_counts.csv). |
| S3–S4 | Agreement between the external and programmed classifiers, and the difference between their fusion gains. [Local scoring](../score_compact.py) resamples each source once for all methods in a draw. The two treatment contrasts share the same 10,000 draws. Table IV uses a separate procedure. |
| S5–S7 | [Historical addresses](../reference/support/addresses.csv) are zero-based in the CSV and one-based in S5. S6 reports a four-component response matrix. S7 checks ten mixed partitions with the same pre-restoration decisions. |
| S8–S13 | Six- and 66-pair searches, intervention budgets, residual errors, decision margins and class breakdowns. Use the `budgets` profile. |
| S14–S17 | Comparisons on held-out sources and learned baselines. See [profiles](experiments.md) for `disjoint`, `trained` and `qwen`. |
| S18–S22 | Earlier cue analysis, sign agreement, the five actor-level contrasts and repair policies. The earlier v2 subset and the later matched interventions use different readouts. |
| S23–S28 | Control comparisons, resource usage, decoder readouts, native model checks and rollback. S27 sums the 21 conditions per checkpoint. Its last column is the largest absolute logit difference in units of one millionth. |

Use [score_support.py](../score_support.py) to rebuild the earlier addresses, response matrices, partition checks and human-cue comparisons from model outputs. The `disjoint` profile supplies the CH-SIMS v2 and MELD results. The separate `mvsa` profile supplies the MVSA-Multiple counts, addresses and cue comparisons. The scorer checks the aggregate rows against the [archived summaries](../reference/support). The earlier cue analysis uses 2,000 group bootstrap draws for intervals and 499 reassignments for the null mean. This protocol differs from the later matched evaluations.

S3 and S4 can also be regenerated from locally produced model outputs with `python -B score_compact.py --work ../rwp-run --mosei`. Use `--trained` only after running the gradient comparisons.

## Trace a number

1. In [classification.csv](../reference/matched/sims2/classification.csv), select `state=dedicated_ridge`. The nine `cmij` fields count examples with true class `i` and prediction `j`. The `text_cmij` fields use the calibrated text state. The [headline checker](../checks/claims.py) derives both metrics, their differences and the net change in correct decisions.
2. In [cv_summary.csv](../reference/withdrawal/sims2_group5/cv_summary.csv), select `dedicated`, then take the median of `VP_E` across `mix0` through `mix9`. Check that the class predictions match before intervention in [score_agreement.csv](../reference/controls/matched/score_agreement.csv). The pooled five-fold estimate uses 4,403 clips from 145 videos. Of those clips, 4,402 enter the response analysis.
3. Sum `ideal_errors` and `n` over AP, AN, VP and VN for `dedicated_ridge` in the three `decisions.csv` files. The standard evaluations contribute 9/4,136, 20/10,432 and 38/9,812 disagreements. Individual targets use smaller denominators.
4. In [human.csv](../reference/matched/sims2/human.csv), filter `cue=V`, `scope=opposite_text` and `effect=direct_ridge`. These fields identify the 101/123 directional agreements. The [permutations](../reference/matched/sims2/permutation.csv) quantify the constrained null comparison.
5. For a decoder example, the [task audit](../reference/decoder/task.csv) checks restored logits. [Background text](../reference/decoder/background.csv) and [ablation results](../reference/decoder/controls.csv) instead measure active edits on unrelated text. These checks answer different questions.

## Statistical conventions

- The early fusion comparisons use 10,000 cluster bootstrap draws and 19,999 paired exchanges. Two-sided tests exchange whole source groups. Holm adjustment is applied separately to the four original comparisons and the two MOSEI replications. [Implementation](../checks/paired.py)
- Later analyses generally resample source groups 5,000 times. Clip counts, response-eligible clips and source counts are distinct. The [CREMA-D primary analysis](../experiments/matched/primary3.py) also reports 99% intervals over actors.
- The standard CH-SIMS v2 comparison shares source videos. The five-fold comparison holds out whole videos. The smaller v2 subset screens out matches with v1 by identifier, source or normalized text. It is a subset of the same corpus.
- For MELD, the dialogue constrains reassignments and the episode defines the held-out source. The four unavailable or unusable media instances are excluded from the 13,704 aligned examples. On CREMA-D all twelve scripts recur across the two actor partitions.
- Timing, extraction throughput and memory use depend on hardware and load. Do not treat a runtime difference as a change in accuracy. Differences between gradient baselines should be checked at the seed level.

## Validation boundaries

`verify.py` reads the public aggregates. It checks digests, recomputes selected metrics and builds the mapped table rows. `verify.py --work RUN` also compares released columns of local evaluation tables, including counts and restoration checks. The default absolute tolerance for floating-point values is $10^{-7}$. Counts are expected to agree. Do not increase the tolerance to conceal a difference in decisions.

`score_compact.py` starts from locally generated prediction arrays, rebuilds early counts, external and internal readouts, paired statistics and differences between fusion gains and compares the requested fields. All numerical fields use the $10^{-7}$ bound by default. S3 also requires identical three-decimal display values for the mean absolute error (MAE) of the FP32 label scores. If this comparison fails, check whether the compact axes were computed on the CPU. The optional `--fp32-diagnostics` flag reports MAE differences up to $10^{-6}$ separately if the displayed values agree. This flag does not change the requirements for any decision or class count. The [profile list](experiments.md) describes which components require separately obtained inputs. The offline aggregate check does not execute models or repeat timing measurements.

The `full` and `measurements` checks together cover all 347 CSVs in the matched, withdrawal, control and decoder folders. The other 19 CSVs are early text and supporting records. `score_compact.py` checks the fields required for the numbered comparisons, including the two MOSEI fusion contrasts. `score_support.py` handles the eight address, partition, count and cue tables. Some early files contain additional exploratory rows for other prompts, heads and layer experiments. Those rows are archived for inspection and fall outside the model checks.
