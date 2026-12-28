# Where the reported measurements come from

These identifiers refer to the revised article and its two-column companion. An earlier [table map](../followup/README.md) and the `figure6.csv` and `figure8.tsv` exports use the v1.2.0 numbering. The larger experiment archive has its own numbering.

Run `python3 -B native/article.py --out ../rwp-article` from the project root. This writes twelve CSV files for eleven tables, with separate panels for II. It reconstructs I, III, IV, VI and VIII from per-layout, per-axis and native-model records. For II, V, X and XI it extracts the previously checked cells in `followup/tables/IX.csv` through `XII.csv`. The three whole-modality entries for pooled MAG are inapplicable to selective restoration. They are shown as dashes in X. Tables VII and IX use the [same row generator](../sharing/tables.py) as the bilingual LaTeX exports. The earlier measurements remain in the source files. Percentages keep the precision used in the article. Group intervals are read from saved results.

Run `python3 -B native/figure_data.py --out ../rwp-plots` for Figure 5 and companion Figure S1 (full Figure S9). Figure 4 uses [48 path rows](../sharing/data/paths.csv) and [the plot generator](../sharing/figure.py). Add `--native-run "$VL_RUN"` to use a complete private replay. `NativeEdit.csv` gives the fit and larger restoration error for each reference, prompt and 64-column assignment. `PhotoOrder.csv` gives the response and restoration errors in percent (panel B) and paired differences in agreement in percentage points (panel C). The panels use different comparisons. Figure 6 uses `figures/figure8.tsv` from the directory written by `paper.py --out`.

The v1.4.0 identifiers I–VI are unchanged. Its VII, VIII and IX now appear as VIII, X and XI, respectively. The four-row Table IX excludes the reference-only rows and all label counts from S32. The full companion records are preserved.

The following paths start at the repository root. `A/` below stands for [followup/addon/reference/](../followup/addon/reference). `N` and `C` designate top-level keys in [native.json](reference/native.json) and [controlled.json](reference/controlled.json). Wildcards stand for a dataset, layout, prompt or reference. To recreate the data for a figure, use its named records and the corresponding workflow. Human-facing diagrams and the underlying human media are outside this release.

| Article | Source |
|---|---|
| Fig. 1, visual intervention | `C → illustration.direct` for counts and `illustration.checks` for numerical replay. [The validation script](code/illustration.py) reconstructs the two median examples on the compute host. |
| Fig. 2, controlled write | [Implementation and calibration](../followup/addon/code/bank8.py), [analytic directions](../followup/addon/code/calibration8.py) |
| Fig. 3, existing VL columns | [Paired inputs](code/native.py), [selection and fit](code/fit.py), [write map](code/mathops.py), [full-model intervention](code/forward.py) |
| Tables I–II, classification and disjoint folds | `A/matrix_summary_*.csv`, `A/matrix_intervals_*.csv`, `C → fold_bridge` |
| Table III, response errors | `A/matrix_axes_*.csv`, `A/matrix_summary_*.csv` |
| Table IV, calibrated directions | `C → span`, `C → span_test_*`, `A/calibration_*.csv` |
| Table V, polarity agreement | `A/cross_sign.csv` |
| Fig. 4, column sharing | [Four response paths](../sharing/README.md). Keep Q1, both references, both selection rules and all 12 points in penalty order. |
| Fig. S1, original comparisons | `N → effect_direct_* → intervals`. Inspect `distinct64` and `joint64` in the exported `native.csv`. [Reconstruct the intervals](README.md#independent-check-of-the-two-response-errors) from saved class logits on the compute host. |
| Fig. 5, matched image exchange | `N → exchange → rows` and `N → image_order → {polarity, neutrality} → restored_minus_original`. Rates pool both texts. Each interval uses 5,000 draws of photo pairs. See the [independent voting check](photo_check.py). |
| Table VI, column counts | `N → effect_direct_joint_*` and `N → rollback_joint_*` for Q1. `random` uses one balanced permutation per reference and budget. |
| Table VII, grouped refits (S46, full S204) | [pooled.csv](../sharing/data/pooled.csv), [policies.csv](../sharing/data/policies.csv) and [folds.csv](../sharing/data/folds.csv). Read fit and worst restoration in the order separate, 5%, 10%, joint. Each of 19,596 posts in 17,807 groups is held out once. Training sets overlap. The 40 validation choices cover five folds, two references, two selection methods and two limits. Pool the predictions before recomputing errors. |
| Table VIII, restoration lower bounds | `N → bound_joint_* → program → real`. Multiply by 100. Round lower bounds down and selected errors to nearest. The same bound holds if any single fraction of each update is retained across all posts. See the [small grid check](interpolation.py). The two `fixed_divisor_term` columns in `native.csv` omit the scale correction. They are diagnostics, not bounds on the normalized computation. |
| Table IX, common targets (S32, full S196) | [paths.csv](../sharing/data/paths.csv) fields `hybridP` and `hybridN`, cross-checked against `N → effect_direct_joint_* → rows → distinct64 or joint64 → hybrid_0 and hybrid_1`. Use Q1, alternating OMP and 4,088 original test posts. These are the last two columns for the two fitted programs under each reference. |
| Table X, alternative operations | `followup/transfer/six/`, `followup/transfer/extra0/six_summary.csv`, `A/timing_*.csv` |
| Table XI and Fig. 6, text decoder | `A/qtask_*.csv`, `A/qax_*.csv`, `A/qoff_*.csv`. The cached prompt scores and the direct transfer scores use different batch shapes. |

| Companion tables | Source |
|---|---|
| S1–S4 | `C → illustration`, [base data audits](../reference), `C → span`, `C → span_test_*` |
| S5–S6, S8 | `A/matrix_*.csv`, `A/timing_*.csv`, [base comparisons](../reference/withdrawal), `C → fold_bridge` |
| S7 | `reference/withdrawal/<model>/margins.csv`, state `dedicated_ridge`, stratum `all`, one row per axis. Use the same eight model directories as S44. |
| S9–S12 | `A/search_*.csv`, `A/attribution_*.csv`, `A/vocab_*.csv` |
| S13–S18 | [Disjoint assignments](../followup/pairs/reference), [transfers and location](../followup/transfer/first), [fold and text checks](../followup/transfer/extra0) |
| S19 | [Human votes](../reference/support/human.csv) and [randomization](../reference/support/cue_randomization.csv) |
| S20 | `A/cross_sign.csv` and `A/anchor_*.csv` |
| S21 | `reference/withdrawal/{sims2_group5,sims2_new5}/cv_cues.csv`, pooled rows with the opposite text sign. |
| S22 | [CREMA-D held-out interventions](../reference/matched/crema/primary.csv) |
| S23 | `reference/matched/{sims2,meld,crema}/repair_pairs.csv`, sd4 and swap comparisons of VP with removeV. |
| S24–S26 | `A/nominal_*.csv`, `A/interaction_*.csv` |
| S27 | `C → sequence-sims2`, `C → sequence-sims2_group5` and `C → temporal`. Fold confusion matrices are pooled within seed before scores are averaged over seeds. LoRA uses [standard-split scores](../reference/controls/sims2/neural_seeds.csv), [disjoint scores](../reference/controls/sims2/fold_seeds.csv) and `lora_folds` in [replication.json](reference/replication.json). The repeated sequence fit uses `sequence_repeat` and `prediction_comparison` in [replication.json](reference/replication.json). |
| S28–S31 | `N → fit_*`, `bound_*`, `effect_direct_*`, `rollback_*` |
| S32–S36 | `N → effect_direct_joint_*`, `direction`, `vote_intervals`, `exchange`, `image_order`, `permissions_*`, `projection`, `captions`, `suffix_*`. Direct differences between layouts are in `layout_pairs → order` in [replication.json](reference/replication.json). |
| S37–S41 | `A/prompt_*.csv`, [encoder controls](../reference/controls), `A/qtask_*.csv`, `A/qax_*.csv`, `A/qoff_*.csv`, `A/qfull.csv` |
| S42–S43 | `C → qprompts`, `C → qplain`, `C → qgeneration` |
| S44 | `reference/matched/<model>/native_test.csv` for `sims2`, `meld`, `meld_distil`, `meld_electra`, `crema`, `crema_distil`, `crema_electra` and `crema_transfer`. |
| S45–S48 (full S203–S206) | [Selection, refits, penultimate-layer edits and precision](../sharing/README.md). Run `python3 -B sharing/tables.py --out ../rwp-rows` for the printed values. |

Run `python3 -B sharing/audit.py` for the extension. The base checks are `python3 -B paper.py` and `python3 -B native/audit.py`. The [run guide](README.md) covers private model replay and discrepancy reports. In the aggregate records, a bound is stored as a fraction, whereas the main end-to-end errors and the entries exported by `native/audit.py` are percentages.

## Five-fold LoRA

The [LoRA checks](fold_check.py) use the five folds of 4,403 v2 clips from 145 videos. Each training complement determines the auxiliary means and scales. The epoch is fixed at five across the disjoint folds. We pooled held-out predictions within each seed and then averaged the three resulting scores. The disjoint classifier has macro-F1 / accuracy of 58.61 / 77.74 for seed 17, 60.45 / 77.36 for 31 and 61.53 / 78.33 for 47. The means from unrounded scores are 60.20 / 77.81. The analytic program gives 57.05 / 78.42. The offline audit checks the corresponding full, disabled and independently trained text conditions on both v2 and MELD. It cannot check the provenance of the folds without the private run.

## Repeatability

The released controlled aggregate contains the initial sequence estimates. The [second fit](reference/replication.json) contains new multimodal summaries, a comparison of the two prediction archives and a separate paired image check. `native/audit.py` verifies both sets of counts, recomputes scores from the saved confusion matrices and checks the layout differences against the image-order records. It cannot reconstruct the number of changed decisions from marginal confusion matrices. Use [sequence_repeat.py](sequence_repeat.py) on the private outputs for that comparison.

| CH-SIMS v2 sequence baseline | Run | Macro-F1 (%) | Accuracy (%) | 95% interval for macro-F1 minus program (points) |
|---|---|---:|---:|---|
| Standard | First | 61.45 | 73.40 | [−0.31, 7.74] |
| Standard | Repeat | 61.66 | 74.24 | [0.12, 7.65] |
| Video-disjoint | First | 62.60 | 75.98 | [3.61, 7.41] |
| Video-disjoint | Repeat | 62.74 | 76.04 | [3.78, 7.52] |

A draw resamples videos and holds the fitted models fixed. The intervals do not account for retraining. On disjoint videos the sequence model retains the higher macro-F1 and the program the higher accuracy. On the standard split, an inference based on whether the interval includes zero is sensitive to retraining.

### Two fits with deterministic algorithms

This check measures reproducibility of the trained classifier. Its scores are separate from Table S27. For each video-disjoint seed the scores pool the five held-out folds, then the three seed scores are averaged. Columns A and B give macro-F1 / accuracy in percent. Changed predictions count individual seed–clip pairs.

| Split | Inputs | Identical logit arrays | Changed predictions | Fit A | Fit B |
|---|---|---:|---:|---:|---:|
| Standard | Text | 3/3 | 0/3,102 | 56.45 / 70.05 | 56.45 / 70.05 |
| Standard | Text, audio, vision | 3/3 | 0/3,102 | 61.22 / 73.95 | 61.22 / 73.95 |
| Video-disjoint | Text | 15/15 | 0/13,209 | 56.43 / 71.96 | 56.43 / 71.96 |
| Video-disjoint | Text, audio, vision | 15/15 | 0/13,209 | 62.73 / 75.98 | 62.73 / 75.98 |

[Repeat the check](README.md#checking-the-training-protocol) with the same saved inputs. The two fits match on 5,868/5,868 stored checkpoint tensors and 36/36 recorded histories. Each history contains validation records for the standard split or epoch losses for one held-out fold. [fit_check.py](fit_check.py) checks all 72 confusion matrices from logits on the compute host. The offline audit recomputes per-fit scores, pooled scores and averages from the aggregates. It does not load private outputs. The smaller seed-17 probe on a single device records 8/881 changed predictions under default settings and 0/881 using deterministic algorithms.

## Paired image comparison

Independent scoring from the source votes is available through [photo_check.py](photo_check.py). In `layout_pairs → order → polarity → separate_minus_joint`, 800 photo pairs supply 1,600 contexts. The separate and joint restorations agree with the human ordering in 1,063 and 1,058 contexts for gray replacement. The difference is 0.3125 points, with a paired 95% interval of [−0.8125, 1.50]. Omission gives 1,059 and 1,045 matches, a difference of 0.875 points [0.0625, 1.75]. These exploratory intervals use 5,000 draws of pairs without a multiplicity correction. They have a different target from the errors of restoring the programmed scores.
