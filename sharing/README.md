# How much does sharing a column cost?

[中文](README.zh-CN.md) · [Manuscript index](../native/results.md) · [Base inference](../native/README.md)

This directory accompanies Figure 4, article Tables VII and IX, and companion Tables S45–S48. It uses the original Qwen3-VL-8B-Instruct scores for MVSA-Multiple. All fits here use Q1. The changes are exploratory analyses of a corpus examined earlier. Human sentiment votes play no part in fitting or selecting a program.

## Check a release without model files

Run from the repository root with Python 3.10 or newer. Use a fresh directory for each table export.

~~~bash
python3 -B sharing/audit.py
python3 -B sharing/tables.py --lang en --out ../rows-en
python3 -B sharing/tables.py --lang zh --out ../rows-zh
python3 -B sharing/replay.py --plan
~~~

The auditor checks 2,560 aggregate rows, including keys, denominators, endpoint differences, validation choices, group totals and agreement with the original 64-column results. It also checks the numerical lower bound for the specified edit. A separate run with private inputs is required to reproduce the predictions or recompute the intervals. None of the public tables contains a post identifier, text, picture, per-example score or model weight.

| Figure or table | Input in this directory | What it measures |
|---|---|---|
| Fig. 4 | [paths.csv](data/paths.csv) | Four paths of 12 measured programs on the original 4,088 test posts. Horizontal axis is the larger restoration error, vertical axis is fit error. |
| S45 · full S203 | [pairs.csv](data/pairs.csv) | Joint minus separate on the same columns within each procedure. Differences of unrounded estimates in percentage points. |
| VII · S46 · full S204 | [pooled.csv](data/pooled.csv) | Each post held out once. Aggregate errors are ratios computed after pooling. |
| IX · S32 · full S196 | [paths.csv](data/paths.csv) | Q1, 64 columns, alternating OMP on 4,088 original test posts. Use both endpoints and both references. |
| S47 · full S205 | [early.csv](data/early.csv) | Eight penultimate-layer edits, original split, Q1. |
| S48 · full S206 | [precision.csv](data/precision.csv) | Alternating OMP. Precision varies for the same stored edits and masks. The paper prints four of the six settings. |
| Selection and checks | [candidates](data/candidates.csv), [policies](data/policies.csv), [folds](data/folds.csv), [validation](data/validation.csv) | 240 refits, 40 validation choices, 20 fold-level joint-minus-separate comparisons and 2,160 checks of the replay arithmetic. |

The five row files per language include `refit-rows.tex` and `hybrid-rows.tex`. For Table VII, fit and the larger of the two restoration errors are recomputed on pooled held-out predictions. Within each fold, the 5% and 10% limits govern selection on validation groups. Training sets overlap. For Table IX, Hybrid P retains original polarity and requires measured reference neutrality. Hybrid N reverses their roles. Each axis uses the RMS change from the actual image intervention. The target and scale differ from the edit-relative errors in Table VI.

The original 64-column Q1/Q2 plot is now Fig. S1 (full Fig. S9). Its interval data still come from [native/figure_data.py](../native/figure_data.py).

## Reading the numbers

A column written along one dual direction has zero effect on the other contrast if the normalization divisor is fixed and arithmetic is exact. The empirical comparison tests the cost of that restriction in fitting an image intervention and its sensitivity to the actual arithmetic. The results describe the edits we constructed. They cannot locate a unique visual mechanism in the unedited model.

* In the gray-image comparison with alternating selection, the relative fit errors are 53.215825% and 52.554063%. Their difference rounds to 0.66 points. Subtracting the two printed values would give 0.67. The larger restoration error changes from 2.489331% to 19.183873%. With simultaneous selection the fit gap is 3.67 points. The two procedures can change both the support and its initial assignment.
* The 15.61% lower bound comes from the first real-valued axis of the original joint edit in [native.json](../native/reference/native.json), under `bound_joint_gray → joint64 → real[0] → bound`. The FP64 numerical estimate is multiplied by 100 and truncated downward at two decimals. A single interpolation fraction per column applies to all posts. New directions, per-input fractions and earlier edits are outside that bound.
* `fitP` and `fitN` are Euclidean errors relative to the two original input changes, expressed as percentages. The joint fit metric is their root mean square. `undoP` and `undoN` measure restoration of one contrast and retention of the other, scaled by the actual full edit on each axis. `worst` is the maximum. The denominator changes with the edit. `sameP/N` keep the target of restoration but use the input changes for scale. `rawP/N` give unscaled RMS errors across both axes. The hybrid scores also substitute the true input effect for the effect to retain. `energyP/N` are percentages based on a ratio of norms.
* `alt` alternates individual axes. `somp` maximizes the squared length of each normalized column's correlations with both residuals. An initial ridge fit on standardized training columns and targets assigns 32 columns per axis by the difference of squared coefficients. Each separate fit fixes the off-axis coefficient at zero. Ten intermediate fits penalize it. The joint fit permits both coefficients in each column. The shared penalty does not change the number of stored columns. The path order is for plotting. The four trajectories include all intermediate points even when markers overlap.
* The prompt field for intermediate rows is derived from the Q1 inference inputs. The original path summary only marked the endpoints. No new prompts, posts or predictions were generated to populate this field. `valid` is the validation error for the linear fit before storage. `valid_stored` uses the coefficients projected from the stored columns. `share` is twice the standardized coefficient energy on the weaker axis of each column, summed over columns and divided by total energy, in percent. `p_restore` counts columns restored for polarity.
* The original train, validation and test sets have 13,642, 1,866 and 4,088 posts. Identical images or normalized texts connect posts into groups. The original test intervals resample 3,497 groups in 5,000 paired draws (seed 20261224). The separate refit analysis permutes 17,807 groups (seed 132607), splits them into ten bins and holds out two successive bins for testing and the next one for validation. Training folds overlap. Limits of 5% and 10% apply to validation restoration error. The lowest validation fit error wins subject to the limit, breaking ties by restoration error. When no candidate qualifies, restoration takes priority. Pooled intervals resample within held-out folds (seed 132608). The 54,720 checked row evaluations reuse posts across states.
* `bf16`, `head32`, `norm32`, `down32` progressively widen the label readout, final RMS normalization, and final FFN projection and residual addition. The two cast controls vary centering. Each arithmetic mode has its own baseline and normalization. A change in the unedited predictions is recorded in `base_flips`.

## Rebuild the chart

The plotting script reads only the 48 rows. Install Matplotlib, NumPy and fontTools separately. The manuscript was rendered with Matplotlib 3.10.9 and NumPy 2.4.4. Times New Roman is required for the published axes. No font is redistributed. A preview can use an explicitly named installed family. Arial and Comic Sans MS are used for direct labels and headings when available. For Chinese on non-macOS systems supply a local font with the required glyphs.

~~~bash
python3 sharing/figure.py --lang en --output ../rwp-chart
python3 sharing/figure.py --lang zh --output ../rwp-chart --cjk "$CJK_FONT"
~~~

The script emits PDF, SVG and PNG files under the language directory. It will overwrite files of the same name in that directory. Use the PDF for vector typesetting.

## Replay from private data

1. Complete [the native run](../native/README.md) through the grid step. Keep the original absolute values of `ASSETS`, `VL_MODEL`, `VL_PYTHON`, `VL_RUN` and the same dependency versions. Keep the inputs, run and checkout separate. Retain all cached states. The second stage uses the same GPU environment and a new output directory with an existing parent.
2. In the same shell, run the commands below. The driver checks the native receipt, source digests and model and data manifests. It uses local files in offline mode. The model and cached states can require substantial GPU and host memory. Output includes private per-post arrays. Keep it outside this repository.

~~~bash
export SHARE_RUN="$P/rwp-sharing-01"
python3 -B sharing/replay.py --native-run "$VL_RUN" --out "$SHARE_RUN"
python3 -B sharing/audit.py --run "$SHARE_RUN"
~~~

3. `--through heldout` stops after the 48 programs. Use `--resume` with the same paths and unchanged inputs to continue. A completed run automatically calls the comparison. If a stage fails, inspect its log and preserve the first run. The strict check uses the archived choices, keys and absolute numerical tolerance of 1e-8 for floating-point fields. Different kernels or batch shapes can change BF16 scores. Report the difference rather than replacing the reference.
4. [Fit and encode](code/programs.py) uses training features, a validation-selected ridge coefficient from five values and fixed masks for the separate fit. [Replay](code/grid.py) checks the original alternating endpoints against 12 full-inference arrays. [Paired inference](code/contrasts.py) forms intervals using the same bootstrap draws. [Precision](code/precision_vl.py) reuses the installed weights. [Capture](code/capture.py) and [earlier](code/earlier.py) use the complete last block and compare direct inference on batches 1, 128 and 256. [Refitting](code/oof_fit.py) records the validation choices and digests before [held-out scoring](code/oof_test.py). These analyses do not fine-tune the backbone.

For this release the aggregate comparison was checked against the original run directories. The stored edit bytes were reconstructed from the saved coefficients for 48 final and eight preceding-layer edits. The held-out aggregation was rerun from cached scores. No new end-to-end GPU replication is implied by those checks.
