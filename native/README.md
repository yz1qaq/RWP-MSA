# Editing existing columns and testing selective restoration

[中文复现说明](README.zh-CN.md) · [Project](../README.md) · [Controlled encoder workflow](../followup/README.md)

Two experiments ask what an operator can undo by restoring complete units or columns. The controlled classifier uses extra input projections for speech and vision. The Qwen3-VL program edits only the final feed-forward output matrix. Its targets come from the model's responses to paired inputs. No human sentiment vote enters this column search or fit. The model retains its usual input interface and next-token prediction.

The [literal prompt record](protocol/prompts.json) and [input assembly notes](../docs/prompts.md) cover both native questions, photo descriptions and the Chinese decoder variants. The prompt test checks the released strings against the inference code without loading a model.

For Figure 4, Tables VII and IX and the last four companion tables, see [column sharing](../sharing/README.md). Run `python3 -B sharing/audit.py` for the aggregate check. For model replay, complete the native workflow below and keep the caches for the second stage.

## Offline checks

Run commands from the repository root with Python 3.10 or later and assertions enabled.

```bash
python3 -B paper.py
python3 -B native/audit.py --out ../native-check
python3 -B native/replay.py native --plan
python3 -B native/replay.py controlled --plan
```

The first command checks the base and calibration releases. The second reads the [native](reference/native.json), [controlled](reference/controlled.json) and [follow-up comparisons](reference/replication.json). It recomputes confusion-matrix scores, fold and seed comparisons, checks numerical identities and exports `native.csv` with 22 rows. Eight compare the two 64-column programs across both references and prompts. The rest cover budgets and shuffled assignments. Omit `--out` for a read-only check. The last two commands display run plans. All four use only the standard library. Aggregate checks cannot independently regenerate predictions or resampling intervals.

With NumPy and SciPy installed, run `python3 -B -m unittest discover -s native/code`. The synthetic tests cover the write map, assignment, an exhaustive seven-column comparison for both targets, and image exchanges with a text-only correction. Run `python3 -B native/interpolation.py` to check 25 synthetic instances on a three-level grid. Each of 2,187 settings scales entire column changes by zero, one half or one. The analytical bound covers the continuous unit box for a common setting across inputs. It does not bound input-dependent masks or new directions.

## Native model run

Run this profile independently of the encoder and video experiments. Obtain the inputs directly on the compute host under the applicable terms. Keep them outside the checkout.

| Input | Local location | Source |
|---|---|---|
| MVSA-Multiple | `$ASSETS/mvsam/MVSA-multiple.zip` | [Archive revision](https://huggingface.co/datasets/yiming-l21/MVSA-M/tree/b7b0cd7fbf3dbfbd165bdf3517e41e5778ea77a0) |
| Qwen3-VL-8B-Instruct | `$VL_MODEL` with the four original shards, vocabulary, template, processor and model configuration | [Model revision](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) |

[Input sizes and SHA-256 digests](protocol/inputs.json) pin the required files. The CH-SIMS v2 entry is for the controlled profile.

The 14 model files occupy 16.34 GiB. The compressed dataset occupies another 0.88 GiB. The original `inputs.py mvsa --fetch-models` command supplies only the earlier encoders. Keep the original archive compressed.

The reference environment was Linux, CPython 3.10.22, PyTorch 2.6.0 with CUDA 12.4, Transformers 4.57.1, BF16 and SDPA on RTX 3090 cards with 24 GiB. One 24 GiB card suffices for this serial run. The optional three-card command uses the same model separately on each card. Plan space for inputs, the environment and private intermediate states. Inference over 22 edited conditions and multiple restorations accounts for most of the work.

```bash
P="$(cd .. && pwd -P)"
python3.10 -m venv "$P/rwp-vl"
export VL_PYTHON="$P/rwp-vl/bin/python"
"$VL_PYTHON" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
"$VL_PYTHON" -m pip install -r native/requirements-vl.txt
"$VL_PYTHON" -m pip check
export ASSETS="$P/assets"
export VL_MODEL="$ASSETS/Qwen3-VL-8B-Instruct"
export CUDA_VISIBLE_DEVICES=0
export VL_RUN="$P/rwp-native-01"

"$VL_PYTHON" -B native/replay.py native --work "$VL_RUN" --through index
```

The index step checks the size and SHA-256 of all 15 inputs, runs tests and builds the split before the first model pass. Inspect `logs/index-*.log`. Continue in the same shell with either the serial command below or the three-card alternative. Give the audit a new output directory.

```bash
"$VL_PYTHON" -B native/replay.py native --work "$VL_RUN" --resume
python3 -B native/audit.py --native-run "$VL_RUN" --out "$P/rwp-vl-replay-report"
```

Train, validation and test contain 13,642, 1,866 and 4,088 posts. Group counts are 12,552, 1,758 and 3,497. Four images failed decoding among 19,600 records. Identical image bytes or normalized text define linked groups. This split cannot rule out shared authors.

Use a new absolute directory. `--through NAME` stops after any step listed by `--plan`. To resume, keep inputs, interpreters, code and work directory unchanged and pass `--resume`. The driver records staged source digests, commands, step logs and completion flags. Use a new directory if you changed any intermediates. Reusing projections from another checkpoint or changing batch shape invalidates a matched comparison.

After the index check, the following command can replace the serial `--resume` line on a host with three matching cards. Choose three distinct device numbers. Run only one driver per directory. It partitions whole batches during observation, then assigns independent conditions to different cards. All cards use the same batch size. The serial driver checks the staged plan and records completion for all 17 steps. Inspect `logs/parallel-*.log` for worker progress. Omit `--resume` only if the directory does not yet exist.

```bash
CUDA_VISIBLE_DEVICES=0,1,2 "$VL_PYTHON" -B native/parallel.py --work "$VL_RUN" --resume
```

To cross-check the fixed-text comparison independently, reread the image votes and derive the pairs from the stored exchange mapping. This optional command checks agreement counts, the paired intervals against the original model, differences between the separate and joint layouts, and an exploratory half-credit calculation for ties. The order of pairs within a bootstrap draw matters for reproducing exact endpoints. The check runs on CPU after the native profile is complete.

```bash
"$VL_PYTHON" -B native/photo_check.py --work "$VL_RUN" --archive "$ASSETS/mvsam/MVSA-multiple.zip"
```

### Independent check of the two response errors

On a completed native run, [response_check.py](response_check.py) reads the saved class logits for the unmodified model, each input intervention and all four editing states. It uses NumPy on CPU. The polarity contrast is positive minus negative. The neutrality contrast is twice neutral minus the two other scores. Constant axis scales cancel in the normalized errors.

```bash
OPENBLAS_NUM_THREADS=1 "$VL_PYTHON" -B native/response_check.py --work "$VL_RUN"
```

The checker verifies 22 configurations and 5,632 restored batch digests. It resamples 3,497 groups 5,000 times with the same weights across configurations. The 156 interval checks comprise six measures for each configuration and the same six differences for four paired comparisons. The output gives joint minus separate in percentage points for both fit and selective restoration. The first error uses the input change as its scale. The second uses the change written by the corresponding program. The maximum over the two restoration targets is taken inside each bootstrap sample.

## Additional controlled checks

Start with the full base run and matching [follow-up replay](../followup/README.md#model-replay). Keep their absolute environment variables `ASSETS`, `BASE_RUN`, `OUT`, `ENCODER_PYTHON` and `DECODER_PYTHON`. Here `OUT` contains `matrix/setup.sh` and `matrix/runs`. Set `CREMA_RUN` if that corpus was reconstructed separately. Use Transformers 4.51.3 for the text decoder and 4.49.0 for the encoder. Keep the VL environment separate.

```bash
P="$(cd .. && pwd -P)"
export CUDA_VISIBLE_DEVICES=0
export CONTROL_RUN="$P/rwp-more-controls-01"
"$ENCODER_PYTHON" -B native/replay.py controlled --work "$CONTROL_RUN"
python3 -B native/audit.py --controlled-run "$CONTROL_RUN" --out "$P/rwp-control-report"
```

The first three steps join both calibrations by example, evaluate a restricted direction solve and reconstruct the unaligned sequences. Later steps check four encoder datasets, select the introductory examples from validation, test the text decoder, train the comparison models and resample entire videos. Fitting a weight program uses no encoder backpropagation. The sequence classifiers use gradient training. The workflow reads local assets and earlier private workspaces.

### Checking the five-fold LoRA comparison

The [five-fold trainer](../experiments/controls/lora_folds5.py) receives only the training portion when fitting a checkpoint. Each run saves epoch five before scoring the held-out fold. The standard-split classifier instead uses development macro-F1. To verify the five-fold records, keep the original base and calibration outputs. Run this check with NumPy on the compute host.

```bash
"$ENCODER_PYTHON" -B native/fold_check.py --base-run "$BASE_RUN" \
  --matrix "$OUT/matrix/runs/matrix" > "$P/lora-check.json"
```

The [checker](fold_check.py) reads 60 saved fits for CH-SIMS v2 and MELD. It verifies the partition, update counts, epoch trace, checkpoint and output digests, class labels and split alignment with the analytic program. It reports counts aggregated over the five folds for each seed. The published check is in `reference/replication.json → lora_folds`. The offline audit recomputes each score and compares it with the seed and summary CSVs. Rows labelled `off` disable auxiliary scores in the same classifier. Rows labelled `refit` train the text-only model separately. Table S27 uses the latter.

### Repeating the trained sequence comparison

[Sequence replay](sequence_repeat.py) reuses the exact three sequence input files and the original split definitions. It creates new training outputs away from the code, source run and calibration tree. Keep the original runs available. Use a new path for each run and a fresh Python process with one visible device. Run the comparison only after training completes.

```bash
export CUDA_VISIBLE_DEVICES=0
"$ENCODER_PYTHON" -B native/sequence_repeat.py train \
  --source "$CONTROL_RUN" --out "$P/repeat"
"$ENCODER_PYTHON" -B native/sequence_repeat.py compare \
  "$CONTROL_RUN" "$P/repeat" > "$P/compare.json"
```

`compare` verifies that rows, source groups and labels align before it checks logits. For each stream and split, it reports the number of byte-identical logit arrays, changed decisions, score averages and, for the multimodal classifier, differences from the program. Append `--strict` to `compare` to return a nonzero status if any logits differ in bytes. For a quick check, append `--probe` to both train commands and to the comparison of their outputs. This runs only the first held-out fold with seed 17 and all three modalities. It produces no estimate for the full comparison.

The primary results retain the first run. A second complete fit on the same inputs and seeds reproduces all 18 text-only logit arrays. The trained multimodal control changes 216 of 3,102 decisions on the standard split and 114 of 13,209 on disjoint videos, counting each seed separately. Its mean macro-F1 and accuracy on disjoint videos move from 62.60 and 75.98% to 62.74 and 76.04%. The program scores 57.05 and 78.42%. On the standard split, the lower endpoint of the macro-F1 difference changes sign. See [the repeated-fit record](reference/replication.json) and [how to interpret it](results.md#repeatability).

The strict audit compares a new run to the first release values. A re-fit can therefore return a nonzero audit status even on the same hardware. Check `trained_control_differences` against the complete `differences` list in `report.json`. The former counts fields linked to fitting the multimodal sequence control. It does not exclude them from the audit. Any additional differences require separate investigation.

### Checking the training protocol

This additional diagnostic changes the training backend for the sequence classifier. It leaves the primary measurements intact. Use a completed controlled run, two fresh output paths and the same single GPU for both fits. The option `--deterministic` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before importing PyTorch and enables deterministic algorithms. Both fits disable TF32 and cuDNN benchmarking. PyTorch can raise an error if a deterministic implementation is unavailable.

```bash
(
set -eu
export CUDA_VISIBLE_DEVICES=0
for tag in a b
do
  "$ENCODER_PYTHON" -B native/sequence_repeat.py train \
    --source "$CONTROL_RUN" --out "$P/fixed-$tag" --deterministic
done
"$ENCODER_PYTHON" -B native/fit_check.py --source "$CONTROL_RUN" \
  "$P/fixed-a" "$P/fixed-b" > "$P/fit-check.json"
"$ENCODER_PYTHON" -B native/sequence_repeat.py compare \
  "$P/fixed-a" "$P/fixed-b" --strict
)
```

[fit_check.py](fit_check.py) needs NumPy, PyTorch and the two local training outputs. Use only trusted checkpoints from your own runs. On CPU it verifies the protocols, row alignment, per-fit confusion matrices and scores. It counts identical checkpoint tensors and histories. Use an unused path for the redirected report. `compare --strict` tests the bytes of the **logit arrays**. For the first fold only, use a fresh pair of directories and add `--probe` to both train calls, the fit check and the comparison. For a default-backend probe, use another two directories and omit `--deterministic` from both training commands. Choose a different report filename for each pair.

On one RTX 3090 the first-fold probe for seed 17 changes 8 of 881 predictions in two default fits and zero in two deterministic fits. Across both splits, three seeds and both input settings, 36 of 36 logit arrays and 36 of 36 checkpoints match in the deterministic pair. The comparison counts 0 changed predictions out of 32,622, including repeated clips across seeds. These results apply to the tested stack. They do not establish which individual CUDA operation caused the original differences or guarantee identity on other systems. See [the three comparisons](reference/replication.json) under `stability`.

## Reading the output

| Question | Driver | Aggregate keys |
|---|---|---|
| Which posts and questions were used? | [Grouping](code/data.py), [prompts and observation hooks](code/native.py) | `fit_*` and the index log |
| How were columns chosen, fitted and written? | [Train and validation](code/fit.py), [linear algebra](code/mathops.py) | `fit_*` |
| Could another subset do better? | [Bound](code/bound.py), [final-layer replay](code/suffix.py) | `bound_*`, `suffix_*` |
| What happens in full BF16 inference? | [Column replacement](code/forward.py), [conditions](code/series.py), [paired analysis](code/effect.py) | `effect_direct_*`, `rollback_*` |
| What if coefficients are available or the input is already at the reference? | [Permission controls](code/permissions.py) | `permissions_*` |
| Can the operator rewrite a contrast using only the two checkpoints and known readout? | [Projection](code/recover.py) | `projection` |
| Does the same edit change caption generation? | [128 caption prompts](code/captions.py), [diagnostic plan](protocol/captions.md) | `captions` |
| Do recovered effects agree with image votes? | [Signs](code/direction.py), [paired uncertainty](code/vote_intervals.py) | `direction`, `vote_intervals` |
| Do corrections follow photographs at fixed text? | [Exchange](code/exchange.py), [paired analysis](code/exchange_stats.py) | `exchange` |
| How do calibrations and the introductory examples compare? | [Fold check](code/fold_bridge.py), [restricted solve](code/span.py), [evaluation](code/span_test.py), [examples](code/illustration.py) | `fold_bridge`, `span`, `span_test_*`, `illustration` |
| What changes under another prompt or free decoding? | [Qwen3-8B probes](code/qprobe.py) | `qprompts`, `qplain`, `qgeneration` |
| How does a temporal classifier perform? | [Inputs](code/sequences.py), [classifier](code/temporal.py), [folds](code/temporal_cv.py), [paired comparison](code/temporal_stats.py) | `temporal`, `sequence-*` |

Q1 is `joint` in filenames. Q2 is `rewrite-joint` and reuses the Q1 fit. `gray` replaces the photo with a uniform image. `noimage` omits the image field. Within a reference, `distinct64` and `joint64` use the same 64 columns. Separate assigns one contrast per column. Joint fits both. `random64` shuffles the single-axis assignments on those columns. Budgets 16, 64 and 256 take prefixes of the same selection path per reference. Column numbers may differ across references.

Use `effect_direct_*` for end-to-end results. Fit error scales each axis by its RMS change under the paired input intervention. `rp` and `rn` measure polarity and neutrality restoration relative to the changes written by that fit. `worst` is the larger error. `hybrid_0` and `hybrid_1` instead ask for the actual reference on the surviving axis. `effect_suffix_*` is a reduced BF16 diagnostic. `bound_*` evaluates the real-valued final operations using recorded states and stored changes. The bounds cover whole-column copies and continuous interpolation along each existing update. One fraction per column must apply to all examples. They do not cover BF16 execution or changes in the direction of an update. With arithmetic writes, an operator can also use the stored coefficients or project the two checkpoints’ difference onto the label readout. Both procedures can construct columns absent from either checkpoint. The [projection control](protocol/operation.md) reads no fitted coefficients.

The proxy for 3,534 posts depends on their text and image votes. The 64 opposite majorities have no fused target. The sign analysis includes signed images without a text majority. Exact zeros are computed before contrast scaling and counted as mismatches. Image exchanges use the first post in each duplicate group and keep both directions together for resampling. Synthetic pairs have no human sentiment label. The [photo ordering analysis](code/ordered.py) tests the *original photos’* relative ratings at fixed text. Both texts of an exchange stay together during resampling. The [plan](protocol/image-order.md) defines eligibility for polarity, opposite signs and neutrality. Use `image_order` for this comparison.

The caption check uses only images. Count first-token changes and changes starting later in the same greedy continuation. The mean first-step total variation `mean_tv` is stored as a fraction. The controlled profile uses `qgeneration` for a different experiment on Chinese text and a different model. Neither test measures the quality of generated language.

See the [initial plan](protocol/plan.md), [frozen comparisons](protocol/design.md) and [additional checks](protocol/amendments.md). This was exploratory work on known splits. The records document decisions and their timing.

## Discrepancies and privacy

With a private replay, `audit.py` compares every released field for the selected profile. Both directories can be supplied at once. Integer and categorical values must match. Differences above 1e-8 in continuous fields are written to `report.json` with `--out` and return a nonzero status. Structural inconsistencies raise errors. Hardware and software differences can affect BF16 rounding, validation choices and training. Keep the initial discrepancy report and check input digests, batch order and seeds before interpreting changes.

Keep work directories private. They contain text, indices, activations, predictions, selected examples, fitted weights and column backups. The public files contain code, prompt templates, protocols and aggregates. No additional license is granted.
