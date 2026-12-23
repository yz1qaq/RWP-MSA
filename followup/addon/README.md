# RWP-MSA · R8 reproduction supplement

[中文说明](#中文说明)

These experiments extend the [original base workflow](https://github.com/yz1qaq/RWP-MSA/tree/v1.1.0) at commit `964bd2bae8463a6799b6be8c4b885e38177aa249`. The current tag contains both parts. Use [the full instructions](../README.md#model-replay) for a single command or follow the manual stages here. The dated design notes describe the earlier experiment order. All third-party assets stay on the compute host.

## Start with the stored aggregates

Run in `followup/addon` with ordinary Python 3.10 or newer, without `-O`. Use a fresh path for each output.

```bash
python3 -B verify_reference.py --json ../../../checks-r8.json
python3 -B replay.py --plan
```

These commands check the package against `SHA256SUMS` and audit the 114 CSV files under `reference/` plus the seven diagnostics under `extra_reference/` using only the standard library. They check counts, calculations, several interval properties, text checks, unit choices, the polarity bound, and the correspondence to manuscript results. They cannot regenerate predictions or bootstrap draws from aggregates. The SHA file covers the distributed inputs to the audit, not itself. Inspect individual tasks with `--profile core`, `--profile sims2` or `--profile qwen` and `--plan`. A profile is a subset of the R8 jobs. The commands below assume the full base run.

## Compute the base inputs on the server

Use Linux, Bash, GNU core utilities, Python 3.10, CUDA and the two pinned environments in [the base guide](../../docs/experiments.md). The encoder uses PyTorch 2.6 and Transformers 4.49.0. The decoder uses Transformers 4.51.3. A CUDA device with 24 GiB was tested. The device numbers selected here must be available locally to the job. Large base runs including media caches and baseline training have additional storage requirements. Follow [the input guide](../../docs/inputs.md) and obtain each licensed data file directly on the compute server. Do not bypass access conditions. The R8 scripts run from local server files and keep the model loaders offline.

Keep `assets`, `rwp-encoder` and `rwp-decoder` alongside the repository. From the repository root run the following, or use a previously completed and checked full run.

```bash
source ../rwp-encoder/bin/activate
export DECODER_PYTHON="$(cd ../rwp-decoder/bin && pwd)/python"
python -B inputs.py full --assets ../assets --verify
python -B reproduce.py full --assets ../assets --work ../complete-run \
  --decoder-python "$DECODER_PYTHON"
python -B verify.py --work ../complete-run --scope full --report ../comparison.json
```

The full base run includes trained baselines. The new weight-writing tests do not train the encoder. They fit supervised coefficients, gates and calibration on training inputs. The standard implementation uses an analytic derivative of the frozen readout. The finite-difference reference has its own measurements. The language-model prompts and task formats are in [the base prompt guide](../../docs/prompts.md) and `code/templates8.py` here.

## Rebuild the new runs

Start from the repository root with the full base run above. Use new sibling directories. The drivers reject existing result folders containing previous runs. Preserve absolute interpreter paths when changing directories. If multiple GPUs are available, pass `--device 0,1,2,3` to `replay.py` only. Each additional diagnostic uses one GPU. The main runner executes the paired timings before distributing other tasks. The original tests used four RTX 3090 devices for the independent replay. They also used a separately verified CREMA-D base run with the same one-thread construction as v1.1.0. To use a separate base, add `--crema-run /absolute/path/to/crema-run` to `COMMON`. Otherwise the full base directory serves all corpora.

```bash
P="$(cd .. && pwd -P)"
cd followup/addon
export ENCODER_PYTHON="$P/rwp-encoder/bin/python"
export DECODER_PYTHON="$P/rwp-decoder/bin/python"
COMMON=(--base "$P/complete-run" --assets "$P/assets" --encoder-python "$ENCODER_PYTHON")
"$ENCODER_PYTHON" -B replay.py "${COMMON[@]}" \
  --work "$P/r8-run" --decoder-python "$DECODER_PYTHON" --device 0
"$ENCODER_PYTHON" -B run_extra.py "${COMMON[@]}" \
  --work "$P/r8-run" --output "$P/r8-pairs" --device 0
"$ENCODER_PYTHON" -B run_bound.py "${COMMON[@]}" \
  --work "$P/r8-run" --extra "$P/r8-pairs" --output "$P/r8-bounds" --device 0
python3 -B verify_reference.py --work "$P/r8-run" --joined "$P/r8-pairs/joined" \
  --extra "$P/r8-pairs" --bounds "$P/r8-bounds" --json "$P/r8-comparison.json"
```

The full plan records its 51 jobs and file fingerprints in `plan.json`. Job receipts, failure logs, parameters and predictions stay in the new work directory. `check_runs.py` recomputes statistics from saved row arrays and writes `row-replay.txt`. The other two drivers replay physical interventions, check the original logits and record fold assignments. Keep all generated row outputs, data links and checkpoints private. Only the aggregate tables are included here.

A comparison reports changed floats explicitly. A relative tolerance of 1e-7 and an absolute tolerance of 1e-8 apply to floating-point cells. Integer counts, selectors and strings must agree. The seven additional aggregate files must match byte for byte. A mismatch can reflect numerical drift and needs inspection. Resource fields defined in `verify_reference.resource` are checked for positive finite values and counted separately. Hardware timings are not scientific replications. Inspect cached-state and native full-model results separately, particularly for Qwen3-8B in BF16.

## Interpretation and provenance

- `design.md`, `matrix.md` and the three `*_plan.md` files record the staged exploratory decisions. These are sequential follow-ups to existing results. They do not constitute a prospectively registered trial. A held-out fold here is reused for multiple checks.
- The six checks use four audiovisual responses and two fixed-input text score levels. Whole-unit restoration is the constrained operation being evaluated. A known external term can be subtracted directly. Neither full-vocabulary preservation while active nor the causes of a speaker's emotions follow from the six checks.
- In `reference/matrix_*` the v2 keys are `sims2` (standard split), `sims2_group5` (all clips in five video folds), and `sims2_new5` (new-source subset). Do not pool the three. The confusion counts use all test cases. Responses use eligible donors. The 5,000 draws per setting resample sources from fixed fits. They are not independent trials.
- The signs in `reference/cross_sign.csv` compare one modality with text. `extra_reference/conflict_*` use opposite audio and visual ratings on the same clip. The 2,970 disjoint assignments and the two intact orientations in `assignment_*` use training probes only. `bound_*` cover all eligible probes, not just conflicts. Count simultaneous matches and reversals separately. A higher net score does not imply a conclusive joint hit-rate difference.
- `reference/qfull.csv` records two evaluations of each example under different gates. Distinguish rollback, active behavior, and agreement with a shortcut based on cached states. Prompt sensitivity, interaction and nominal-label tests are exploratory and are kept even when performance decreases.

## 中文说明

本版已包含基础实验与 R8 后续脚本。先在 `followup/addon` 执行第一组命令，无需 GPU 或联网即可核对 121 份汇总表。该步骤不能重建模型预测。

需要逐样本复跑时，在计算服务器按仓库根目录下的 `docs/inputs.md` 和 `docs/experiments.md` 直接获取获准使用的数据和检查点，建立两个 Python 环境。后一组和最后一组命令均从仓库根目录开始。按上面的指令完成基础实验、51 个 R8 主任务、冲突标注检验和误差下界检验。完整复跑可以复用已经核验的基础目录。每次使用新的输出目录，确保保留历史结果。计时、内存和预测值分别核验。原始样本、逐条分数、恢复向量和检查点留在服务器。

阅读结果时先看固定预测条件下的单元恢复，再看各模态与独立人工标注的一致性。与纯文本程序的 F1、准确率差衡量加入视听特征的收益。它们不能单独证明写入位置就能提高分类性能。标准划分、视频互斥五折和新增来源五折存在重叠。汇总复算、同环境复跑和独立新数据检验的证据强度不同。
