# Reproducing the controlled experiments

This guide preserves the v1.2.0 numbering. Use the [current results index](../native/results.md) and [extended replay](../native/README.md) for the later experiments.

[Overview](../README.md) · [中文概览](../README.zh-CN.md) · [Calibration and layout protocol](addon/README.md) · [Base environments](../docs/experiments.md) · [Inputs](../docs/inputs.md)

The v1.2.0 tree contains the base experiments and this extension together. Use the repository root for every command below. Data and checkpoints must be obtained on the compute host under the applicable terms. Keep fitted parameters, predictions, original model entries and intermediate features private. No language-model service supplies any scores.

## Offline audit

```bash
python3 -B paper.py --out ../rwp-report
python3 -B reproduce.py full --plan
bash followup/replay_all.sh --plan
```

The first command uses only the Python 3.10+ standard library. It checks the base and extension manifests, derives the four-dataset comparison and fold totals, and checks the bound, sign counts, placement and decoder results. The two plans require no trained model or input files. For just the follow-up audit, use `python3 -B followup/verify.py`. To export plot data separately, use `python3 -B followup/points.py ../new-points`. Figure 8 lists dataset, next-token agreement without and with a gate, then macro-F1 without and with a gate. Prediction arrays and bootstrap draws require the model replay.

| Question | Files under `followup/` | Paper |
|---|---|---|
| How was the rule written and calibrated? | `addon/code/calibration8.py`, `addon/code/matrix8.py`, `addon/reference/matrix_summary_*.csv` | Tables V–IX, S28–S29 |
| Which pairs are recovered by search or attribution? | `addon/code/search8.py`, `addon/code/interpret8.py`, `addon/reference/search_results_*.csv`, `addon/reference/attribution_*.csv`, `addon/reference/vocab_*.csv` | S30–S33 |
| Can two disjoint pairs still share both effects? | `addon/extra_reference/bound_*.csv`, `pairs/verify_pairs.py`, `pairs/reference/` | VI, S35 |
| What happens as polarity terms move? | `transfer/study/physical10.py`, `transfer/first/transfer.csv`, `transfer/extra0/folds.csv`, `transfer/extra0/signs.csv` | Fig. 6, S36–S37 |
| Does placement matter? | `transfer/study/slots10.py`, `transfer/first/restoration.csv`, `transfer/first/tokens.csv` | S38 |
| Do fitted signs agree with human ratings? | `addon/reference/cross_sign.csv`, `pairs/reference/joint_sign.csv`, `addon/extra_reference/assignment_rates.csv` | IX–X, S34 |
| What if two text scores are checked too? | `transfer/study/other10.py`, `transfer/six/`, `transfer/extra0/six_summary.csv` | XI, S39 |
| How sensitive are the results to coefficients and prompts? | `addon/code/calibration8.py`, `addon/code/templates8.py`, `addon/reference/sensitivity_*.csv`, `addon/reference/prompt_*.csv` | S40–S41 |
| How do precision, gating and cached states affect the decoder? | `addon/code/q8*.py`, `addon/reference/qtask_*.csv`, `addon/reference/qoff_*.csv`, `addon/reference/qfull.csv` | XII, Fig. 8, S42–S45 |

In `attribution_*.csv`, `id` identifies a subset of units. Each row reports aggregate effects for the indicated intervention. The S numbers refer to the submission candidate. Earlier plans occasionally use different figure numbers. The base table exporter retains its original numbering. Several experiments reuse clips, so comparisons do not count as independent observations. Human agreement and rule fidelity have separate denominators from the standard split. See [specific keys and assumptions](addon/README.md#interpretation-and-provenance).

### Which calibration?

The current results come from the analytic readout derivative. The older finite-difference reference is retained as a control. For the CH-SIMS v2 video folds compare `addon/reference/matrix_summary_sims2_group5.csv` (dedicated row) with the base five-fold results. With analytic calibration, one text-only prediction changes. Text-only macro-F1 / accuracy move from 54.26 / 75.13 to 54.09 / 75.11. Full scores round to 57.05 / 78.42 in both runs. Gains use unrounded scores. Use `sims2` for the standard split and `sims2_new5` for the new-source subset. Do not add their counts to the five folds.

## Model replay

### 1. Prepare licensed inputs and a full base run

Use a GNU/Linux host with Bash and CUDA. Review [inputs and hashes](../docs/inputs.md) and [the two environments](../docs/experiments.md#environments) first. Use the clone's parent directory for the environments, assets, reports and outputs. The paths below are absolute. Choose an available device. A fresh base run includes trained comparisons. The weight program itself fits supervised coefficients on frozen features without encoder backpropagation.

```bash
P="$(cd .. && pwd -P)"
export ENCODER_PYTHON="$P/rwp-encoder/bin/python"
export DECODER_PYTHON="$P/rwp-decoder/bin/python"
export BASE_RUN="$P/complete-run" ASSETS="$P/assets"
export GPUS=0 OUT="$P/rwp-replay-01"
"$ENCODER_PYTHON" -B inputs.py full --assets "$ASSETS" --verify
CUDA_VISIBLE_DEVICES=0 "$ENCODER_PYTHON" -B reproduce.py full \
  --assets "$ASSETS" --work "$BASE_RUN" --decoder-python "$DECODER_PYTHON"
"$ENCODER_PYTHON" -B verify.py --work "$BASE_RUN" --scope full --report "$P/base-check.json"
```

**If the strict base comparison fails, keep the report.** The [diagnostic mode](../docs/experiments.md#inspect-differences) checks a limited set of FP32 fields. Run the next command separately, after reading the strict report. Do not weaken its tolerance. A status of `diagnostic` is distinct from a strict pass.

```bash
"$ENCODER_PYTHON" -B verify.py --work "$BASE_RUN" --scope full \
  --fp32-diagnostics --report "$P/base-diagnostic.json"
```

A previously verified full base run can be reused. Restore the environment variables above before continuing. Keep the trained controls, including the input records in `controls/patches/neural`. The [comparison guide](../docs/experiments.md#inspect-differences) documents strict and diagnostic checks. Inspect differences before proceeding. For a separately verified CREMA-D base, set `CREMA_RUN`. For separately archived baseline snapshots set `TRAINED_PATCH_ROOT` to the matching neural directory. The scripts check training records and model digests.

### 2. Select the pair-check environment

For the original half-response test, use CPython 3.12.3 and NumPy 2.5.5. Only the pair script requires this optional third environment. If `PAIR_PYTHON` is unset it uses the encoder environment. On the checked run with Python 3.10.22 and NumPy 1.26.4, two CSVs differed by less than 3e-14 percentage points.

```bash
python3.12 -m venv "$P/rwp-pairs"
export PAIR_PYTHON="$P/rwp-pairs/bin/python"
"$PAIR_PYTHON" -m pip install -r followup/requirements-pairs.txt
```

### 3. Run and compare

```bash
bash followup/replay_all.sh
python3 -B paper.py --replay "$OUT" --out "$P/rwp-local-report"
```

The second command checks the two saved comparison reports against the current files. It requires all 114 matrix summaries, 7 extra diagnostics and 23 final-stage summaries. After these checks, `headline.json` and the two figure files come from your run. `replay.json` summarizes the comparisons, and `followup.json` records the bundled reference audit. Without `--replay` the headline and plot values use the bundled aggregates. Neither form runs inference.

Choose a new `OUT` outside all input directories and this checkout. One GPU suffices for serial execution. To distribute independent jobs, set `GPUS=0,1,2` if these devices are available to the job. Check device indices and job permissions on shared hosts. The timed pairs run first. One worker is assigned to each device. The experiment drivers keep offline mode enabled for model loading.

| Location under `OUT` | What to inspect |
|---|---|
| `matrix/plan.json`, `matrix/logs/` | Fingerprints and logs for 51 jobs, including decoder controls |
| `assignments/`, `bounds/` | Conflict diagnostics, disjoint choices and lower bounds |
| `matrix-comparison.json` | 114 summaries and 7 additional diagnostics, with separate hardware fields |
| `transfer/new/logs/` | 7 grid, 7 placement and 3 matched control jobs |
| `transfer/comparison.json` | 5 pair summaries, 15 grid and placement tables, 3 controls |

Both comparison stages check integer counts and strings exactly. Ordinary floating-point cells use absolute tolerance 1e-8 and relative tolerance 1e-7. The seven extra files must match byte for byte. Timings and memory can vary across systems. Retain the logs and reports. A mismatch warrants inspection, particularly in BF16. No inference about untested tasks follows from a match.

For stage-by-stage work, the [manual commands](addon/README.md#rebuild-the-new-runs) replace the first three stages. For the last stage alone use the four directories below and the same paths and environment from steps 1–2. This also lets a later run reuse checked earlier stages. A failed run should be kept intact. Use a new `FRESH` for another attempt.

```bash
export WORK_R8="$OUT/matrix" PAIRS="$OUT/assignments" BOUNDS="$OUT/bounds"
export FRESH="$P/rwp-last-stage-02"
bash followup/run_followup.sh
python3 -B followup/compare.py "$FRESH"
```

## 中文使用说明

本版在一个仓库内提供基础实验与后续脚本。请从仓库根目录执行各组命令。第一组可在普通电脑上离线重算主要数字并查看任务计划。图 6 和图 8 的数据随报告导出。表号按投稿候选补充材料标注，完整补充与历史版本的表号会有差异。

模型复跑分三步。先在服务器直接取得获准使用的输入，按基础环境说明安装依赖并检查校验和，完成 `full` 基础实验。保留对照检查点。再按需建立配对检验环境。最后运行 `bash followup/replay_all.sh`。单卡将 `GPUS` 设为 0，多卡可设为可用编号列表。输出必须是新目录。完整脚本先跑 51 项任务，再做冲突、配对和下界检验，最后完成 17 个转移、位置与匹配对照任务。已有核对过的基础结果可直接复用。基础实验若严格核验未通过，请先检查差异，再单独保存 FP32 诊断报告。诊断状态不能算作严格通过。

本地模型复跑后，使用 `python3 -B paper.py --replay "$OUT" --out "$P/rwp-local-report"` 重新核验 144 份汇总文件，并从复跑结果生成摘要和两张图的数据。请先比较 `matrix-comparison.json` 和 `transfer/comparison.json`，再读对应的原始汇总表和日志。硬件测量、数值误差与逐字节一致分开记录。旧版有限差分与新版解析校准在视频五折上有一条纯文本预测不同。请按校准方式区分两组增益，并将规则复现与人工判断分开解释。
