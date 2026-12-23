# Running the study

[Overview](../README.md) · [Inputs](inputs.md) · [Method](method.md) · [Table index](results.md)

## Choose the level of reproduction

1. Run `python3 -B verify.py` to recompute the headline results from checked aggregate files. This needs only the standard library. Add `--tables ../tables` to export numbered rows to a new directory.
2. Run `python3 -B reproduce.py PROFILE --plan` to see the exact ordered commands and input groups for any profile. This performs no writes.
3. Prepare the [inputs](inputs.md) for that profile on the compute host. Run `reproduce.py` to regenerate local features, solve for the weights, apply the interventions and score the held-out data. Compare those results with the released tables as described below.

## Environments

The reference configuration is Linux x86-64, Python 3.10, PyTorch 2.6 and a CUDA GPU. The verification host has 24 GiB per GPU. The runner uses one visible device at a time. A 24 GiB card is a tested configuration, not a measured lower bound. Some media and decoder routines use CUDA directly. The script that checks aggregate tables needs no GPU.

```bash
python3.10 -m venv ../rwp-encoder
source ../rwp-encoder/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -B -m unittest discover -s tests
export CUDA_VISIBLE_DEVICES=0
```

The encoder uses Transformers 4.49.0. The Qwen3 stages use 4.51.3 and Accelerate 1.6.0 in a separate environment. Leave the encoder environment active when launching a mixed run.

```bash
python3.10 -m venv ../rwp-decoder
../rwp-decoder/bin/python -m pip install -r requirements-decoder.txt
../rwp-decoder/bin/python -m pip check
export DECODER_PYTHON="$(cd ../rwp-decoder/bin && pwd)/python"
```

An absolute interpreter path is important because stages change their working directory. Use a PyTorch build compatible with the local CUDA driver. The two manifests pin the direct packages. The verification host used PyArrow 23.0.1 in a separate interpreter. By default the local runner uses PyArrow from the encoder environment. Set `ARROW_PYTHON` to another absolute interpreter path if needed.

Use Python without `-O`. Integrity tests and model checks rely on assertions. Expect substantial disk use for the raw inputs, intermediate caches, candidate scores, full fine-tuning checkpoints and output arrays. The input table in the [data guide](inputs.md) excludes all generated files. The exhaustive route alone can write around 16 GiB of candidate outputs. Keep at least 15 GB of additional free disk for its safety check. For the largest combined run, reserving at least 100 GiB beyond the inputs is a practical planning allowance. A fast local filesystem helps with media decoding and memory-mapped files.

## Profiles

A profile includes its dependencies. Shared stages are scheduled once. Use `python -B inputs.py PROFILE --list` to inspect the required assets. The identifiers in the last column point to the principal output subdirectories inside `--work`.

| Profile | Purpose | Principal outputs |
|---|---|---|
| `text` | Binary and three-class SST, MOSI and CH-SIMS v1. Includes text-only readout and compact fusion where applicable. | `base/results/{heads_base,native_base}` |
| `compact` | Adds MOSEI, the SIMS-T transition check and the neutral-bias control. | `base/results/replication` and `controls/tables` |
| `text-tuned` | Runs separate fine-tuning and LoRA controls for the eight early text tasks. | `base/results/gradient_*` |
| `sims2`, `meld`, `crema` | Per-corpus programs, calibration controls, responses, restoration and direction checks where annotations permit. | `matched/tables` and `withdrawal/tables` |
| `mosei` | MOSEI preparation and the standard three-class program for the later comparisons. | `base/classic/results` |
| `folds` | CH-SIMS v2 five-fold evaluation by video, including ten mixed layouts. | `withdrawal/tables/sims2_group5` |
| `abstract` | Three standard evaluations plus the video-disjoint v2 folds. | All of the preceding matched and v2 fold results |
| `disjoint` | Adds the v2 subset screened against v1, MELD episode folds and common-reference comparisons. | `withdrawal/tables/{sims2_new5,meld_group5}` and `controls/tables/matched` |
| `interpretability` | Adds alternative encoders, transfer, local readout geometry, residual checks and sign replay. | `matched/tables` and `controls/tables` |
| `budgets` | Adds exhaustive unit choices, faults, repairs, intervention limits, protection and alerts. | `withdrawal/outputs/budget` and `withdrawal/tables` |
| `timing` | Recomputes build, input and inference costs on the current machine. | `matched/tables` |
| `controls` | Matched training inputs, disjoint fold preparation, forward-only controls, feature erasure and prompt controls. | `controls/{outputs,patches,tables}` |
| `trained` | Adds gradient baselines on the standard tasks and the source-disjoint LoRA runs. | `controls/{patches,tables}` |
| `qwen` | Qwen3-8B programming, precision, centering, ties, English tasks, folds and readout controls. | `controls/tables` |
| `rollback` | Includes Qwen and trained control tables, on-task replay and unrelated text with edits active and after rollback. | `decoder/{arrays,tables,checks}` |
| `full` | Union of the public model profiles, audits and checkpoint replay. | All of the above |

The `text-tuned`, `trained`, `rollback` and `full` profiles include gradient comparisons. The main writing and withdrawal algorithms do not call a gradient optimizer. The `rollback` profile includes baseline outputs because the final audit verifies its upstream comparison tables. Run `qwen` to isolate the forward-only decoder experiment.

## Example sequences

Each work path below is new on the first invocation. Keep the checkout, input and work directories separate. Do not run concurrent writers against one work directory.

### Early text and multimodal results

```bash
python -B reproduce.py compact --assets ../assets --work ../compact-run
python -B score_compact.py --work ../compact-run --mosei --out ../compact-check
python -B reproduce.py text-tuned --work ../compact-run
python -B score_compact.py --work ../compact-run --mosei --trained
```

For a text-only start use `reproduce.py text` and omit `--mosei` from the scoring command. The scorer recomputes class counts, argmax decisions, mean performance over seeds 17, 31 and 47 when requested, and the paired tests from local prediction arrays. The score output is written before comparison so a divergent run is still inspectable.

### Model interventions and held-out sources

```bash
python -B reproduce.py sims2 --assets ../assets --work ../study-run
python -B verify.py --work ../study-run --scope sims2
python -B inspect_pair.py --work ../study-run --dataset sims2 --pair VP --row 0
python -B reproduce.py abstract --work ../study-run
python -B verify.py --work ../study-run --scope abstract
python -B reproduce.py disjoint --work ../study-run
python -B verify.py --work ../study-run --scope disjoint
```

The target label never selects the local row during inspection. `--pair` accepts `AP`, `AN`, `VP` or `VN`. A successful replay verifies the saved restored pair, compares actual logits with the recorded scores and checks the parameter digest after leaving the intervention context. `--cpu` applies only to the single-example inspection where the model permits it.

### Full registered run

```bash
python -B inputs.py full --assets ../assets --verify
python -B reproduce.py full --plan
python -B reproduce.py full --assets ../assets --work ../complete-run \
  --decoder-python "$DECODER_PYTHON"
python -B verify.py --work ../complete-run --scope full
python -B score_compact.py --work ../complete-run --mosei --trained
```

For the specific decoder experiments, substitute `qwen` or `rollback` for `full`. The training-free encoder work can run with the encoder interpreter alone. The `budgets` verifier includes the `abstract` and `disjoint` tables. The `decoder` check expects the tables from a `rollback` or `full` run. Full coverage here refers to the released model profiles. The [evidence map](results.md) distinguishes them from the numerical table exporter and from the complete internal study archive.

## Comparing a new run

Use `python -B verify.py --work PATH --scope NAME` after the corresponding profile. A scope selects the reference columns to compare. Scopes overlap, so their table counts cannot be added.

| Scope | Required run | Coverage |
|---|---|---|
| `abstract` | `abstract` | 44 tables across the three standard settings and five video-disjoint folds |
| `disjoint` | `disjoint` | 55 tables including the screened subset and episode folds |
| `budgets` | `budgets` | 103 tables including searches, response diagnostics and withdrawal rules |
| `controls` | `controls` | 9 tables on input alignment, folds, prompts and forward-only programs |
| `trained` | `trained` or `full` | 33 tables including decisions, paired effects, response errors, training seeds and held-out sources. For a standalone run only encoder rows of the joint v2 fold tables are expected. |
| `qwen` | `qwen` | Decoder precision, label choices, native replay and v2 decoder folds |
| `decoder` | `rollback` | Background text, restored logits, controls and paired contrasts |
| `full` | `full` | 326 tables from the matched, withdrawal, control and decoder stages, including the original-checkpoint restoration flags for all three datasets |

Run the compact scorer separately for Tables II–IV and the early paired controls. The full comparison skips mixed cost and measurement tables (`build`, `latency`, `cost`, `text_cost`, `neural_costs`, `neural_seeds` and `erasure`). Per-seed class counts and withdrawal statistics are checked in `pred_seeds` and `withdrawal_seeds`. The [paired gain analysis](../experiments/matched/paired_gains3.py) uses the same 5,000 draws for each program and the external control, then omits each group in turn while holding all fits fixed.

## Resuming and investigating differences

Each workspace contains copies of the executable modules, source and protocol digests, input links, step receipts under `steps/` and logs under `logs/`. The wrapper rechecks the selected input digests on each invocation. A completed stage requires its receipt and matching log. To extend a completed run, place the additional files in the same asset root and request a larger profile with the same `--work`. Avoid changing working inputs or deleting intermediate files. Receipt checks alone cannot detect all possible output corruption.

If a stage fails, inspect its log before reissuing the same command. Several stages validate and reuse partial artifacts. If an incomplete or different artifact is rejected, preserve the failed directory and use a fresh sibling. Do not disable assertions, change a digest to force acceptance or copy archived reference predictions into a new run.

A numerical difference may reflect preprocessing, precision, device kernels, thread count, a different data revision or a genuine implementation error. Start with the input digests, counts, zero-overlap checks and label order. Then compare the confusion matrices and response channels. Timings are machine dependent. No wall-clock test is part of the reference headline check.

Keep a private copy of the commit identifier, effective package versions, input digests, work directory and logs. A local run contains derived representations, model parameters, identifiers and possibly raw text. Do not publish that directory.
