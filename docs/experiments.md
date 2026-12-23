# Running the study

[Overview](../README.md) · [Inputs](inputs.md) · [Method](method.md) · [Table index](results.md)

**Base workflow.** Run this stage before [the calibration, placement and decoder experiments](../followup/README.md#model-replay). The profile named `abstract` and the numbered exports refer to the earlier study. For the current abstract, run `python3 -B paper.py` from the repository root.

## Choose the level of reproduction

1. Run `python3 -B verify.py` to recompute the earlier base results from checked aggregate files. This needs only the standard library. Add `--tables ../tables` to export numbered rows to a new directory.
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

### Numerical settings for replication

The [early compact program](../experiments/text/compact.py) extracts frozen features on the model device. It uses the CPU to calibrate the axes and score the validation sets of the eight early text tasks. It returns to the extraction device for the test sets. A diagnostic run that used the GPU throughout preserved class decisions but changed some FP32 scores. This split of operations applies to the early compact program only.

The runner also sets the linear algebra thread count per stage. CH-SIMS v2 and MELD use two threads for the initial encoder solve. CREMA-D uses one for its corresponding solve. The timing profile repeats the fits with the same counts and checks the coefficients bit for bit. Keep the two `build3` invocations separate. If you switch releases, start a fresh work directory to avoid mixing feature caches, fitted coefficients or step receipts.

## Profiles

A profile includes its dependencies. Shared stages are scheduled once. Use `python -B inputs.py PROFILE --list` to inspect the required assets. The identifiers in the last column point to the principal output subdirectories inside `--work`.

| Profile | Purpose | Principal outputs |
|---|---|---|
| `text` | Binary and three-class SST, MOSI and CH-SIMS v1. Includes text-only readout and compact fusion where applicable. | `base/results/{heads_base,native_base}` |
| `compact` | Adds MOSEI, the SIMS-T transition check and the neutral-bias control. | `base/results/replication` and `controls/tables` |
| `text-tuned` | Runs separate fine-tuning and LoRA controls for the eight early text tasks. | `base/results/gradient_*` |
| `sims2`, `meld`, `crema` | Per-corpus programs, calibration controls, responses, restoration and direction checks where annotations permit. | `matched/tables` and `withdrawal/tables` |
| `illustrations` | Rebuild the CH-SIMS v2 validation example pool. No test clip is encoded for this step. | `base/classic/results/address/sims23_standard_dev` |
| `mvsa` | Optional MVSA-Multiple text and image experiment for S2, S5 and S18. | `base/classic/results/{address,mismatch}/mvsam3_standard_test` |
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
| `full` | Model experiments, the validation examples, audits and checkpoint replay. The optional `mvsa` control runs separately. | All of the above except `mvsa` |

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
python -B verify.py --work ../complete-run --scope full --report ../comparison.json
python -B verify.py --work ../complete-run --scope measurements --report ../resources.json
python -B score_compact.py --work ../complete-run --mosei --trained --strict
```

For the specific decoder experiments, substitute `qwen` or `rollback` for `full`. The training-free encoder work can run with the encoder interpreter alone. The `budgets` verifier includes the `abstract` and `disjoint` tables. The `decoder` check expects the tables from a `rollback` or `full` run. The `full` profile does not require the optional image archive. The [evidence map](results.md) distinguishes them from the numerical table exporter and from the complete internal study archive.

### Earlier supplementary analyses

Use the encoder environment for these local checks. The validation-only command works with the same inputs as `sims2`. These commands build S1 independently of the larger profiles.

```bash
python -B reproduce.py illustrations --assets ../assets --work ../example-run
python -B score_support.py --examples-work ../example-run --out ../private-examples
```

The selector keeps speech and text active, then compares the positive minus negative logit with vision off and on. Within corrected and newly introduced errors, it selects the clip whose absolute shift is nearest the group median. It verifies the validation counts before writing `S1_private.csv`. That file contains local array positions and scores. Do not publish it. No example file is created unless both `--examples-work` and a fresh `--out` path are supplied.

After `disjoint` or `full`, check the earlier CH-SIMS v2 and MELD analyses. The optional MVSA-Multiple run adds the text and image control. The second command below lists its inputs. Once the inputs are available, the third command builds its outputs. The last command checks all three corpora together.

```bash
python -B score_support.py --work ../complete-run
python -B inputs.py mvsa --list
python -B reproduce.py mvsa --assets ../assets --work ../image-run
python -B score_support.py --work ../complete-run --mvsa-work ../image-run
```

To check MVSA-Multiple alone, pass only `--mvsa-work ../image-run`. To include S1 after `full`, append `--examples-work ../complete-run --out ../private-checks` to the combined command. The scoring script derives the quantities from local outputs before reading any reference table. The joint check compares 201 aggregate rows across eight tables. The private example rows are excluded from that count.

## Comparing a new run

Use `python -B verify.py --work PATH --scope NAME` after the corresponding profile. A scope selects the reference columns to compare. Scopes overlap, so their table counts cannot be added.

| Scope | Required run | Coverage |
|---|---|---|
| `abstract` | `abstract` | 44 tables across the three standard settings and five video-disjoint folds |
| `disjoint` | `disjoint` | 55 tables including the screened subset and episode folds |
| `budgets` | `budgets` | 103 tables including searches, response diagnostics and withdrawal rules |
| `controls` | `controls` | 9 tables on input alignment, folds, prompts and forward-only programs |
| `trained` | `trained` or `full` | 33 tables including decisions, paired effects, response errors, training seeds and held-out sources. For a standalone run only encoder rows of the joint v2 fold tables are expected. |
| `qwen` | `qwen` | 51 tables on decoder precision, label choices, native replay and v2 decoder folds |
| `decoder` | `rollback` | Seven tables on background text, restored logits, controls and paired contrasts |
| `full` | `full` | 326 tables from the matched, withdrawal, control and decoder stages, including the original-checkpoint restoration flags for all three datasets |
| `measurements` | `full` | 21 additional tables with both fixed fields and host measurements. These include the timed builds, erasure controls and training costs. |

Run the compact scorer separately for Tables II–IV and the early paired controls. The `full` and `measurements` scopes are disjoint. The latter compares 2,129 stable fields across 220 rows, including parameter counts, byte counts, results by seed and erasure diagnostics. Its [measurement checks](../checks/resources.py) require finite, nonnegative timings and memory readings, ordered intervals and consistent per-clip times. Device names and software builds can differ. The report lists all host-dependent columns excluded from numerical matching. Per-seed class counts and withdrawal statistics are checked in `pred_seeds` and `withdrawal_seeds`.

The [paired gain analysis](../experiments/matched/paired_gains3.py) uses the same 5,000 draws for each program and the external control, then omits each group in turn while holding all fits fixed.

## Inspect differences

The comparison defaults to an absolute tolerance of $10^{-7}$. Add `--report` to keep the per-table results, including failed comparisons. Give each report a new filename. The checker reports numeric values only for public aggregate columns. It records up to 200 differences per category per table, and always counts the full set.

```bash
python -B verify.py --work ../complete-run --scope full --report ../strict.json
python -B verify.py --work ../complete-run --scope full --fp32-diagnostics --report ../fp32.json
```

Run the commands separately. The first exits with an error if any table fails. A strict failure warrants inspection even if the second command succeeds. The optional diagnostic mode records a distinct `diagnostic` status and sets `strict_at_requested_tolerance` to false if it recognizes any of these differences.

| Fields | Conditions for separate reporting |
|---|---|
| Gate response error E, target response and their interval endpoints in `gate` and `gate_differences` | Absolute difference at most $10^{-6}$ and identical values at the two-decimal display precision. |
| Maximum cached versus native score deviation `delta` in `neutral_decisions` | Both maxima satisfy the original [native check](../experiments/controls/neutral5.py) of less than 0.005, with 32 checked rows and zero changed decisions each. The two maxima must differ by at most $10^{-5}$. |

These reporting rules were added after a clean replay revealed small differences in continuous FP32 diagnostics. They were not used for model selection. They never apply to accuracy, F1, class counts, label changes or a missing table. The default check is unchanged. The compact scorer handles S3 separately as described in the [table index](results.md).

## Resuming and investigating differences

Each workspace contains copies of the executable modules, source and protocol digests, input links, step receipts under `steps/` and logs under `logs/`. The wrapper rechecks the selected input digests on each invocation. A completed stage requires its receipt and matching log. To extend a completed run, place the additional files in the same asset root and request a larger profile with the same `--work`. Avoid changing working inputs or deleting intermediate files. Receipt checks alone cannot detect all possible output corruption.

If a stage fails, inspect its log before reissuing the same command. Several stages validate and reuse partial artifacts. If an incomplete or different artifact is rejected, preserve the failed directory and use a fresh sibling. Do not disable assertions, change a digest to force acceptance or copy archived reference predictions into a new run.

A numerical difference may reflect preprocessing, precision, device kernels, thread count, a different data revision or a genuine implementation error. Start with the input digests, counts, zero-overlap checks and label order. Then compare the confusion matrices and response channels. Timings are machine dependent. No wall-clock test is part of the reference headline check.

Keep a private copy of the commit identifier, effective package versions, input digests, work directory and logs. A local run contains derived representations, model parameters, identifiers and possibly raw text. Do not publish that directory.
