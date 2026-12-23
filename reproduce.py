"""Rebuild model results in a workspace outside this checkout. See docs/experiments.md."""

from pathlib import Path
import argparse
import os
import subprocess
import sys
import time
from workspace import (
    BLOCKS,
    SOURCE,
    initialize,
    namespace,
    validate,
    read,
    write,
    lock,
    sha,
)

ZH = "chinese-roberta-wwm-ext"
EN = "bert-base-uncased"
RAW = ["wavlm", "dino"]
MAIN = ["sims2", "meld", "crema"]
PROFILES = tuple(
    "sims2 meld crema mosei mvsa illustrations folds abstract text text-tuned compact disjoint interpretability budgets timing controls trained qwen rollback full".split()
)


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.root = args.work.expanduser().resolve()
        self.plan = args.plan
        self.tasks = []
        self.inputs = set()
        self.decoder_python = args.decoder_python or sys.executable

    def add(self, block, script, *options):
        if (block, script, tuple(options)) not in self.tasks:
            self.tasks.append((block, script, tuple(options)))

    def prepare_sims2(self):
        self.inputs.update([ZH, "sims.pkl", "sims2"])
        self.add("text", "prepare_text", "sims")
        self.add("encoder", "datasets_r2", "sims")
        self.add("encoder", "sims2")

    def original(self, key):
        if key == "sims2":
            self.prepare_sims2()
        elif key == "meld":
            self.inputs.update([EN, "meld", "csv", *RAW])
            self.add("encoder", "meld", "run")
        elif key == "crema":
            self.inputs.update([EN, "git", "catalog", "crema", *RAW])
            self.add("matched", "crema", "audit", "embed", "split")
        elif key == "mosei":
            self.inputs.update(["mosei.pkl", EN])
            self.add("mosei", "prepare")
            self.add("mosei", "prepare", "--final")
            self.add("encoder", "datasets_r2", "mosei")
            self.add("encoder", "encoding", "open", "mosei")
            self.add("encoder", "program_edit", "open", "mosei3:standard")
            self.add("encoder", "addresses", "open", "primary", "mosei3:standard")
            return
        else:
            raise ValueError(key)
        if key != "crema":
            self.add("encoder", "fit_encoder", key, "standard")

    def matched(self, key):
        self.add("matched", "matched3", key)
        self.add("matched", "stats3", key)
        if key in ("crema", "sims2"):
            for version in ("dedicated_ridge", "dedicated_initial"):
                self.add("matched", "shuffles3", key, version)
        if key.startswith(("crema", "sims2")):
            self.add("matched", "human3", key)
        if key == "crema":
            self.add("matched", "primary3")
        self.add("withdrawal", "decision4", key)

    def source(self, task):
        ds, policy = task.split("_")
        if task != "sims2_group5":
            self.add("encoder", "fit_encoder", ds, policy)
        self.add("withdrawal", "source4", task)
        self.add("withdrawal", "source_stats4", task)

    def compact(self):
        self.inputs.update(["sst5", "sims.pkl", "mosi.pkl", EN, ZH])
        for ds in ("sst", "mosi", "sims"):
            self.add("text", "prepare_text", ds)
        for lang in ("en", "zh"):
            self.add("text", "compact", lang)

    def core(self):
        self.schedule("abstract")
        self.source("sims2_new5")
        self.source("meld_group5")
        self.add("controls", "matched5")

    def experiments(self):
        self.core()
        self.inputs.update(["electra", "distil"])
        for key in (
            "meld_distil",
            "meld_electra",
            "crema_distil",
            "crema_electra",
            "crema_transfer",
        ):
            self.matched(key)
        self.add("matched", "human3", "sims2_new5")
        self.add("matched", "balance3")
        self.add("matched", "paired_gains3")
        self.add("controls", "geometry5")
        self.add("controls", "residual5")
        self.add("controls", "ratings5")
        self.add("controls", "ratings_replay5")

    def operations(self):
        self.experiments()
        self.add("matched", "quality3")
        self.add("matched", "mechanism3", *MAIN)
        self.add("matched", "mech_stats3", *MAIN)
        for key in ("sims2", "meld"):
            self.add("encoder", "search_pairs", key + "/original", key + "/ridge")
            self.add(
                "encoder", "matched_pairs", *(key + "/adj" + str(i) for i in range(10))
            )
        keys = MAIN + [
            "meld_distil",
            "meld_electra",
            "crema_distil",
            "crema_electra",
            "crema_transfer",
        ]
        self.add("matched", "enum3", *keys)
        self.add("matched", "enum_stats3", *keys)
        self.add(
            "matched",
            "fault3",
            "crema",
            "crema_quality",
            "sims2",
            "meld",
            "meld_quality",
        )
        self.add("matched", "repair_contrasts3", *MAIN)
        self.add("matched", "native_audit3", *keys)
        self.add("withdrawal", "alert4")
        for key in MAIN:
            for step in ("budget4", "budget_stats4", "gate4", "protection4"):
                self.add("withdrawal", step, key)

    def prepare_controls(self):
        self.core()
        self.original("mosei")
        self.add("controls", "prepare5")
        self.add("controls", "folds5")
        for ds in ("sims2", "mosei", "meld"):
            self.add("controls", "program5", ds)
        self.add("controls", "prompts5")

    def supervised(self, with_decoder=False):
        self.prepare_controls()
        for ds in ("sims2", "mosei", "meld"):
            for step in ("neural5", "score_neural5", "metrics5"):
                self.add("controls", step, ds)
        for ds in ("sims2", "meld"):
            self.add("controls", "lora_folds5", ds)
            if ds == "sims2" and not with_decoder:
                self.add("controls", "fold_metrics5", ds, "--without-qwen")
            else:
                self.add("controls", "fold_metrics5", ds)

    def decoder(self):
        self.inputs.add("Qwen3-8B")
        self.prepare_controls()
        for s in (
            "qwen_cache5",
            "qwen_ids5",
            "qwen_program5",
            "qwen_diagnostics5",
            "qwen_round5",
            "tie5",
            "qwen_folds5",
        ):
            self.add("controls", s)
        self.add("controls", "fold_metrics5", "sims2", "decoder")
        for s in (
            "qwen_centering5",
            "qwen_replay5",
            "qwen_english5",
            "centering_stats5",
            "qwen_readout5",
        ):
            self.add("controls", s)

    def off_task(self):
        self.decoder()
        self.supervised(with_decoder=True)
        self.inputs.update(("preserve_en.parquet", "preserve_zh.parquet"))
        self.add("text", "fetch_preserve")
        for s in (
            "inputs6",
            "task6",
            "offtask6",
            "reuse6",
            "analyze6",
            "expanded6",
            "attribution6",
            "audit6",
        ):
            self.add("decoder", s)

    def schedule(self, profile):
        if profile in ("sims2", "meld", "crema", "mosei"):
            self.original(profile)
            if profile != "mosei":
                self.matched(profile)
        elif profile == "illustrations":
            self.prepare_sims2()
            self.add("encoder", "encoding", "open", "sims2")
            self.add("encoder", "program_edit", "open", "sims23:standard")
            self.add("encoder", "addresses", "open", "discover", "sims23:standard")
        elif profile == "mvsa":
            self.inputs.update([EN, "dino", "mvsam"])
            self.add("encoder", "mvsa")
            self.add("encoder", "encoding", "confirm", "mvsam")
            self.add("encoder", "program_edit", "confirm", "mvsam3:standard")
            self.add("encoder", "addresses", "confirm", "primary", "mvsam3:standard")
            self.add("encoder", "reassign_r2", "confirm", "mvsam3:standard")
        elif profile == "folds":
            self.original("sims2")
            self.source("sims2_group5")
        elif profile == "abstract":
            for key in MAIN:
                self.schedule(key)
            self.source("sims2_group5")
        elif profile == "text":
            self.compact()
        elif profile == "text-tuned":
            self.compact()
            for mode in ("ft", "lora"):
                self.add("text", "supervised_control", mode)
                self.add("text", "supervised_control", mode, "--final")
        elif profile == "compact":
            self.compact()
            self.original("mosei")
            self.add("mosei", "compact_mosei")
            self.add("controls", "legacy5")
            self.add("controls", "neutral5")
        elif profile == "disjoint":
            self.core()
        elif profile == "interpretability":
            self.experiments()
        elif profile == "budgets":
            self.operations()
        elif profile == "timing":
            self.schedule("abstract")
            self.add("matched", "build3", "sims2", "meld")
            self.add("matched", "build3", "crema")
            self.add("matched", "bench_inputs", "crema", "meld")
            self.add("matched", "latency3", "sims2", "crema", "meld")
        elif profile == "controls":
            self.prepare_controls()
        elif profile == "trained":
            self.supervised()
        elif profile == "qwen":
            self.decoder()
        elif profile == "rollback":
            self.off_task()
        elif profile == "full":
            for part in (
                "compact",
                "budgets",
                "timing",
                "text-tuned",
                "rollback",
                "illustrations",
            ):
                self.schedule(part)
            self.add("controls", "audit5")
            self.add("controls", "checkpoint_replay5")
        else:
            raise ValueError(profile)

    def cmd(self, block, script, options):
        decoder = block == "decoder" or script.startswith("qwen")
        exe = self.decoder_python if decoder else sys.executable
        if script == "fetch_preserve":
            exe = os.environ.get("ARROW_PYTHON", sys.executable)
        return [exe, "-uB", str(self.root / BLOCKS[block] / (script + ".py")), *options]

    @staticmethod
    def threads(block, script, options):
        # A timed rebuild checks the fitted coefficients bit for bit. Match the
        # original solve in fit_encoder for v2/MELD and in matched3 for CREMA-D.
        if script == "build3":
            return 1 if options == ("crema",) else 2
        return 2 if block in ("encoder", "text", "mosei", "extra") else 1

    def execute(self, block, script, options):
        task = "-".join((block, script, *options)).replace("/", "_")
        root = self.root
        done = root / "steps" / (task + ".json")
        if done.exists():
            receipt = read(done)
            log = root / "logs" / (task + ".log")
            if (
                receipt.get("step") != task
                or not log.is_file()
                or sha(log) != receipt.get("log_sha256")
            ):
                raise ValueError(
                    f"Invalid completion record or log for {task}. Use a fresh run directory."
                )
            print("Already complete", task, flush=True)
            return
        base = root / "base"
        ctrl = root / "controls"
        if script == "qwen_diagnostics5":
            paths = [
                ctrl / p
                for p in (
                    "code/qwen_program5.py",
                    "tables/qwen_decisions.csv",
                    "tables/qwen_reload.csv",
                    "tables/qwen_responses.csv",
                    "patches/qwen/locked.json",
                    "patches/qwen/coeff.npz",
                )
            ]
            lock(ctrl, "precision", paths)
        elif script == "residual5":
            lock(
                ctrl,
                "residual",
                [
                    ctrl / "code/geometry5.py",
                    *sorted((ctrl / "tables").glob("*/geometry.csv")),
                ],
            )
        elif script == "inputs6":
            # Bind this run's outputs. A historical manifest cannot authenticate a fresh solve.
            paths = [
                p
                for name in ("code", "cache", "tables", "patches", "outputs", "checks")
                for p in (ctrl / name).rglob("*")
                if p.is_file()
            ]
            (root / "decoder/arrays").mkdir(exist_ok=True)
            digest = ctrl / "SHA256SUMS"
            if not digest.exists():
                with digest.open("x") as f:
                    for p in sorted(paths):
                        f.write(sha(p) + "  " + p.relative_to(ctrl).as_posix() + "\n")

        paths = [
            str(root / BLOCKS[b])
            for b in ["decoder", "controls", "withdrawal", "matched", "encoder", "text"]
        ]
        env = os.environ.copy()
        env.setdefault("ARROW_PYTHON", sys.executable)
        if env.get("PYTHONPATH"):
            paths += env["PYTHONPATH"].split(os.pathsep)
        env.update(
            B=str(base),
            WSP_ROOT=str(base),
            WSP_EN=str(self.assets / EN),
            WSP_ZH=str(self.assets / ZH),
            R=str(root / "matched"),
            Z=str(root / "withdrawal"),
            F=str(root / "controls"),
            R6=str(root / "decoder"),
            QWEN_ROOT=str(self.assets / "Qwen3-8B"),
            HF_HOME=str(base / "cache/hf"),
            TORCH_HOME=str(base / "cache/torch"),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONNOUSERSITE="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            TMPDIR=str(base / "tmp"),
            PYTHONPATH=os.pathsep.join(paths),
        )
        threads = str(self.threads(block, script, options))
        for v in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[v] = threads
        cwd = base if block in ("text", "mosei", "extra") else base / "classic"
        cmd = self.cmd(block, script, options)
        start = time.monotonic()
        print("Running", task, flush=True)
        log = root / "logs" / (task + ".log")
        with log.open("a") as f:
            code = subprocess.call(
                cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT
            )
        if code:
            print(log.read_text(errors="replace")[-1800:], file=sys.stderr)
            raise SystemExit(f"{task} exited with {code}. Inspect {log}")
        elapsed = round(time.monotonic() - start, 3)
        write(done, {"step": task, "elapsed_seconds": elapsed, "log_sha256": sha(log)})
        print("Done", task, elapsed, "s", flush=True)

    def run(self):
        self.schedule(self.args.profile)
        if self.plan:
            print("Required input groups:", *sorted(self.inputs))
            for i, (b, s, v) in enumerate(self.tasks):
                print(i + 1, b, s, *v)
            return
        if not __debug__:
            raise RuntimeError("Use Python without -O")
        fresh = not (self.root / "workspace.json").exists()
        if fresh:
            if self.args.assets is None:
                raise SystemExit("Supply --assets and --work for the first run.")
            self.assets = self.args.assets.expanduser().resolve()
            if self.root.exists():
                raise FileExistsError(
                    "Choose an unused --work path outside the repository and asset tree"
                )
        else:
            self.assets = namespace(self.root)
            if (
                self.args.assets
                and self.assets != self.args.assets.expanduser().resolve()
            ):
                raise SystemExit("Choose the original asset root or start a new run.")
        print("Checking input digests", *sorted(self.inputs), flush=True)
        validate(self.assets, self.inputs)
        if fresh:
            initialize(self.root, self.assets)
        for args in self.tasks:
            self.execute(*args)
        print("Completed", self.args.profile, self.root, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profile",
        choices=PROFILES,
    )
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--work", type=Path, default=SOURCE.parent / "rwp-run")
    parser.add_argument(
        "--plan", action="store_true", help="Print inputs and order with no writes"
    )
    parser.add_argument("--decoder-python", help="Interpreter with Transformers 4.51.3")
    args = parser.parse_args()
    os.umask(0o077)
    Pipeline(args).run()


if __name__ == "__main__":
    main()
