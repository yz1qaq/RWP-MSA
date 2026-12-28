"""Extend a completed native replay without changing its code, checkpoints or caches."""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "native"
STEPS = [
    ("fit", "programs.py"),
    ("heldout", "grid.py", "full", "gray", "noimage"),
    ("paired", "contrasts.py", "full"),
    ("precision", "precision_vl.py"),
    ("bridge", "capture.py", "bridge"),
    ("earlier-fit", "earlier.py", "fit"),
    ("earlier-eval", "earlier.py", "forward"),
    ("folds-fit", "oof_fit.py"),
    ("folds-test", "oof_test.py"),
]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_base(src):
    spec = importlib.util.spec_from_file_location("native_driver", NATIVE / "replay.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    cfg = driver.configuration("native")
    receipt = json.loads((src / "run.json").read_text())
    if receipt["profile"] != "native" or cfg != receipt["config"]:
        raise ValueError(
            "Use the ASSETS, VL_MODEL and VL_PYTHON from the base native run."
        )
    for relative in [
        "code/fit.py",
        "code/mathops.py",
        "code/native.py",
        "code/data.py",
        "protocol/inputs.json",
    ]:
        if (
            not sha(src / relative)
            == receipt["files"][relative]
            == sha(NATIVE / relative)
        ):
            raise ValueError(f"Native inputs changed: {relative}")
    for name in [
        "done/grid",
        "done/primary",
        "data/index.npz",
        "caches/vl.npz",
        "caches/actual/joint/original.npz",
    ]:
        if not (src / name).is_file():
            raise ValueError(f"Complete native/replay.py native first: missing {name}")
    driver.check_inputs("native", cfg)
    return cfg


def stage(src, work, cfg, resume):
    if not work.is_absolute() or work.is_symlink() or not work.parent.is_dir():
        raise ValueError("Use a new absolute directory with an existing parent.")
    for other in (HERE.parent, src, Path(cfg["ASSETS"]), Path(cfg["VL_MODEL"])):
        if work.resolve().is_relative_to(
            other.resolve()
        ) or other.resolve().is_relative_to(work.resolve()):
            raise ValueError(
                "Keep the sharing output separate from the inputs, native run and repository."
            )
    files = [
        *sorted((HERE / "code").glob("*.py")),
        HERE / "replay.py",
        HERE / "audit.py",
    ]
    manifest = dict(
        native_run=str(src),
        base=sha(src / "run.json"),
        index=sha(src / "data/index.npz"),
        config=cfg,
        sources={str(p.relative_to(HERE)): sha(p) for p in files},
    )
    receipt = work / "run.json"
    if resume:
        if json.loads(receipt.read_text()) != manifest:
            raise ValueError("Code or configuration changed. Use a fresh --out.")
    else:
        work.mkdir(mode=0o700)
        for name in ["logs", "private", "derived", "results", "temp", "done"]:
            (work / name).mkdir()
        receipt.write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--native-run", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--plan", action="store_true", help="print stages without checking assets"
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--through", choices=[s[0] for s in STEPS])
    args = ap.parse_args()
    if args.plan:
        for name, *rest in STEPS:
            print(name, *rest)
        return
    if not args.native_run or not args.out:
        ap.error("Supply both --native-run and --out.")
    os.umask(0o077)
    src = args.native_run.resolve(strict=True)
    work = args.out
    cfg = check_base(src)
    stage(src, work, cfg, args.resume)
    env = dict(os.environ, **cfg)
    for key in ("PYTHONOPTIMIZE", "LOCAL_CHECK", "PYTHONHOME"):
        env.pop(key, None)
    env.update(
        ROOT=str(work),
        PYTHONPATH=str(NATIVE / "code"),
        PYTHONNOUSERSITE="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TMPDIR=str(work / "temp"),
    )
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    for name, script, *argv in STEPS:
        flag = work / "done" / name
        if not flag.is_file():
            # Interpreter wrappers may set their own PYTHONPATH.
            bootstrap = (
                "import runpy,sys;sys.path[:0]=sys.argv[1:3]; del sys.argv[:3];"
                "runpy.run_path(sys.argv[0], run_name='__main__')"
            )
            cmd = [
                cfg["VL_PYTHON"],
                "-u",
                "-B",
                "-c",
                bootstrap,
                str(HERE / "code"),
                str(NATIVE / "code"),
                str(HERE / "code" / script),
                *argv,
            ]
            log = work / "logs" / f"{name}-{time.time_ns()}.log"
            print("Running", name, flush=True)
            start = time.monotonic()
            with log.open("xb") as stream:
                rc = subprocess.run(
                    cmd, cwd=src, env=env, stdout=stream, stderr=subprocess.STDOUT
                ).returncode
            if rc:
                raise RuntimeError(f"{name} failed ({rc}). See {log}.")
            flag.write_text(
                json.dumps(dict(log=log.name, seconds=time.monotonic() - start)) + "\n"
            )
        else:
            print("Complete", name)
        if args.through == name:
            return
    subprocess.run(
        [sys.executable, "-B", str(HERE / "audit.py"), "--run", str(work)], check=True
    )


if __name__ == "__main__":
    main()
