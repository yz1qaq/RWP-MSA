"""Optional three-GPU execution of the native profile. All measurements use the serial kernels.

Each worker sees one visible GPU. Batches are assigned intact, in exactly the order
used by replay.py. Parallel jobs fill separate caches inside a single private work
directory. Only the serial replay driver issues completion records.
"""

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import replay

GRID = (
    "random64",
    "distinct16",
    "joint16",
    "distinct256",
    "joint256",
    "random16",
    "random256",
)
DRIVER = Path(__file__).with_name("replay.py").resolve()
PRIME = """from pathlib import Path
import sys
sys.path.insert(0, 'code')
import torch
from forward import forward, Runner
with torch.inference_mode():
    root=Path('caches/actual/joint')
    root.mkdir(parents=True,exist_ok=True)
    forward(Runner(observe=False),'joint','original',root)
"""


def devices(value):
    cards = value.split(",")
    if (
        len(set(cards)) != 3
        or len(cards) != 3
        or not all(re.fullmatch(r"0|[1-9][0-9]*", k) for k in cards)
    ):
        raise ValueError(
            "Set CUDA_VISIBLE_DEVICES to exactly three distinct device numbers"
        )
    return cards


def capture(lane):
    common = ["--workers", "3", "--shard", str(lane)]
    return [
        [
            "code/native.py",
            "--mode",
            "joint",
            "gray",
            "noimage",
            *common,
            *(["--params"] if lane == 0 else []),
        ],
        [
            "code/native.py",
            "--mode",
            "rewrite-joint",
            "rewrite-gray",
            "rewrite-noimage",
            "--split",
            "test",
            *common,
        ],
    ]


def wave(calls):
    # On error, let the other lanes close their outputs before exposing the failure.
    with ThreadPoolExecutor(max_workers=3) as pool:
        running = [pool.submit(fn, *args) for fn, *args in calls]
        for handle in running:
            handle.result()


def main():
    if sys.version_info < (3, 10) or not __debug__:
        raise ValueError("Use Python 3.10+ with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    cards = devices(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    work = args.work
    cfg = replay.configuration("native")
    vl = cfg["VL_PYTHON"]

    def driver(lane, through=None, resume=True):
        cmd = [vl, "-u", "-B", str(DRIVER), "native", "--work", str(work)]
        if through:
            cmd.extend(["--through", through])
        if resume:
            cmd.append("--resume")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=cards[lane])
        subprocess.run(cmd, env=env, check=True)

    driver(0, "index", args.resume)
    # Check the staged source files and the entire serial plan before starting workers.
    replay.stage(work, "native", cfg, replay.NATIVE, True)
    env = dict(os.environ, **cfg)
    for key in ("PYTHONPATH", "PYTHONOPTIMIZE", "LOCAL_CHECK"):
        env.pop(key, None)
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TMPDIR=str(work / "temp"),
    )

    def worker(lane, tag, commands):
        for pos, cmd in enumerate(commands):
            logfile = (
                work / "logs" / f"parallel-{tag}-{lane}-{pos}-{time.time_ns()}.log"
            )
            print("Preparing", tag, lane, logfile.name, flush=True)
            with logfile.open("xb") as out:
                result = subprocess.run(
                    [vl, "-u", "-B", *cmd],
                    env=dict(env, CUDA_VISIBLE_DEVICES=cards[lane]),
                    cwd=work,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if result.returncode:
                raise RuntimeError(f"Worker failed. See {logfile}")
            print("Prepared", tag, lane, pos, flush=True)

    def done(k):
        return (work / "done" / k).is_file()

    if not done("reword"):
        wave([(worker, i, "inputs", capture(i)) for i in range(3)])
    driver(0, "diagnostic2")
    if not done("primary"):
        if not (work / "caches/actual/joint/original.npz").is_file():
            worker(0, "baseline", [["-c", PRIME]])
        wave(
            [
                (
                    worker,
                    0,
                    "gray",
                    [["code/series.py", "--references", "gray", "--controls"]],
                ),
                (
                    worker,
                    1,
                    "noimage",
                    [["code/series.py", "--references", "noimage", "--controls"]],
                ),
                (
                    worker,
                    2,
                    "question",
                    [
                        [
                            "code/series.py",
                            "--references",
                            "gray",
                            "noimage",
                            "--mode",
                            "rewrite-joint",
                        ]
                    ],
                ),
            ]
        )
    if not done("grid"):
        # Extra arms are disjoint from the primary conditions used by lane 2.
        wave(
            [
                (
                    worker,
                    0,
                    "extra-gray",
                    [["code/forward.py", "--reference", "gray", "--arms", *GRID]],
                ),
                (
                    worker,
                    1,
                    "extra-noimage",
                    [["code/forward.py", "--reference", "noimage", "--arms", *GRID]],
                ),
                (driver, 2, "image-votes"),
            ]
        )
    driver(0)


if __name__ == "__main__":
    main()
