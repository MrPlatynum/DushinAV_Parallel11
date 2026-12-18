#!/usr/bin/env python3
"""
Замеры частей 2–4; сырые результаты — report/raw/*.json, графики и таблицы строит analyze.py.

python scripts/benchmark.py              # всё (около 5 минут)
python scripts/benchmark.py ring         # сдвиг по кольцу: Send_init/Recv_init, Isend/Irecv, Sendrecv_replace
python scripts/benchmark.py overlap      # перекрытие вычислений и обмена
python scripts/benchmark.py strong       # метод сопряжённых градиентов, пять способов суммирования
"""

import os

# Иначе numpy.dot сам использовал бы несколько ядер и исказил сравнение по числу процессов (лекция 12).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "report" / "raw"

RING_PROCS = [2, 4, 8, 12, 16]
OVERLAP_PROCS = [2, 4, 8]
CG_PROCS = [1, 4, 9, 16]
# (N, M): малые системы ЛР6 (обмены — заметная доля времени), средняя и большая.
SETS = {
    "S": (500, 2000),
    "QS": (1000, 1000),
    "C": (1000, 50_000),
    "Q": (10_000, 10_000),
}
ITERS = {"S": 20, "QS": 20, "C": 5, "Q": 5}
REPEATS = {"S": 30, "QS": 30, "C": 5, "Q": 5}
# Время малых задач от запуска к запуску гуляет сильнее, чем внутри запуска: их запускаем пять раз.
LAUNCHES = {"S": 5, "QS": 5, "C": 1, "Q": 1}
METHODS = ("sendrecv", "isend", "persistent", "direct", "allreduce")


def mpiexec(p, script, *args):
    exe = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
    if exe is None:
        sys.exit(
            "mpiexec не найден: добавьте MPI в PATH или задайте переменную MPIEXEC"
        )
    cmd = [exe, "-n", str(p), sys.executable, str(ROOT / "scripts" / script)]
    out = subprocess.run(
        cmd + [str(a) for a in args], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


def ring():
    rows = []
    for p in RING_PROCS:
        r = mpiexec(p, "ring_bench.py")
        rows.append(r)
        print(
            f"ring p={p}: n=1: "
            + ", ".join(
                f"{m} {1e6 * r[m][0]:.1f}"
                for m in ("persistent", "isend", "sendrecv_replace")
            )
            + " us; n=1e6: "
            + ", ".join(
                f"{m} {1e3 * r[m][-1]:.2f}"
                for m in ("persistent", "isend", "sendrecv_replace")
            )
            + " ms",
            flush=True,
        )
    return rows


def overlap():
    rows = []
    for p in OVERLAP_PROCS:
        r = mpiexec(p, "overlap_bench.py")
        rows.append(r)
        print(
            f"overlap p={p}: hidden share "
            + ", ".join(f"{h:.2f}" for h in r["hidden"]["overlap"]),
            flush=True,
        )
    return rows


def strong():
    rows = []
    for name, (N, M) in SETS.items():
        for p in CG_PROCS:
            runs = [
                mpiexec(p, "worker.py", M, N, ITERS[name], REPEATS[name])
                for _ in range(LAUNCHES[name])
            ]
            row = runs[0]
            row["set"] = name
            row["launches"] = len(runs)
            for m in METHODS:
                for field in (
                    "iteration_mean",
                    "iteration_median",
                    "iteration_std",
                    "comm_iteration",
                ):
                    row[m][field] = sum(r[m][field] for r in runs) / len(runs)
            row["max_diff_rings"] = max(r["max_diff_rings"] for r in runs)
            rows.append(row)
            print(
                f"strong {name} {M}x{N} p={p}: "
                + ", ".join(
                    f"{m} {1e3 * row[m]['iteration_median']:.3f}" for m in METHODS
                )
                + f" ms/it (ring diff {row['max_diff_rings']:.1e})",
                flush=True,
            )
    return rows


EXPERIMENTS = {"ring": ring, "overlap": overlap, "strong": strong}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name in sys.argv[1:] or EXPERIMENTS:
        rows = EXPERIMENTS[name]()
        with open(RAW / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
    print(f"Saved to {RAW} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
