#!/usr/bin/env python3
"""
Часть 1, п. 3 и часть 4: перекрываются ли вычисления и обмен (запускается из benchmark.py):
  mpiexec -n P python scripts/overlap_bench.py
Для каждой длины сообщения объём вычислений подбирается так, чтобы они длились столько же, сколько обмен:
тогда при полном перекрытии время уменьшилось бы вдвое. Результат — одна строка JSON.
"""

import json
import sys
from pathlib import Path

from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ring_async import OverlapBench, hidden_share  # noqa: E402

COMM = MPI.COMM_WORLD
SIZES = [1000, 10_000, 100_000, 1_000_000, 4_000_000]
CHUNKS = 50
MIN_WORK = 10_000


def calibrated_work(size):
    """Число элементов для вычислений, которые длятся примерно столько же, сколько обмен size числами."""
    probe = OverlapBench(size, 1_000_000, CHUNKS).measure(samples=5, warmup_seconds=0.1)
    per_element = probe["work"] / 1_000_000
    n = int(probe["exchange"] / per_element)
    return max(MIN_WORK, COMM.bcast(n, root=0))


def main():
    p = COMM.Get_size()
    result = {
        "p": p,
        "sizes": SIZES,
        "work_sizes": [],
        "hidden": {"overlap": [], "overlap_test": []},
    }
    for mode in OverlapBench.MODES:
        result[mode] = []
    for size in SIZES:
        work_size = calibrated_work(size)
        t = OverlapBench(size, work_size, CHUNKS).measure(samples=40)
        result["work_sizes"].append(work_size)
        for mode in OverlapBench.MODES:
            result[mode].append(t[mode])
        for mode in ("overlap", "overlap_test"):
            result["hidden"][mode].append(hidden_share(t, mode))
    if COMM.Get_rank() == 0:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
