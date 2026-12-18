#!/usr/bin/env python3
"""
Часть 2, п. 3: время одного сдвига по кольцу — Send_init/Recv_init + Startall, Isend/Irecv, Sendrecv_replace
(запускается из benchmark.py):  mpiexec -n P python scripts/ring_bench.py
Результат — одна строка JSON: для каждой длины массива медиана времени сдвига (максимум по процессам).
После замеров проверяется, что у каждого процесса массив процесса (rank - число сдвигов) mod p.
"""

import json
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ring_persistent import METHODS, Shift, initial  # noqa: E402

COMM = MPI.COMM_WORLD
SIZES = [1, 10, 100, 1000, 10_000, 100_000, 1_000_000]
SHIFTS = 10
WARMUP = 3
TARGET_SECONDS = 0.4


def one_sample(shift):
    COMM.Barrier()
    t0 = MPI.Wtime()
    for _ in range(SHIFTS):
        shift()
    return COMM.allreduce(MPI.Wtime() - t0, op=MPI.MAX) / SHIFTS


def main():
    rank, p = COMM.Get_rank(), COMM.Get_size()
    result = {"p": p, "n": SIZES, "shifts": SHIFTS}
    times = {m: [] for m in METHODS}
    for n in SIZES:
        shifts = {m: Shift(COMM, m, initial(rank, (n,))) for m in METHODS}
        for shift in shifts.values():
            for _ in range(WARMUP):
                one_sample(shift)
        estimate = max(one_sample(s) for s in shifts.values()) * SHIFTS
        repeats = int(min(1000, max(15, TARGET_SECONDS / max(estimate, 1e-7))))
        samples = {m: [] for m in METHODS}
        # Способы чередуются в одном цикле, чтобы колебания частоты процессора доставались всем поровну.
        for _ in range(repeats):
            for m, shift in shifts.items():
                samples[m].append(one_sample(shift))
        steps = (WARMUP + 1 + repeats) * SHIFTS
        ok = True
        for m, shift in shifts.items():
            ok &= bool(np.array_equal(shift.a, initial((rank - steps) % p, (n,))))
            shift.free()
            times[m].append(float(np.median(samples[m])))
        if not COMM.allreduce(int(ok), op=MPI.MIN):
            if rank == 0:
                print(f"MISMATCH for n = {n}", flush=True)
            raise SystemExit(1)
    result.update(times)
    if rank == 0:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
