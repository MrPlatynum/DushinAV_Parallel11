#!/usr/bin/env python3
"""
Замер метода сопряжённых градиентов на торе с разными способами суммирования (запускается из benchmark.py):
  mpiexec -n P python scripts/worker.py M N ITERS REPEATS        (P — полный квадрат)
Результат — одна строка JSON. Кольцевые способы должны давать побитно одно решение (max_diff_rings = 0).
"""

import json
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cg_cart import SUMS, conjugate_gradient_method  # noqa: E402
from mpi_common import (  # noqa: E402
    CommTimer,
    Grid,
    Layout,
    auxiliary_arrays_determination,
    gather_row_vector,
)
from synthetic import block  # noqa: E402

COMM = MPI.COMM_WORLD


def timed_all(funcs, repeats, warmup_seconds=0.3):
    """
    funcs: {имя: func() -> (result, comm_time)}. Способы чередуются в одном цикле повторов, чтобы колебания
    частоты процессора доставались всем поровну. Время каждого повтора — максимум по процессам.
    """
    # Решение о конце прогрева — общим allreduce, иначе процессы сделали бы разное число вызовов.
    t_start = MPI.Wtime()
    while True:
        for func in funcs.values():
            func()
        if COMM.allreduce(MPI.Wtime() - t_start, op=MPI.MIN) >= warmup_seconds:
            break
    totals = {name: [] for name in funcs}
    comms = {name: [] for name in funcs}
    results = {}
    for _ in range(repeats):
        for name, func in funcs.items():
            COMM.Barrier()
            t0 = MPI.Wtime()
            results[name], comm_time = func()
            local = np.array([MPI.Wtime() - t0, comm_time])
            worst = np.empty_like(local)
            COMM.Allreduce(local, worst, op=MPI.MAX)
            totals[name].append(worst[0])
            comms[name].append(worst[1])
    stats = {
        name: {
            "total_mean": float(np.mean(totals[name])),
            "total_median": float(np.median(totals[name])),
            "total_std": float(np.std(totals[name])),
            "comm_mean": float(np.mean(comms[name])),
        }
        for name in funcs
    }
    return stats, results


def main():
    M, N, iters, repeats = (int(v) for v in sys.argv[1:5])
    grid = Grid(COMM)
    layout = Layout(grid, M, N)
    rcounts_M, displs_M = auxiliary_arrays_determination(M, grid.num_row)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, grid.num_col)
    i, j = grid.row, grid.col
    A_part, b_part = block(
        M,
        N,
        (displs_M[i], displs_M[i] + rcounts_M[i]),
        (displs_N[j], displs_N[j] + rcounts_N[j]),
    )
    x0 = np.zeros(layout.N_part)
    row = {
        "M": M,
        "N": N,
        "p": COMM.Get_size(),
        "grid": f"{grid.num_row}x{grid.num_col}",
    }

    def make_run(method):
        def run():
            timer = CommTimer()
            out = conjugate_gradient_method(
                A_part, b_part, x0, N, grid, method, maxiter=iters, timer=timer
            )
            return out, timer.total

        return run

    stats, results = timed_all({m: make_run(m) for m in SUMS}, repeats)
    solutions = {}
    for method in SUMS:
        x_part, its = results[method]
        st = stats[method]
        row[method] = {
            "iteration_mean": st["total_mean"] / its,
            "iteration_median": st["total_median"] / its,
            "iteration_std": st["total_std"] / its,
            "comm_iteration": st["comm_mean"] / its,
            "iterations": its,
        }
        solutions[method] = gather_row_vector(grid, layout, x_part)
    if grid.rank == 0:
        ref = solutions["sendrecv"]
        rings = [m for m in SUMS if m != "allreduce"]
        row["max_diff_rings"] = max(
            float(np.max(np.abs(solutions[m] - ref))) for m in rings
        )
        row["max_diff_allreduce"] = float(
            np.linalg.norm(solutions["allreduce"] - ref) / np.linalg.norm(ref)
        )
    # Решения собраны на процессе 0 топологии, печатает процесс 0 COMM_WORLD: при reorder=True это могут
    # быть разные процессы.
    owner = COMM.allreduce(COMM.Get_rank() if grid.rank == 0 else -1, op=MPI.MAX)
    row = COMM.bcast(row if grid.rank == 0 else None, root=owner)
    grid.free()
    if COMM.Get_rank() == 0:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
