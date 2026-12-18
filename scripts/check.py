#!/usr/bin/env python3
"""
Проверка всех частей: mpiexec -n P python scripts/check.py [M N]

1. Кольцо Isend/Irecv: каждый получает массив правого соседа (массивы из 1, 10 и 1000 элементов).
2. Сдвиги Send_init/Recv_init, Isend/Irecv, Sendrecv_replace: после k сдвигов у процесса массив
   процесса (rank - k) mod p — для одномерных и двумерных массивов и k = 0 ... 2p + 1.
3. Если P — полный квадрат: метод сопряжённых градиентов со всеми способами суммирования сравнивается
   с numpy; кольцевые способы должны дать побитно одинаковое решение и одно число итераций,
   копии решения в каждом столбце сетки — совпадать (с ранней остановкой и без).
"""

import math
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cg_cart import SUMS, conjugate_gradient_method  # noqa: E402
from mpi_common import (  # noqa: E402
    Grid,
    Layout,
    auxiliary_arrays_determination,
    gather_row_vector,
)
from ring_async import initial as ring_initial  # noqa: E402
from ring_async import neighbours, start_exchange  # noqa: E402
from ring_persistent import METHODS, Shift, initial  # noqa: E402
from synthetic import block  # noqa: E402

COMM = MPI.COMM_WORLD
RANK, P = COMM.Get_rank(), COMM.Get_size()
failures: list[str] = []


def report(name, ok):
    ok = bool(COMM.allreduce(int(bool(ok)), op=MPI.MIN))
    if RANK == 0:
        print(f"{'OK  ' if ok else 'FAIL'} {name}", flush=True)
    if not ok:
        failures.append(name)


def check_part1():
    _, source = neighbours(RANK, P)
    for size in (1, 10, 1000):
        b = np.full(size, 100, dtype=np.int32)
        MPI.Request.Waitall(start_exchange(ring_initial(RANK, size), b, RANK, P))
        report(
            f"part 1: ring Isend/Irecv, {size} elements",
            np.array_equal(b, ring_initial(source, size)),
        )


def check_part2():
    for shape in ((1,), (10,), (3, 4)):
        for method in METHODS:
            ok = True
            for steps in range(2 * P + 2):
                shift = Shift(COMM, method, initial(RANK, shape))
                for _ in range(steps):
                    shift()
                shift.free()
                ok &= np.array_equal(shift.a, initial((RANK - steps) % P, shape))
            report(f"part 2: {method}, shape {shape}, 0..{2 * P + 1} shifts", ok)
    if P >= 3:
        shift = Shift(COMM, "persistent", initial(RANK, (10,)), rebind=True)
        for _ in range(2):
            shift()
        shift.free()
        wrong = not np.array_equal(shift.a, initial((RANK - 2) % P, (10,)))
        report(
            "part 2: a = a_recv with Send_init gives a wrong result (lecture 12 pitfall)",
            wrong,
        )


def replicas_agree(grid, x_part):
    column = grid.comm_col.allgather(x_part.tobytes())
    return all(c == column[0] for c in column)


def check_part3(M, N):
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
    A, b = block(M, N, (0, M), (0, N))
    x_ref = np.linalg.lstsq(A, b, rcond=None)[0]
    for tol in (0.0, 1e-6):
        results = {}
        for method in SUMS:
            x_part, its = conjugate_gradient_method(
                A_part, b_part, x0, N, grid, method, tol=tol
            )
            same_iters = len(set(grid.comm.allgather(its))) == 1
            report(
                f"part 3 (tol={tol}): {method}: same iterations everywhere, equal replicas in columns",
                same_iters and replicas_agree(grid, x_part),
            )
            results[method] = (gather_row_vector(grid, layout, x_part), its)
        owner_ok = True
        if grid.rank == 0:
            ref, ref_its = results["sendrecv"]
            for method in SUMS:
                x, its = results[method]
                if method == "allreduce":
                    owner_ok &= np.allclose(x, ref, rtol=1e-8, atol=1e-10)
                else:
                    owner_ok &= np.array_equal(x, ref) and its == ref_its
            if tol == 0.0:
                owner_ok &= np.linalg.norm(ref - x_ref) / np.linalg.norm(x_ref) < 1e-6
        report(
            f"part 3 (tol={tol}): rings bitwise equal to Sendrecv_replace, allreduce close, match numpy",
            owner_ok,
        )
    grid.free()


def main():
    M, N = (int(v) for v in sys.argv[1:3]) if len(sys.argv) > 2 else (400, 300)
    check_part1()
    check_part2()
    if math.isqrt(P) ** 2 == P:
        check_part3(M, N)
    elif RANK == 0:
        print("part 3 skipped: number of processes is not a perfect square")
    if RANK == 0:
        print(
            "All checks passed" if not failures else f"FAILED: {len(failures)} checks"
        )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
