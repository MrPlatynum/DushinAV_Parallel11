#!/usr/bin/env python3
"""
Часть 1: обмен по кольцу на Isend/Irecv/Waitall (лекция 11).

Каждый процесс отправляет массив левому соседу (rank - 1) и принимает массив от правого (rank + 1);
кольцо замкнуто: процесс 0 отправляет последнему, последний принимает от 0.

  mpiexec -n 4 python src/ring_async.py                 # одно число, как в лекции
  mpiexec -n 4 python src/ring_async.py --size 10       # массивы из 10 элементов
  mpiexec -n 4 python src/ring_async.py --size 10 --work 2000000   # вычисления между Isend/Irecv и Waitall
  mpiexec -n 4 python src/ring_async.py --modify-before-wait       # ошибка из лекции: a += 10 до Wait
"""

import argparse

import numpy as np
from mpi4py import MPI

COMM = MPI.COMM_WORLD


def neighbours(rank, numprocs):
    """(кому отправлять, от кого принимать). Одна формула вместо трёх веток лекции; при 1 процессе — сам себе."""
    return (rank - 1) % numprocs, (rank + 1) % numprocs


def initial(rank, size):
    return rank * 1000 + np.arange(size, dtype=np.int32)


def start_exchange(a, b, rank, numprocs):
    dest, source = neighbours(rank, numprocs)
    return [
        COMM.Isend([a, a.size, MPI.INT], dest=dest, tag=0),
        COMM.Irecv([b, b.size, MPI.INT], source=source, tag=0),
    ]


def work(x, out, chunks=1, requests=None):
    """Вычисления, не трогающие буферы обмена. С requests — между кусками вызывается Testall."""
    for part, res in zip(np.array_split(x, chunks), np.array_split(out, chunks)):
        np.sin(part, out=res)
        if requests is not None:
            MPI.Request.Testall(requests)


class OverlapBench:
    """
    Пять режимов на одних и тех же буферах: только обмен (Isend/Irecv/Waitall), только вычисления,
    Sendrecv и затем вычисления, вычисления между Isend/Irecv и Waitall, то же с Testall между кусками.
    """

    MODES = ("exchange", "work", "blocking", "overlap", "overlap_test")

    def __init__(self, size, work_size, chunks):
        self.rank, self.numprocs = COMM.Get_rank(), COMM.Get_size()
        self.dest, self.source = neighbours(self.rank, self.numprocs)
        self.a = initial(self.rank, size)
        self.b = np.empty(size, dtype=np.int32)
        self.x = np.random.default_rng(self.rank).standard_normal(work_size)
        self.out = np.empty_like(self.x)
        self.chunks = chunks

    def run(self, mode):
        a, b = self.a, self.b
        if mode == "work":
            work(self.x, self.out, self.chunks)
            return
        if mode == "blocking":
            COMM.Sendrecv(
                [a, a.size, MPI.INT],
                dest=self.dest,
                recvbuf=[b, b.size, MPI.INT],
                source=self.source,
            )
            work(self.x, self.out, self.chunks)
            return
        requests = start_exchange(a, b, self.rank, self.numprocs)
        if mode != "exchange":
            work(
                self.x,
                self.out,
                self.chunks,
                requests if mode == "overlap_test" else None,
            )
        MPI.Request.Waitall(requests)

    def one(self, mode):
        COMM.Barrier()
        t0 = MPI.Wtime()
        self.run(mode)
        return COMM.allreduce(MPI.Wtime() - t0, op=MPI.MAX)

    def measure(self, samples=30, warmup_seconds=0.2):
        """Медианы по samples замерам; режимы чередуются, чтобы колебания частоты доставались всем поровну."""
        t_start = MPI.Wtime()
        while COMM.allreduce(MPI.Wtime() - t_start, op=MPI.MIN) < warmup_seconds:
            for mode in self.MODES:
                self.run(mode)
        times = {mode: [] for mode in self.MODES}
        for _ in range(samples):
            for mode in self.MODES:
                times[mode].append(self.one(mode))
        return {mode: float(np.median(t)) for mode, t in times.items()}


def hidden_share(t, mode):
    """Доля скрытого: 0 — время равно сумме обмена и счёта, 1 — равно большему из них."""
    serial = t["exchange"] + t["work"]
    ideal = max(t["exchange"], t["work"])
    return (serial - t[mode]) / (serial - ideal) if serial > ideal else 0.0


def modify_before_wait(size, wait_send_first):
    """Пример лекции: a += 10 после Isend. Без Wait(requests[0]) это изменение ещё не отправленного буфера."""
    rank, numprocs = COMM.Get_rank(), COMM.Get_size()
    a = initial(rank, size)
    b = np.full(size, 100, dtype=np.int32)
    requests = start_exchange(a, b, rank, numprocs)
    if wait_send_first:
        requests[0].Wait()
    a += 10
    MPI.Request.Waitall(requests)
    return b


def main():
    parser = argparse.ArgumentParser(description="Обмен по кольцу на Isend/Irecv")
    parser.add_argument("--size", type=int, default=1, help="число элементов в массиве")
    parser.add_argument(
        "--work",
        type=int,
        default=0,
        help="размер массива для вычислений между Isend/Irecv и Waitall (0 — без вычислений)",
    )
    parser.add_argument(
        "--chunks", type=int, default=100, help="на сколько кусков делить вычисления"
    )
    parser.add_argument(
        "--modify-before-wait",
        action="store_true",
        help="a += 10 до Waitall, как в лекции, и исправленный вариант с Wait(requests[0])",
    )
    args = parser.parse_args()
    if args.size < 1 or args.work < 0 or args.chunks < 1:
        parser.error("нужно size >= 1, work >= 0, chunks >= 1")

    rank, numprocs = COMM.Get_rank(), COMM.Get_size()
    _, source = neighbours(rank, numprocs)
    expected = initial(source, args.size)

    b = np.full(args.size, 100, dtype=np.int32)
    MPI.Request.Waitall(start_exchange(initial(rank, args.size), b, rank, numprocs))
    received = COMM.gather(b, root=0)
    ok = COMM.allreduce(int(np.array_equal(b, expected)), op=MPI.MIN)
    if rank == 0:
        for r, values in enumerate(received):
            shown = values if values.size <= 10 else f"{values[:3]} ... {values[-3:]}"
            print(f"I, process with rank {r}, got {shown}")
        print(f"Ring exchange: {'OK' if ok else 'MISMATCH'}")

    if args.modify_before_wait:
        for wait_send_first in (False, True):
            b = modify_before_wait(args.size, wait_send_first)
            changed = COMM.gather(int(np.count_nonzero(b != expected)), root=0)
            if rank == 0:
                label = (
                    "Wait(requests[0]), a += 10, Waitall"
                    if wait_send_first
                    else "a += 10 before Waitall"
                )
                print(
                    f"{label}: elements received already changed by +10: {changed} of {args.size} per process"
                )

    if args.work:
        t = OverlapBench(args.size, args.work, args.chunks).measure()
        if rank == 0:
            print(f"Isend/Irecv + Waitall only:          {1e3 * t['exchange']:9.3f} ms")
            print(f"Computation only:                    {1e3 * t['work']:9.3f} ms")
            print(f"Sendrecv, then computation:          {1e3 * t['blocking']:9.3f} ms")
            for mode, label in (
                ("overlap", "Isend/Irecv, computation, Waitall:"),
                ("overlap_test", "  ... with Testall between chunks:"),
            ):
                print(
                    f"{label:37s}{1e3 * t[mode]:9.3f} ms  (overlap {hidden_share(t, mode):.2f})"
                )


if __name__ == "__main__":
    main()
