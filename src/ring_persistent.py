#!/usr/bin/env python3
"""
Часть 2: многократный сдвиг по кольцу — каждый процесс передаёт свой массив следующему (rank + 1) и
принимает массив предыдущего (rank - 1); после k сдвигов у процесса массив процесса (rank - k) mod p.

  mpiexec -n 4 python src/ring_persistent.py                         # ранг, 10 сдвигов, Send_init/Recv_init
  mpiexec -n 4 python src/ring_persistent.py --shape 3x4             # двумерные массивы
  mpiexec -n 4 python src/ring_persistent.py --method sendrecv_replace
  mpiexec -n 4 python src/ring_persistent.py --rebind                # ошибка из лекции 12: a = a_recv
Способы (--method): persistent — Send_init/Recv_init один раз и Startall/Waitall на каждом сдвиге;
isend — Isend/Irecv заново на каждом сдвиге; sendrecv_replace — как в ЛР6.
"""

import argparse

import numpy as np
from mpi4py import MPI

COMM = MPI.COMM_WORLD
METHODS = ("persistent", "isend", "sendrecv_replace")


def initial(rank, shape):
    return (rank * 1000 + np.arange(int(np.prod(shape)), dtype=np.int32)).reshape(shape)


class Shift:
    """Один сдвиг по кольцу, результат — снова в a (в той же памяти)."""

    def __init__(self, comm, method, a, rebind=False):
        rank, numprocs = comm.Get_rank(), comm.Get_size()
        self.comm = comm
        self.method = method
        self.a = a
        self.a_recv = np.empty_like(a)
        self.dest, self.source = (rank + 1) % numprocs, (rank - 1) % numprocs
        self.rebind = rebind
        self.requests = []
        if method == "persistent":
            self.requests = [
                comm.Send_init([a, a.size, MPI.INT], dest=self.dest, tag=0),
                comm.Recv_init(
                    [self.a_recv, a.size, MPI.INT], source=self.source, tag=0
                ),
            ]

    def __call__(self):
        a, a_recv = self.a, self.a_recv
        if self.method == "sendrecv_replace":
            self.comm.Sendrecv_replace(
                [a, a.size, MPI.INT],
                dest=self.dest,
                sendtag=0,
                source=self.source,
                recvtag=0,
            )
            return
        if self.method == "persistent":
            MPI.Prequest.Startall(self.requests)
        else:
            self.requests = [
                self.comm.Isend([a, a.size, MPI.INT], dest=self.dest, tag=0),
                self.comm.Irecv([a_recv, a.size, MPI.INT], source=self.source, tag=0),
            ]
        MPI.Request.Waitall(self.requests)
        if self.rebind:
            # Как в лекции 12 до исправления: имя a переходит на другой массив, а Send_init по-прежнему
            # отправляет старый; a_recv и self.a меняются местами только как имена.
            self.a, self.a_recv = a_recv, a
        else:
            a[...] = a_recv

    def free(self):
        if self.method == "persistent":
            for request in self.requests:
                request.Free()
        self.requests = []


def parse_shape(text):
    shape = tuple(int(v) for v in text.lower().split("x"))
    if not shape or any(v < 1 for v in shape):
        raise argparse.ArgumentTypeError(
            "форма — положительные числа через x, например 10 или 3x4"
        )
    return shape


def main():
    parser = argparse.ArgumentParser(
        description="Сдвиг по кольцу на отложенных запросах"
    )
    parser.add_argument(
        "--shape", type=parse_shape, default=(1,), help="форма массива: 1, 10, 3x4, ..."
    )
    parser.add_argument("--steps", type=int, default=10, help="число сдвигов")
    parser.add_argument("--method", choices=METHODS, default="persistent")
    parser.add_argument(
        "--rebind",
        action="store_true",
        help="a = a_recv вместо a[:] = a_recv (ошибка, разобранная в лекции 12)",
    )
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("steps должен быть неотрицательным")
    if args.rebind and args.method == "sendrecv_replace":
        parser.error("--rebind имеет смысл только для persistent и isend")

    rank, numprocs = COMM.Get_rank(), COMM.Get_size()
    shift = Shift(COMM, args.method, initial(rank, args.shape), args.rebind)
    COMM.Barrier()
    t0 = MPI.Wtime()
    for _ in range(args.steps):
        shift()
    elapsed = COMM.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
    shift.free()

    result = shift.a
    expected = initial((rank - args.steps) % numprocs, args.shape)
    ok = COMM.allreduce(int(np.array_equal(result, expected)), op=MPI.MIN)
    firsts = COMM.gather(int(result.flat[0]) // 1000, root=0)
    if rank == 0:
        print(
            f"{numprocs} processes, {args.steps} shifts of {'x'.join(map(str, args.shape))} "
            f"int32 arrays, method {args.method}{' (a = a_recv)' if args.rebind else ''}"
        )
        print(f"Rank whose array each process holds now: {firsts}")
        print(
            f"Expected (rank - steps) mod p:            {[(r - args.steps) % numprocs for r in range(numprocs)]}"
        )
        print(f"Check: {'OK' if ok else 'MISMATCH'}; time {1e3 * elapsed:.3f} ms")


if __name__ == "__main__":
    main()
