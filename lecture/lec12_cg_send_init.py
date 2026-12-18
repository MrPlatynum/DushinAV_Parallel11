"""
Фрагмент примера 12.2 лекции 12 (сумма A x по строке тора на Send_init/Recv_init) на торе 2x2 с известными данными:
mpiexec -n 4 python lecture/lec12_cg_send_init.py
Буфер Send_init заранее заполнен меткой -1000 (в лекции — empty, там был бы мусор). Строка Ax_part_temp = dot(...)
создаёт новый массив, а Send_init отправляет старый: сумма получается -998 вместо 6. Исправленные опечатки лекции:
MPI.Requests() -> MPI.Request(), Ax_part_temp.recv -> Ax_part_temp_recv.
"""

from mpi4py import MPI
from numpy import empty, float64, dot, ones, arange, full

comm = MPI.COMM_WORLD
num_row = num_col = 2
comm_cart = comm.Create_cart(dims=(num_row, num_col), periods=(True, True), reorder=True)
rank_cart = comm_cart.Get_rank()
neighbour_left, neighbour_right = comm_cart.Shift(direction=1, disp=1)
M_part, N_part = 3, 2
A_part = full((M_part, N_part), float(rank_cart + 1))
x_part = ones(N_part)

Ax_part_temp = empty(M_part, dtype=float64)
Ax_part_temp_recv = empty(M_part, dtype=float64)
Ax_part_temp[:] = -1000.0
requests = [MPI.Request() for i in range(2)]
requests[0] = comm_cart.Send_init([Ax_part_temp, M_part, MPI.DOUBLE], dest=neighbour_right, tag=0)
requests[1] = comm_cart.Recv_init([Ax_part_temp_recv, M_part, MPI.DOUBLE], source=neighbour_left, tag=MPI.ANY_TAG)

Ax_part_temp = dot(A_part, x_part)
Ax_part = Ax_part_temp.copy()
for n in range(num_col - 1):
    MPI.Prequest.Startall([requests[0], requests[1]])
    MPI.Request.Waitall([requests[0], requests[1]], statuses=None)
    Ax_part_temp[:] = Ax_part_temp_recv
    Ax_part = Ax_part + Ax_part_temp
row_sum = comm_cart.Sub([False, True]).allreduce(dot(A_part, x_part), op=MPI.SUM)
print(rank_cart, 'lecture:', Ax_part, 'correct:', row_sum)
for r in requests:
    MPI.Request.Free(r)
