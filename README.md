# Лабораторная работа № 11

## Применение асинхронных операций в MPI

| Студент | Группа | Дисциплина |
|---|---|---|
| Душин Александр Владимирович | ПИН-м-о-26-1 | Параллельные вычисления |

Обмен по кольцу на `Isend`/`Irecv`/`Waitall`, многократный сдвиг на отложенных запросах
`Send_init`/`Recv_init`/`Startall` и метод сопряжённых градиентов на торе из ЛР6, в котором кольца
`Sendrecv_replace` заменены асинхронными операциями. Отчёт: [report.md](report.md).

## Установка

Windows (MPI ставится в виртуальное окружение пакетом Intel MPI `impi-rt` из `requirements-dev.txt`):

```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
set PATH=%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%
```

В PowerShell последняя строка выглядит так:

```powershell
$env:PATH = "$PWD\.venv\Library\bin;$PWD\.venv\Scripts;$env:PATH"
```

Linux / WSL2:

```bash
sudo apt install openmpi-bin libopenmpi-dev
python3 -m pip install -r requirements.txt -r requirements-dev.txt
```

## Запуск

Команды выполняются из каталога `lab11/`.

### Часть 1: кольцо на Isend/Irecv

```bash
mpiexec -n 4 python src/ring_async.py
mpiexec -n 4 python src/ring_async.py --size 10
mpiexec -n 2 python src/ring_async.py --size 1000000 --work 1000000
mpiexec -n 4 python src/ring_async.py --size 1000000 --modify-before-wait
```

Каждый процесс отправляет массив левому соседу и принимает массив правого; программа печатает, что получил
каждый процесс, и сверяет с ожидаемым (`Ring exchange: OK`). Параметры: `--size` — число элементов (по
умолчанию 1, как в лекции), `--work` — размер массива для вычислений между `Isend`/`Irecv` и `Waitall`
(печатаются времена обмена, вычислений, `Sendrecv` + вычисления и вычислений между `Isend`/`Irecv` и
`Waitall`), `--chunks` — на сколько кусков делить вычисления (между кусками вызывается `Testall`),
`--modify-before-wait` — пример лекции с `a += 10` до завершения отправки и исправленный вариант.

### Часть 2: отложенные запросы

```bash
mpiexec -n 4 python src/ring_persistent.py
mpiexec -n 4 python src/ring_persistent.py --shape 3x4
mpiexec -n 4 python src/ring_persistent.py --method sendrecv_replace
mpiexec -n 4 python src/ring_persistent.py --rebind
```

Каждый процесс `--steps` раз (по умолчанию 10) передаёт свой массив следующему по кольцу; после $k$
сдвигов у процесса должен оказаться массив процесса $(rank - k) \bmod p$ — программа это проверяет.
`--shape` — форма массива (`1`, `10`, `3x4`, ...), `--method` — `persistent` (`Send_init`/`Recv_init` один раз,
`Startall`/`Waitall` на каждом сдвиге), `isend` или `sendrecv_replace`, `--rebind` — ошибка, разобранная в
лекции 12: `a = a_recv` вместо `a[:] = a_recv`.

### Часть 3: метод сопряжённых градиентов

```bash
mpiexec -n 4 python src/cg_cart.py
mpiexec -n 9 python src/cg_cart.py --sums sendrecv
mpiexec -n 16 python src/cg_cart.py --sums direct --tol 1e-8
```

Число процессов — полный квадрат (1, 4, 9, 16, …). По умолчанию — система 1000×500 из ЛР3 (`data/cg`);
программа сверяет ответ с `numpy.linalg.lstsq` и печатает время цикла метода (отдельно — время обменов).
`--sums`: `sendrecv` — кольца `Sendrecv_replace` (ЛР6), `isend` — кольца `Isend`/`Irecv`, `persistent` — кольца
на отложенных запросах (по умолчанию), `direct` — отложенные запросы сразу ко всем процессам строки или
столбца сетки, `allreduce` — `Allreduce`. Остальные параметры — как в ЛР6: `--data-dir`, `--tol`, `--maxiter`,
`--output`.

### Проверка

```bash
mpiexec -n 1 python scripts/check.py
mpiexec -n 3 python scripts/check.py
mpiexec -n 4 python scripts/check.py
mpiexec -n 16 python scripts/check.py 7 5
```

`check.py` проверяет кольцо части 1, сдвиги части 2 всеми способами (одно- и двумерные массивы, от 0 до
$2p + 1$ сдвигов), что `a = a_recv` с отложенными запросами действительно даёт неверный ответ, и — при числе
процессов, равном полному квадрату, — метод сопряжённых градиентов со всеми способами суммирования: кольцевые
дают побитно одинаковое решение и число итераций, совпадают с `numpy`, копии решения в столбцах сетки равны.

### Ошибки листингов

Каталог `lecture/` — листинги задания и фрагмент примера 12.2 лекции 12, на которых воспроизводятся ошибки,
разобранные в отчёте (раздел 6); в начале каждого файла — команда запуска и что она показывает:

```bash
mpiexec -n 4 python lecture/part1_task.py
mpiexec -n 4 python lecture/lec12_cg_send_init.py
```

## Замеры (часть 4)

```bash
python scripts/benchmark.py
python scripts/analyze.py
```

`benchmark.py` (около 5 минут) запускает `mpiexec` с разным числом процессов и пишет сырые результаты в
`report/raw/*.json`; отдельные эксперименты: `ring` (время сдвига тремя способами), `overlap` (перекрытие
вычислений и обмена), `strong` (метод сопряжённых градиентов, пять способов суммирования). `analyze.py` строит
графики `report/*.png` и таблицы `report/*.csv`. Если `mpiexec` нет в `PATH`, путь к нему задаётся переменной
`MPIEXEC`.

## Проверки кода

```bash
flake8 src/ scripts/ --max-line-length=120 && black --check src/ scripts/ && mypy src/ scripts/ --ignore-missing-imports
```
