#!/usr/bin/env python3
"""Графики и таблицы ЛР11 из report/raw/*.json: python scripts/analyze.py"""

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
RAW = REPORT / "raw"

SHIFT_METHODS = (
    ("persistent", "Send_init/Recv_init + Startall", "tab:red"),
    ("isend", "Isend/Irecv + Waitall", "tab:orange"),
    ("sendrecv_replace", "Sendrecv_replace", "tab:blue"),
)
CG_METHODS = (
    ("sendrecv", "кольцо Sendrecv_replace (ЛР6)", "tab:blue"),
    ("isend", "кольцо Isend/Irecv", "tab:orange"),
    ("persistent", "кольцо Send_init/Recv_init", "tab:red"),
    ("direct", "все сразу, Send_init/Recv_init", "tab:green"),
    ("allreduce", "Allreduce", "tab:purple"),
)
OVERLAP_MODES = (
    ("blocking", "Sendrecv, затем счёт", "tab:blue", "-"),
    ("overlap", "Isend/Irecv, счёт, Waitall", "tab:red", "-"),
    ("overlap_test", "то же + Testall между кусками", "tab:orange", "--"),
    ("ideal", "полное перекрытие: max(обмен, счёт)", "tab:gray", ":"),
    ("serial", "без перекрытия: обмен + счёт", "black", ":"),
)


def load(name):
    path = RAW / f"{name}.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_csv(name, header, rows):
    with open(REPORT / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def ring(rows):
    table = []
    for r in rows:
        for i, n in enumerate(r["n"]):
            base = r["sendrecv_replace"][i]
            for m, _, _ in SHIFT_METHODS:
                table.append(
                    [r["p"], n, m, round(1e6 * r[m][i], 3), round(r[m][i] / base, 3)]
                )
    write_csv(
        "ring", ["p", "n", "method", "us_per_shift", "ratio_to_sendrecv_replace"], table
    )

    show = [r for r in rows if r["p"] in (4, 16)] or rows[:2]
    fig, axes = plt.subplots(1, len(show) + 1, figsize=(5.2 * (len(show) + 1), 4.2))
    for ax, r in zip(axes, show):
        for m, label, color in SHIFT_METHODS:
            ax.loglog(r["n"], [1e6 * t for t in r[m]], "o-", color=color, label=label)
        ax.set_title(f"{r['p']} процессов: время одного сдвига")
        ax.set_xlabel("длина массива, чисел int32")
        ax.set_ylabel("мкс")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    ax = axes[-1]
    for m, label, color in SHIFT_METHODS[:2]:
        for idx, style in ((0, "o-"), (len(rows[0]["n"]) - 2, "s--")):
            ax.plot(
                [r["p"] for r in rows],
                [r[m][idx] / r["sendrecv_replace"][idx] for r in rows],
                style,
                color=color,
                label=f"{label}, n = {rows[0]['n'][idx]}",
            )
    ax.axhline(1, color="tab:blue", lw=1)
    ax.set_title("Время относительно Sendrecv_replace")
    ax.set_xlabel("число процессов")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORT / "ring.png", dpi=120)
    plt.close(fig)


def overlap(rows):
    table = []
    for r in rows:
        for i, n in enumerate(r["sizes"]):
            table.append(
                [r["p"], n, 4 * n, r["work_sizes"][i]]
                + [
                    round(1e3 * r[m][i], 4)
                    for m in ("exchange", "work", "blocking", "overlap", "overlap_test")
                ]
                + [
                    round(r["hidden"]["overlap"][i], 2),
                    round(r["hidden"]["overlap_test"][i], 2),
                ]
            )
    write_csv(
        "overlap",
        [
            "p",
            "n",
            "bytes",
            "work_elements",
            "exchange_ms",
            "work_ms",
            "blocking_ms",
            "overlap_ms",
            "overlap_test_ms",
            "hidden_share",
            "hidden_share_test",
        ],
        table,
    )
    fig, axes = plt.subplots(
        1, len(rows), figsize=(5.2 * len(rows), 4.2), squeeze=False
    )
    for ax, r in zip(axes[0], rows):
        mb = [4 * n / 2**20 for n in r["sizes"]]
        series = dict(r)
        series["ideal"] = [max(e, w) for e, w in zip(r["exchange"], r["work"])]
        series["serial"] = [e + w for e, w in zip(r["exchange"], r["work"])]
        for m, label, color, style in OVERLAP_MODES:
            ax.loglog(
                mb,
                [1e3 * t for t in series[m]],
                style,
                color=color,
                marker="o",
                ms=3,
                label=label,
            )
        ax.set_title(f"{r['p']} процессов (счёт ≈ обмену по времени)")
        ax.set_xlabel("сообщение, МБ")
        ax.set_ylabel("мс")
        ax.grid(True, which="both", alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORT / "overlap.png", dpi=120)
    plt.close(fig)


def exchanges(method, p):
    """Последовательных обменов за итерацию: 4 суммы, у кольца — по q - 1 шагов на сумму."""
    if p == 1:
        return 0
    return (
        4 * (math.isqrt(p) - 1) if method in ("sendrecv", "isend", "persistent") else 4
    )


def strong(rows):
    sets = {}
    for r in rows:
        sets.setdefault(r["set"], []).append(r)
    table = []
    for name, srows in sets.items():
        t1 = min(srows[0][m]["iteration_mean"] for m, _, _ in CG_METHODS)
        for r in srows:
            for m, _, _ in CG_METHODS:
                st = r[m]
                t = st["iteration_mean"]
                table.append(
                    [
                        name,
                        r["M"],
                        r["N"],
                        r["p"],
                        m,
                        round(1e3 * t, 4),
                        round(1e3 * st["iteration_median"], 4),
                        round(1e3 * st["iteration_std"], 4),
                        round(t1 / t, 3),
                        round(t1 / t / r["p"], 3),
                        round(1e3 * st["comm_iteration"], 4),
                        round(st["comm_iteration"] / t, 3),
                        exchanges(m, r["p"]),
                    ]
                )
    write_csv(
        "strong",
        [
            "set",
            "M",
            "N",
            "p",
            "method",
            "ms_per_iteration",
            "median_ms",
            "std_ms",
            "speedup",
            "efficiency",
            "comm_ms",
            "comm_share",
            "sequential_exchanges",
        ],
        table,
    )

    names = list(sets)
    fig, axes = plt.subplots(
        3, len(names), figsize=(4.6 * len(names), 11), squeeze=False
    )
    for col, name in enumerate(names):
        srows = sets[name]
        ps = [r["p"] for r in srows]
        t1 = min(srows[0][m]["iteration_mean"] for m, _, _ in CG_METHODS)
        for m, label, color in CG_METHODS:
            t = [r[m]["iteration_mean"] for r in srows]
            axes[0][col].plot(ps, [1e3 * v for v in t], "o-", color=color, label=label)
            axes[1][col].plot(ps, [t1 / v for v in t], "o-", color=color, label=label)
            axes[2][col].plot(
                ps, [t1 / v / p for v, p in zip(t, ps)], "o-", color=color, label=label
            )
        M, N = srows[0]["M"], srows[0]["N"]
        axes[0][col].set_title(f"{name}: {M}×{N}")
        axes[0][col].set_ylabel("время итерации, мс")
        axes[1][col].set_ylabel("ускорение")
        axes[2][col].set_ylabel("эффективность")
        axes[2][col].set_xlabel("число процессов")
        for row in axes:
            row[col].set_xticks(ps)
            row[col].grid(True, alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORT / "strong.png", dpi=120)
    plt.close(fig)


def main():
    done = []
    for name, func in (("ring", ring), ("overlap", overlap), ("strong", strong)):
        rows = load(name)
        if rows:
            func(rows)
            done.append(name)
    print("Built: " + ", ".join(done) if done else "No raw results in report/raw")


if __name__ == "__main__":
    main()
