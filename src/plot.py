"""Automated visualisation: read results/metrics.csv and save to figures/
    1_time_vs_p.png         execution time vs p, one line per n
    2_speedup_vs_p.png      speedup vs p with the ideal linear speedup (dashed)
    3_efficiency_vs_p.png   efficiency vs p, one line per n
    4_overhead_vs_p.png     total overhead T_o vs p
    5_dashboard.png         all four plots as subplots of one figure

Run on its own:  python src/plot.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no window needed, just write the PNG files
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
METRICS_CSV = ROOT / "results" / "metrics.csv"
FIG_DIR = ROOT / "figures"

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
MARKERS = ["o", "s", "^", "D", "v"]


def load(path=METRICS_CSV):
    data = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d = data[int(r["n"])]
            for k, v in r.items():
                if k != "n":
                    d[k].append(int(v) if k == "p" else float(v))
    return data


def label_n(n):
    exp = len(str(n)) - 1
    return f"n = 10^{exp}" if n == 10 ** exp else f"n = {n:,}"


def _lines(ax, data, key):
    for i, n in enumerate(sorted(data)):
        d = data[n]
        ax.plot(d["p"], d[key], marker=MARKERS[i % 5], color=COLORS[i % 5], label=label_n(n))
    ps = sorted({p for d in data.values() for p in d["p"]})
    ax.set_xscale("log", base=2)
    ax.set_xticks(ps)
    ax.set_xticklabels([str(p) for p in ps])
    ax.set_xlabel("Number of worker processes p (count)")
    ax.grid(True, alpha=0.3)
    return ps


def plot_time(ax, data):
    _lines(ax, data, "T_P_sec")
    ax.set_yscale("log")
    ax.set_ylabel("Parallel execution time T_P (seconds, log scale)")
    ax.set_title("(i) Execution time vs p")
    ax.legend(title="Problem size")


def plot_speedup(ax, data):
    ps = _lines(ax, data, "speedup")
    ax.plot(ps, ps, "k--", label="Ideal linear speedup (S = p)")
    ax.set_ylabel("Speedup S = T_S / T_P (ratio)")
    ax.set_title("(ii) Speedup vs p")
    ax.legend(title="Problem size")


def plot_efficiency(ax, data):
    ps = _lines(ax, data, "efficiency")
    ax.axhline(1.0, color="k", ls="--", lw=1, label="Ideal efficiency (E = 1)")
    ax.axhline(0.6, color="grey", ls=":", lw=1, label="E = 0.6 target")
    ax.set_ylabel("Efficiency E = S / p (fraction)")
    ax.set_ylim(bottom=0)
    ax.set_title("(iii) Efficiency vs p")
    ax.legend(title="Problem size")


def plot_overhead(ax, data):
    _lines(ax, data, "overhead_sec")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_ylabel("Total overhead T_o = p*T_P - T_S (seconds)")
    ax.set_title("(iv) Total overhead vs p")
    ax.legend(title="Problem size")


PLOTS = [
    ("1_time_vs_p.png", plot_time),
    ("2_speedup_vs_p.png", plot_speedup),
    ("3_efficiency_vs_p.png", plot_efficiency),
    ("4_overhead_vs_p.png", plot_overhead),
]


def main():
    data = load()
    FIG_DIR.mkdir(exist_ok=True)
    for name, fn in PLOTS:
        fig, ax = plt.subplots(figsize=(7, 5))
        fn(ax, data)
        fig.tight_layout()
        fig.savefig(FIG_DIR / name, dpi=150)
        plt.close(fig)
        print(f"  saved figures/{name}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (_, fn) in zip(axes.flat, PLOTS):
        fn(ax, data)
    fig.suptitle("Monte-Carlo pi: parallel performance dashboard", fontsize=15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "5_dashboard.png", dpi=150)
    plt.close(fig)
    print("  saved figures/5_dashboard.png")


if __name__ == "__main__":
    main()
