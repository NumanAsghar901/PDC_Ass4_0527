"""Metrics engine: read results/raw_timings.csv and compute, for every (n, p):
    Speedup           S   = T_S / T_P
    Efficiency        E   = S / p
    Cost              C   = p * T_P
    Total overhead    T_o = p * T_P - T_S
    Serial fraction (Karp-Flatt / Amdahl)
                      f   = (1/S - 1/p) / (1 - 1/p)    (undefined for p = 1)

T_S and T_P are the MEDIANS of the repeated runs. Results go to
results/metrics.csv and a formatted table is printed to the terminal.
Bonus: estimate the problem size n needed to keep E >= 0.6 as p doubles.

Run on its own:  python src/metrics.py
"""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "results" / "raw_timings.csv"
METRICS_CSV = ROOT / "results" / "metrics.csv"
TABLE_TXT = ROOT / "results" / "metrics_table.txt"
TARGET_E = 0.6


# ---------------------------------------------------------------- metric functions
def speedup(t_s, t_p):
    return t_s / t_p


def efficiency(s, p):
    return s / p


def cost(p, t_p):
    return p * t_p


def total_overhead(p, t_p, t_s):
    return p * t_p - t_s


def serial_fraction(s, p):
    if p == 1:
        return float("nan")  # 1 - 1/p = 0: the formula is undefined for one process
    return (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)


# ---------------------------------------------------------------- helpers
def load_medians(raw_csv=RAW_CSV):
    """Return ({n: T_S}, {(n, p): T_P}) using the median of all runs."""
    serial, parallel = defaultdict(list), defaultdict(list)
    with open(raw_csv, newline="") as f:
        for row in csv.DictReader(f):
            n, p, t = int(row["n"]), int(row["p"]), float(row["time_sec"])
            if row["workload"] == "serial":
                serial[n].append(t)
            else:
                parallel[(n, p)].append(t)
    t_s = {n: statistics.median(v) for n, v in serial.items()}
    t_p = {k: statistics.median(v) for k, v in parallel.items()}
    return t_s, t_p


def compute_metrics(t_s, t_p):
    rows = []
    for (n, p) in sorted(t_p):
        ts, tp = t_s[n], t_p[(n, p)]
        s = speedup(ts, tp)
        rows.append({
            "n": n, "p": p, "T_S_sec": ts, "T_P_sec": tp,
            "speedup": s, "efficiency": efficiency(s, p), "cost_sec": cost(p, tp),
            "overhead_sec": total_overhead(p, tp, ts), "serial_fraction": serial_fraction(s, p),
        })
    return rows


def write_metrics(rows, path=METRICS_CSV):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})


def format_table(rows):
    head = (f"{'n':>12} {'p':>3} {'T_S (s)':>9} {'T_P (s)':>9} {'Speedup':>8} "
            f"{'Effic.':>7} {'Cost (s)':>9} {'T_o (s)':>9} {'f (serial)':>10}")
    line = "-" * len(head)
    out = [line, head, line]
    last_n = None
    for r in rows:
        if last_n is not None and r["n"] != last_n:
            out.append(line)
        last_n = r["n"]
        f_txt = "       n/a" if math.isnan(r["serial_fraction"]) else f"{r['serial_fraction']:10.4f}"
        out.append(f"{r['n']:>12,} {r['p']:>3} {r['T_S_sec']:>9.4f} {r['T_P_sec']:>9.4f} "
                   f"{r['speedup']:>8.3f} {r['efficiency']:>7.3f} {r['cost_sec']:>9.4f} "
                   f"{r['overhead_sec']:>9.4f} {f_txt:>10}")
    out.append(line)
    return "\n".join(out)


def _fit_line(xs, ys):
    """Least-squares y = a + b*x."""
    k = len(xs)
    mx, my = sum(xs) / k, sum(ys) / k
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return my - b * mx, b


def isoefficiency_estimate(t_s, t_p, target=TARGET_E):
    """Bonus: smallest n that keeps E >= target for each p.

    E = T_S / (T_S + T_o) >= target  <=>  T_o <= (1/target - 1) * T_S.
    Model T_S(n) = c*n (fitted through the origin) and, for each p,
    T_o(n) = a_p + b_p*n (straight-line fit over the measured n). Then
        n_min(p) = a_p / ((1/target - 1)*c - b_p)
    when the denominator is positive; otherwise the target cannot be reached
    at that p however large n gets.
    """
    ns = sorted(t_s)
    c = sum(n * t_s[n] for n in ns) / sum(n * n for n in ns)
    k = 1.0 / target - 1.0
    result = []
    for p in sorted({p for (_, p) in t_p}):
        if p == 1:
            continue
        xs = [n for n in ns if (n, p) in t_p]
        ys = [p * t_p[(n, p)] - t_s[n] for n in xs]
        a, b = _fit_line(xs, ys)
        denom = k * c - b
        n_min = a / denom if denom > 0 else math.inf
        e_max = c / (c + b)  # efficiency as n -> infinity (fixed overhead a vanishes)
        result.append((p, max(n_min, 0.0), a, b, e_max))
    return result


def format_isoefficiency(est, target=TARGET_E):
    lines = [f"Bonus - estimated problem size needed to keep E >= {target} as p doubles",
             "  (model: T_S = c*n, T_o(n) = a + b*n fitted per p; E_max = c/(c+b) is the limit for huge n)"]
    prev = None
    for p, n_min, a, b, e_max in est:
        if math.isinf(n_min):
            txt = f"not reachable at any n (E_max = {e_max:.3f} < {target})"
        else:
            txt = f"n >= {n_min:,.0f}"
            if prev and not math.isinf(prev) and prev > 0:
                txt += f" ({n_min / prev:.2f}x the size needed at p={p // 2})"
            txt += f", E_max = {e_max:.3f}"
        lines.append(f"  p = {p:>2}: {txt}  [a = {a:.4f} s, b = {b:.2e} s/sample]")
        prev = n_min
    return "\n".join(lines)


def main():
    t_s, t_p = load_medians()
    rows = compute_metrics(t_s, t_p)
    write_metrics(rows)
    table = format_table(rows)
    iso = format_isoefficiency(isoefficiency_estimate(t_s, t_p))
    print("\nPerformance metrics (median of repeated runs)")
    print(table)
    print()
    print(iso)
    TABLE_TXT.write_text(table + "\n\n" + iso + "\n", encoding="utf-8")
    print(f"\nSaved {METRICS_CSV.relative_to(ROOT)} and {TABLE_TXT.relative_to(ROOT)}")
    return rows


if __name__ == "__main__":
    main()
