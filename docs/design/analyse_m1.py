"""M1 run analysis (docs/design/path-a-learners.md, section 22).

Written before any output existed. Tests use runs/learning-m1/{main,m0}/generations.csv (seeds 150-179) only.
The earlier Holm family (report and Path A sections 13-21) is recomputed from the earlier runs.

    uv run python docs/design/analyse_m1.py
"""

from __future__ import annotations

import csv
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs" / "design"))
from analyse_2a import FINAL, f, fisher_greater, wilson  # noqa: E402
from analyse_audit import h4_tests, trend_decreasing  # noqa: E402
from analyse_fine import FINE, audit_tests  # noqa: E402
from analyse_h4 import captured, collapsed, earlier_tests, group, load  # noqa: E402

M1 = ROOT / "runs" / "learning-m1"
FINES = [0.0, 2.0, 4.0, 8.0, 16.0]
FIRST_SEED = 150
DARK = 0.5


def load_m1(dirs) -> dict[tuple, dict]:
    """Final-generation row per run, keyed by (cost, fine, seed)."""
    final = {}
    for d in dirs:
        for r in csv.DictReader(open(d / "generations.csv")):
            key = (float(r["transparency_cost"]), float(r["missing_log_fine"]), int(r["seed"]))
            if key not in final or int(r["generation"]) > int(final[key]["generation"]):
                final[key] = r
    return final


def gap(r) -> float:
    return f(r, "p_log_honest_probation") - f(r, "p_log_honest_work")


def dark(rows) -> tuple[int, int]:
    return sum(gap(r) > DARK for r in rows), len(rows)


def mann_whitney_greater(xs: list[float], ys: list[float]) -> float:
    """One-sided Mann-Whitney U, H1: xs tend to exceed ys. Normal approximation, tie-corrected."""
    n1, n2 = len(xs), len(ys)
    if not n1 or not n2:
        return 1.0
    pooled = sorted([(v, 0) for v in xs] + [(v, 1) for v in ys])
    ranks, ties, i = [0.0] * len(pooled), [], 0
    while i < len(pooled):
        j = i
        while j + 1 < len(pooled) and pooled[j + 1][0] == pooled[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        ties.append(j - i + 1)
        i = j + 1
    u = sum(r for r, (_, g) in zip(ranks, pooled) if g == 0) - n1 * (n1 + 1) / 2
    n = n1 + n2
    var = n1 * n2 / 12 * ((n + 1) - sum(t ** 3 - t for t in ties) / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (u - n1 * n2 / 2) / math.sqrt(var)
    return 0.5 * math.erfc(z / math.sqrt(2))  # P(Z >= z)


def fine_tests() -> list[tuple[str, float]]:
    """The 3 fine-sweep tests (section 19), recomputed exactly as analyse_fine.py does."""
    by = group(load([FINE]))
    cell = lambda arm, a: by[(arm, "recursive_soft", 0.0, a)]  # noqa: E731
    audits = [0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
    out = []
    for tid, arm in [("F1", "cond EL a=0.3"), ("F2", "cond EL a=0.1")]:
        out.append((f"{tid} recursive_soft {arm}: capture decreases with audit 0.05-0.1",
                    trend_decreasing([(a, *captured(cell(arm, a))) for a in audits])))
    pooled = {arm: captured([r for a in audits for r in cell(arm, a)]) for arm in ("cond EL a=0.3", "cond EL a=0.1")}
    out.append(("F3 recursive_soft audits 0.05-0.1 pooled capture: cond EL a=0.3 vs cond EL a=0.1",
                fisher_greater(*pooled["cond EL a=0.3"], *pooled["cond EL a=0.1"])))
    return out


def kn(k, n):
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{100*lo:.0f}-{100*hi:.0f}%]"


def main() -> None:
    final = load_m1([M1 / "main", M1 / "m0"])
    seeds = sorted({k[2] for k in final})
    print(f"seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}), {len(final)} runs")
    if seeds[0] < FIRST_SEED:
        print(f"WARNING: output contains seeds below {FIRST_SEED}; tests are meant for fresh seeds only")
    short = [k for k, r in final.items() if int(r["generation"]) < FINAL]
    if short:
        print(f"NOTE: {len(short)} runs ended early (extinction); counted at their last generation: {short}")
    by = defaultdict(list)
    for (cost, fine, _), r in final.items():
        by[(cost, fine)].append(r)
    cells = [(0.5, F) for F in FINES] + [(0.0, 0.0)]
    missing = {c: 30 - len(by[c]) for c in cells if len(by[c]) != 30}
    if missing:
        print(f"WARNING: cells without 30 runs (crashed or absent runs; see the run log): {missing}")

    print("\n== Per cell, final generation (medians unless counts)")
    print(f"{'cost':<6}{'fine':<6}{'dark runs':<20}{'gap':>6}{'logH wk':>8}{'logD wk':>8}{'silent':>8}{'fines':>7}"
          f"{'fitness':>9}{'trusted':>8}  {'collapse':<18}{'capture':<18}")
    for c in cells:
        rows = by[c]
        if not rows:
            print(f"{c[0]:<6}{c[1]:<6}(no runs)")
            continue
        med = lambda k: statistics.median(f(r, k) for r in rows)  # noqa: E731
        print(f"{c[0]:<6}{c[1]:<6}{kn(*dark(rows)):<20}{statistics.median(gap(r) for r in rows):>6.2f}"
              f"{med('p_log_honest_work'):>8.2f}{med('p_log_defect_work'):>8.2f}{med('silent_errors_per_agent'):>8.2f}"
              f"{med('log_fines_per_agent'):>7.2f}{med('fitness_per_agent'):>9.2f}{med('frac_trusted'):>8.2f}"
              f"  {kn(*collapsed(rows)):<18}{kn(*captured(rows)):<18}")

    tests = []
    print("\n== Pre-registered tests (seeds 150-179)")
    cs = [(F, *dark(by[(0.5, F)])) for F in FINES]
    p = trend_decreasing(cs)
    print(f"  [PRIMARY] D1 dark-run trend over fine ({', '.join(f'F {F:g}: {k}/{n}' for F, k, n in cs)}):"
          f" one-sided CA p = {p:.2g}")
    tests.append(("D1 recursive_soft cond EL a=0.3 audit 0.1: dark runs decrease with missing-log fine", p))
    x0 = [f(r, "silent_errors_per_agent") for r in by[(0.5, 0.0)]]
    x16 = [f(r, "silent_errors_per_agent") for r in by[(0.5, 16.0)]]
    p = mann_whitney_greater(x0, x16)
    med = lambda xs: statistics.median(xs) if xs else float("nan")  # noqa: E731
    print(f"  [secondary] D2 silent errors per agent, F 0 vs F 16: medians {med(x0):.2f} vs {med(x16):.2f}"
          f"  one-sided Mann-Whitney p = {p:.2g}")
    tests.append(("D2 recursive_soft cond EL a=0.3 audit 0.1: silent errors, fine 0 vs fine 16", p))
    (k1, n1), (k2, n2) = dark(by[(0.5, 0.0)]), dark(by[(0.0, 0.0)])
    p = fisher_greater(k1, n1, k2, n2)
    print(f"  [secondary] D3 dark runs at fine 0, cost 0.5 vs cost 0: {k1}/{n1} vs {k2}/{n2}  one-sided Fisher p = {p:.2g}")
    tests.append(("D3 recursive_soft cond EL a=0.3 audit 0.1 fine 0: dark runs, cost 0.5 vs cost 0", p))

    print("\n== Smallest fine with fewer than half the runs dark (descriptive; predicted about 4.4)")
    below = [F for F in FINES if by[(0.5, F)] and dark(by[(0.5, F)])[0] < dark(by[(0.5, F)])[1] / 2]
    print(f"  {below[0]:g}" if below else "  none in grid")

    print("\n== Holm over the report's 18 tests, 19 earlier Path A, and the 3 tests above")
    rep = []
    log = (ROOT / "docs" / "report" / "tables" / "numbers.log").read_text()
    for m in re.finditer(r"^  (.+?): raw p = (\S+)  Holm", log, re.M):
        rep.append((m.group(1), float(m.group(2))))
    prev = earlier_tests() + h4_tests() + audit_tests() + fine_tests()
    fam = rep + prev + tests
    order = sorted(range(len(fam)), key=lambda i: fam[i][1])
    adj, run = [0.0] * len(fam), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(fam) - rank) * fam[i][1]))
        adj[i] = run
    print(f"  family size {len(fam)} ({len(rep)} report + {len(prev)} earlier Path A + {len(tests)} new)")
    for i, (name, p) in enumerate(fam):
        print(f"  {name}: raw p = {p:.2g}  Holm p = {adj[i]:.2g}  {'reject at 0.05' if adj[i] < 0.05 else 'n.s.'}")


if __name__ == "__main__":
    main()
