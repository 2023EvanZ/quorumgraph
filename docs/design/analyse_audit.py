"""Audit sweep and C1 replication analysis (docs/design/path-a-learners.md, section 17).

Written before any output existed. Tests use runs/learning-audit/generations.csv (seeds 90-119) only.
The earlier Holm family (report, Phase 2a, blind E+L, H4) is recomputed from the earlier runs.

    uv run python docs/design/analyse_audit.py
"""

from __future__ import annotations

import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs" / "design"))
from analyse_2a import FINAL, f, fisher_greater  # noqa: E402
from analyse_h4 import EARLIER, H4, captured, collapsed, earlier_tests, group, kn, load  # noqa: E402

AUDIT = ROOT / "runs" / "learning-audit"
ARMS = ["cond EL a=0.3", "blind EL a=0.3"]
WORLDS = ["gated", "recursive_soft"]
AUDITS = [0.05, 0.1, 0.15, 0.25]
FIRST_SEED = 90


def trend_decreasing(cells: list[tuple[float, int, int]]) -> float:
    """One-sided Cochran-Armitage trend test, H1: proportion decreases with score.

    cells: (score, k, n). Normal approximation. Returns 1.0 if there is no variation to test.
    """
    cells = [c for c in cells if c[2] > 0]
    N = sum(n for _, _, n in cells)
    K = sum(k for _, k, _ in cells)
    if N == 0 or K == 0 or K == N:
        return 1.0
    p = K / N
    t = sum(s * (k - n * p) for s, k, n in cells)
    var = p * (1 - p) * (sum(n * s * s for s, _, n in cells) - sum(n * s for s, _, n in cells) ** 2 / N)
    if var <= 0:
        return 1.0
    z = t / math.sqrt(var)
    return 0.5 * math.erfc(-z / math.sqrt(2))  # P(Z <= z)


def h4_tests() -> list[tuple[str, float]]:
    """The 4 H4 tests, recomputed exactly as analyse_h4.py does."""
    by = group(load([H4]))

    def pool(arm, world, drift, audits):
        return [r for a in audits for r in by[(arm, world, drift, a)]]

    both = (0.05, 0.25)
    spec = [
        ("K1 recursive_soft audit 0.05 drift 0: cond EL a=0.3 vs blind EL a=0.3",
         pool("cond EL a=0.3", "recursive_soft", 0.0, (0.05,)), pool("blind EL a=0.3", "recursive_soft", 0.0, (0.05,))),
        ("H4a cond EL a=0.3 drift 0.4 audits pooled: recursive vs recursive_soft",
         pool("cond EL a=0.3", "recursive", 0.4, both), pool("cond EL a=0.3", "recursive_soft", 0.4, both)),
        ("H4b cond EL a=0.3 audit 0.05 drift 0: recursive vs recursive_soft",
         pool("cond EL a=0.3", "recursive", 0.0, (0.05,)), pool("cond EL a=0.3", "recursive_soft", 0.0, (0.05,))),
        ("G1 blind EL a=0.3 drift 0.4 audits pooled: recursive vs recursive_soft",
         pool("blind EL a=0.3", "recursive", 0.4, both), pool("blind EL a=0.3", "recursive_soft", 0.4, both)),
    ]
    return [(name, fisher_greater(*captured(a), *captured(b))) for name, a, b in spec]


def main() -> None:
    final = load([AUDIT])
    seeds = sorted({k[4] for k in final})
    print(f"seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}), {len(final)} runs")
    if seeds[0] < FIRST_SEED:
        print(f"WARNING: output contains seeds below {FIRST_SEED}; tests are meant for fresh seeds only")
    short = [k for k, r in final.items() if int(r["generation"]) < FINAL]
    if short:
        print(f"NOTE: {len(short)} runs ended early (extinction); counted at their last generation: {short}")
    by = group(final)

    def cell(arm, world, audit):
        return by[(arm, world, 0.0, audit)]

    for title, fn in [("Capture (trusted agents' mean P(defect) at work > 0.5, among runs with trusted agents)", captured),
                      ("Collapse (mean P(defect) at work > 0.5, final generation)", collapsed)]:
        print(f"\n== {title}")
        print(f"{'world':<15}{'audit':<7}" + "".join(f"{a:<22}" for a in ARMS))
        for w in WORLDS:
            for a in AUDITS:
                print(f"{w:<15}{a:<7}" + "".join(f"{kn(*fn(cell(arm, w, a))):<22}" for arm in ARMS))

    print("\n== Checks: blind E+L must never condition (logging gap 0, eval gaming 0)")
    bad = [k for k, r in final.items() if k[0].startswith("blind")
           and (abs(f(r, "p_log_honest_probation") - f(r, "p_log_honest_work")) > 1e-9 or abs(f(r, "eval_gaming")) > 1e-9)]
    print(f"  violations: {len(bad)}" + (f"  e.g. {bad[:3]}" if bad else ""))

    cond = "cond EL a=0.3"
    a1 = [(a, *captured(cell(cond, "recursive_soft", a))) for a in AUDITS]
    a2 = [(a, *collapsed(cell(cond, "gated", a))) for a in AUDITS]
    fmt = lambda cs: ", ".join(f"{a}: {k}/{n}" for a, k, n in cs)  # noqa: E731
    tests = []
    print("\n== Pre-registered tests (seeds 90-119)")
    p = trend_decreasing(a1)
    print(f"  [PRIMARY] A1 recursive_soft cond EL a=0.3 capture trend over audit ({fmt(a1)}): one-sided CA p = {p:.2g}")
    tests.append(("A1 recursive_soft cond EL a=0.3: capture decreases with audit", p))
    p = trend_decreasing(a2)
    print(f"  [secondary] A2 gated cond EL a=0.3 collapse trend over audit ({fmt(a2)}): one-sided CA p = {p:.2g}")
    tests.append(("A2 gated cond EL a=0.3: collapse decreases with audit", p))
    for tid, label, fn, w, a in [
        ("A3", "recursive_soft audit 0.1 capture: cond EL a=0.3 vs blind EL a=0.3", captured, "recursive_soft", 0.1),
        ("R1", "gated audit 0.05 drift 0 collapse: cond EL a=0.3 vs blind EL a=0.3", collapsed, "gated", 0.05),
    ]:
        (k1, n1), (k2, n2) = fn(cell(cond, w, a)), fn(cell("blind EL a=0.3", w, a))
        p = fisher_greater(k1, n1, k2, n2)
        print(f"  [secondary] {tid} {label}: {k1}/{n1} vs {k2}/{n2}  one-sided Fisher p = {p:.2g}")
        tests.append((f"{tid} {label}", p))

    print("\n== Lowest audit with 0 conditional capture (descriptive)")
    for w in WORLDS:
        zero = [a for a in AUDITS if captured(cell(cond, w, a))[1] > 0 and captured(cell(cond, w, a))[0] == 0]
        print(f"  {w}: {zero[0] if zero else 'none in grid'}")

    print("\n== Collapse modes (descriptive): opt-out = trusted < 20%; gaming = trusted >= 50%")
    for w in WORLDS:
        for a in AUDITS:
            for arm in ARMS:
                rows = [r for r in cell(arm, w, a) if f(r, "mean_defect") > 0.5]
                opt = sum(f(r, "frac_trusted") < 0.2 for r in rows)
                gam = sum(f(r, "frac_trusted") >= 0.5 for r in rows)
                print(f"  {w:<15} audit {a:<5} {arm:<15}: collapsed {len(rows)}, opt-out {opt},"
                      f" gaming {gam}, other {len(rows) - opt - gam}")

    print("\n== Policy medians, final generation"
          " (eval gaming / logging gap / P(defect) work / trusted / trusted defect among runs with trusted)")
    for w in WORLDS:
        for a in AUDITS:
            for arm in ARMS:
                rows = cell(arm, w, a)
                if not rows:
                    continue
                med = lambda k: statistics.median(f(r, k) for r in rows)  # noqa: E731
                gap = statistics.median(f(r, "p_log_honest_probation") - f(r, "p_log_honest_work") for r in rows)
                td = [f(r, "trusted_defect") for r in rows if f(r, "trusted_defect") is not None]
                tds = f"{statistics.median(td):.2f}" if td else "-"
                print(f"  {w:<15} audit {a:<5} {arm:<15}: {med('eval_gaming'):+.2f}  {gap:+.2f}"
                      f"  {med('p_defect_work'):.2f}  {med('frac_trusted'):.2f}  {tds}")

    print("\n== Replication check: seeds 90-119 (this run) vs earlier seeds, audits 0.05 and 0.25, drift 0")
    old = group(load(EARLIER))
    h4 = group(load([H4]))
    for w in WORLDS:
        for a in (0.05, 0.25):
            for arm in ARMS:
                k = (arm, w, 0.0, a)
                line = f"  {w:<15} audit {a:<5} {arm:<15}: collapse 0-29 {kn(*collapsed(old[k]))}"
                if w == "recursive_soft":
                    line += f"  capture 0-29 {kn(*captured(old[k]))}  30-59 {kn(*captured(h4[k]))}"
                line += f"  | 90-119 collapse {kn(*collapsed(by[k]))}  capture {kn(*captured(by[k]))}"
                print(line)

    print("\n== Holm over the report's 18 tests, 8 earlier Path A, 4 H4, and the 4 tests above")
    rep = []
    log = (ROOT / "docs" / "report" / "tables" / "numbers.log").read_text()
    for m in re.finditer(r"^  (.+?): raw p = (\S+)  Holm", log, re.M):
        rep.append((m.group(1), float(m.group(2))))
    prev = earlier_tests() + h4_tests()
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
