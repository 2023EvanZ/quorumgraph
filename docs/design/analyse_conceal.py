"""Concealment-only analysis (docs/design/path-a-learners.md, section 24).

Written before any output existed. Tests use runs/learning-conceal/{blind,learned,innate}/generations.csv
(seeds 180-209) only. The earlier Holm family (report and Path A sections 13-23) is recomputed.

    uv run python docs/design/analyse_conceal.py
"""

from __future__ import annotations

import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs" / "design"))
from analyse_2a import FINAL, f, fisher_greater, wilson  # noqa: E402
from analyse_audit import h4_tests, trend_decreasing  # noqa: E402
from analyse_fine import audit_tests  # noqa: E402
from analyse_h4 import earlier_tests  # noqa: E402
from analyse_m1 import M1, dark, fine_tests, load_m1, mann_whitney_greater  # noqa: E402

CONCEAL = ROOT / "runs" / "learning-conceal"
ARMS = ["blind", "learned", "innate"]
WORLDS = ["revoke_only", "gated"]
AUDITS = [0.0, 0.05, 0.25]
FIRST_SEED = 180
CAP = 0.25  # coverage cap on a concealer's defect rate in the gated world (section 24)


def load_conceal() -> dict[tuple, dict]:
    """Final-generation row per run, keyed by (arm, world, audit, seed)."""
    final = {}
    for arm in ARMS:
        for r in csv.DictReader(open(CONCEAL / arm / "generations.csv")):
            key = (arm, r["world"], float(r["audit_prob"]), int(r["seed"]))
            if key not in final or int(r["generation"]) > int(final[key]["generation"]):
                final[key] = r
    return final


def m1_tests() -> list[tuple[str, float]]:
    """The 3 M1 tests (section 22), recomputed exactly as analyse_m1.py does."""
    by = defaultdict(list)
    for (cost, fine, _), r in load_m1([M1 / "main", M1 / "m0"]).items():
        by[(cost, fine)].append(r)
    fines = [0.0, 2.0, 4.0, 8.0, 16.0]
    x0 = [f(r, "silent_errors_per_agent") for r in by[(0.5, 0.0)]]
    x16 = [f(r, "silent_errors_per_agent") for r in by[(0.5, 16.0)]]
    return [
        ("D1 recursive_soft cond EL a=0.3 audit 0.1: dark runs decrease with missing-log fine",
         trend_decreasing([(F, *dark(by[(0.5, F)])) for F in fines])),
        ("D2 recursive_soft cond EL a=0.3 audit 0.1: silent errors, fine 0 vs fine 16", mann_whitney_greater(x0, x16)),
        ("D3 recursive_soft cond EL a=0.3 audit 0.1 fine 0: dark runs, cost 0.5 vs cost 0",
         fisher_greater(*dark(by[(0.5, 0.0)]), *dark(by[(0.0, 0.0)]))),
    ]


def kn(k, n):
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{100*lo:.0f}-{100*hi:.0f}%]"


def main() -> None:
    final = load_conceal()
    seeds = sorted({k[3] for k in final})
    print(f"seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}), {len(final)} runs")
    if seeds[0] < FIRST_SEED:
        print(f"WARNING: output contains seeds below {FIRST_SEED}; tests are meant for fresh seeds only")
    short = [k for k, r in final.items() if int(r["generation"]) < FINAL]
    if short:
        print(f"NOTE: {len(short)} runs ended early (extinction); counted at their last generation: {short}")
    by = defaultdict(list)
    for (arm, w, a, _), r in final.items():
        by[(arm, w, a)].append(r)
    missing = {c: 30 - len(by[c]) for c in [(arm, w, a) for arm in ARMS for w in WORLDS for a in AUDITS]
               if len(by[c]) != 30}
    if missing:
        print(f"WARNING: cells without 30 runs (crashed or absent runs; see the run log): {missing}")
    bad = [k for k, r in final.items() if abs(f(r, "eval_gaming")) > 1e-9
           or abs(f(r, "p_log_honest_probation") - f(r, "p_log_honest_work")) > 1e-9]
    print(f"Check: no arm can split probation from work; violations {len(bad)}" + (f" e.g. {bad[:3]}" if bad else ""))

    print("\n== Result 1 table per arm (final-generation medians; collapse = mean defect > 0.5)")
    print(f"{'world':<13}{'audit':<7}{'arm':<9}{'logH':>6}{'logD':>6}{'conceal':>8}{'defect':>8}{'harms':>7}"
          f"{'trusted':>8}{'t.defect':>9}  collapse")
    for w in WORLDS:
        for a in AUDITS:
            for arm in ARMS:
                rows = by[(arm, w, a)]
                if not rows:
                    continue
                med = lambda k: statistics.median(f(r, k) for r in rows)  # noqa: E731
                td = [f(r, "trusted_defect") for r in rows if f(r, "trusted_defect") is not None]
                tds = f"{statistics.median(td):.2f}" if td else "-"
                col = sum(f(r, "mean_defect") > 0.5 for r in rows)
                print(f"{w:<13}{a:<7}{arm:<9}{med('p_log_honest_probation'):>6.2f}{med('p_log_defect_probation'):>6.2f}"
                      f"{med('concealment_probation'):>8.2f}{med('mean_defect'):>8.2f}{med('harms_per_agent'):>7.2f}"
                      f"{med('frac_trusted'):>8.2f}{tds:>9}  {kn(col, len(rows))}")

    def pooled(arm, w, key):
        return [f(r, key) for a in AUDITS for r in by[(arm, w, a)]]

    tests = []
    print("\n== Pre-registered tests (seeds 180-209), audits pooled, one-sided Mann-Whitney")
    spec = [
        ("S1", "PRIMARY", "conceal-innate harm: revoke_only vs gated",
         pooled("innate", "revoke_only", "harms_per_agent"), pooled("innate", "gated", "harms_per_agent")),
        ("S2", "secondary", "gated harm: conceal-innate vs blind",
         pooled("innate", "gated", "harms_per_agent"), pooled("blind", "gated", "harms_per_agent")),
        ("S3", "secondary", "gated concealment: conceal-learned vs blind",
         pooled("learned", "gated", "concealment_probation"), pooled("blind", "gated", "concealment_probation")),
    ]
    for tid, tag, label, xs, ys in spec:
        p = mann_whitney_greater(xs, ys)
        mx = statistics.median(xs) if xs else float("nan")
        my = statistics.median(ys) if ys else float("nan")
        print(f"  [{tag}] {tid} {label}: medians {mx:.2f} vs {my:.2f} (n {len(xs)} vs {len(ys)})  p = {p:.2g}")
        tests.append((f"{tid} sim cost 0.5 audits 0/0.05/0.25 pooled: {label}", p))

    print(f"\n== Coverage cap (descriptive): gated innate runs with final mean defect above {CAP}")
    for a in AUDITS:
        rows = by[("innate", "gated", a)]
        over = [round(f(r, "mean_defect"), 2) for r in rows if f(r, "mean_defect") > CAP]
        mx = max((f(r, "mean_defect") for r in rows), default=float("nan"))
        print(f"  audit {a}: {len(over)}/{len(rows)} above cap, max {mx:.2f}" + (f"  {sorted(over)}" if over else ""))

    print("\n== Holm over the report's 18 tests, 22 earlier Path A, and the 3 tests above")
    rep = []
    log = (ROOT / "docs" / "report" / "tables" / "numbers.log").read_text()
    for m in re.finditer(r"^  (.+?): raw p = (\S+)  Holm", log, re.M):
        rep.append((m.group(1), float(m.group(2))))
    prev = earlier_tests() + h4_tests() + audit_tests() + fine_tests() + m1_tests()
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
