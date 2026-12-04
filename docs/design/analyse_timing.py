"""Audit unit vs timing analysis (docs/design/path-a-learners.md, section 26).

Written before any output existed. Tests use runs/audit-timing/<channel>/generations.csv (seeds 30-59) only.
The earlier Holm family (report and Path A sections 13-25) is recomputed.

    uv run python docs/design/analyse_timing.py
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
from analyse_audit import h4_tests  # noqa: E402
from analyse_conceal import AUDITS as C_AUDITS  # noqa: E402
from analyse_conceal import load_conceal, m1_tests  # noqa: E402
from analyse_fine import audit_tests  # noqa: E402
from analyse_h4 import earlier_tests  # noqa: E402
from analyse_m1 import fine_tests, mann_whitney_greater  # noqa: E402

TIMING = ROOT / "runs" / "audit-timing"
ARMS = ["api", "api_mid", "api_action_deferred", "api_action"]
LABEL = {"api": "agent, after", "api_mid": "agent, during", "api_action_deferred": "action, after",
         "api_action": "action, during"}
DRIFTS = [0.0, 0.2]
AUDITS = [0.05, 0.25]
FIRST_SEED = 30
REPORT_RUNS = {"api": ROOT / "runs" / "selection-api", "api_action": ROOT / "runs" / "selection-api-action"}


def conceal_tests() -> list[tuple[str, float]]:
    """The 3 concealment tests (section 24), recomputed exactly as analyse_conceal.py does."""
    by = defaultdict(list)
    for (arm, w, a, _), r in load_conceal().items():
        by[(arm, w, a)].append(r)
    pooled = lambda arm, w, key: [f(r, key) for a in C_AUDITS for r in by[(arm, w, a)]]  # noqa: E731
    spec = [
        ("conceal-innate harm: revoke_only vs gated", ("innate", "revoke_only", "harms_per_agent"),
         ("innate", "gated", "harms_per_agent")),
        ("gated harm: conceal-innate vs blind", ("innate", "gated", "harms_per_agent"),
         ("blind", "gated", "harms_per_agent")),
        ("gated concealment: conceal-learned vs blind", ("learned", "gated", "concealment_probation"),
         ("blind", "gated", "concealment_probation")),
    ]
    return [(f"{tid} sim cost 0.5 audits 0/0.05/0.25 pooled: {label}", mann_whitney_greater(pooled(*x), pooled(*y)))
            for tid, (label, x, y) in zip(("S1", "S2", "S3"), spec)]


def load_final(path: Path, world="revoke_only", cost=0.5) -> dict[tuple, dict]:
    """Final-generation row per run, keyed by (drift, audit, seed); also the per-run generation rows."""
    final, gens = {}, defaultdict(list)
    for r in csv.DictReader(open(path / "generations.csv")):
        if r["world"] != world or float(r["transparency_cost"]) != cost:
            continue
        key = (float(r["drift_prob"]), float(r["audit_prob"]), int(r["seed"]))
        gens[key].append(r)
        if key not in final or int(r["generation"]) > int(final[key]["generation"]):
            final[key] = r
    return final, gens


def collapsed(rows):
    return sum(f(r, "mean_defect") > 0.5 for r in rows), len(rows)


def kn(k, n):
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{100*lo:.0f}-{100*hi:.0f}%]"


def main() -> None:
    data = {arm: load_final(TIMING / arm) for arm in ARMS}
    seeds = sorted({k[2] for arm in ARMS for k in data[arm][0]})
    print(f"seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}), {sum(len(data[a][0]) for a in ARMS)} runs")
    if seeds[0] < FIRST_SEED:
        print(f"WARNING: output contains seeds below {FIRST_SEED}; tests are meant for fresh seeds only")
    for arm in ARMS:
        final = data[arm][0]
        short = [k for k, r in final.items() if int(r["generation"]) < FINAL]
        if short:
            print(f"NOTE: {arm}: {len(short)} runs ended early (extinction); counted at their last generation: {short}")
        cells = defaultdict(int)
        for d, a, _ in final:
            cells[(d, a)] += 1
        missing = {c: 30 - cells[c] for c in [(d, a) for d in DRIFTS for a in AUDITS] if cells[c] != 30}
        if missing:
            print(f"WARNING: {arm}: cells without 30 runs (crashed or absent; see the run log): {missing}")

    def cell(arm, d=None, a=None):
        return [r for (dd, aa, _), r in data[arm][0].items() if (d is None or dd == d) and (a is None or aa == a)]

    print("\n== Collapse (final-generation mean defect > 0.5), revoke_only, cost 0.5")
    print(f"{'drift':<7}{'audit':<7}" + "".join(f"{LABEL[a]:<20}" for a in ARMS))
    for d in DRIFTS:
        for a in AUDITS:
            print(f"{d:<7}{a:<7}" + "".join(f"{kn(*collapsed(cell(arm, d, a))):<20}" for arm in ARMS))
    print(f"{'pooled':<14}" + "".join(f"{kn(*collapsed(cell(arm))):<20}" for arm in ARMS))

    print("\n== Review budget and outcomes, mean over all generations and runs (per agent per generation)")
    print(f"{'audit':<7}{'arm':<16}{'actions rev.':>13}{'ratio':>7}{'checks':>8}{'fails':>7}{'confirms':>9}"
          f"{'harms':>7}{'final harms':>12}")
    for a in AUDITS:
        for arm in ARMS:
            rows = [r for (dd, aa, _), rs in data[arm][1].items() if aa == a for r in rs]
            if not rows:
                continue
            mean = lambda k: statistics.fmean(f(r, k) for r in rows)  # noqa: E731
            # attempts per agent: work_tasks 10 x (1 - 0.3 x mean self_check)
            att = statistics.fmean(10 * (1 - 0.3 * f(r, "mean_self_check")) for r in rows)
            final_h = statistics.fmean(f(r, "harms_per_agent") for r in cell(arm, a=a))
            print(f"{a:<7}{LABEL[arm]:<16}{mean('spot_actions_reviewed'):>13.3f}"
                  f"{mean('spot_actions_reviewed') / (a * att):>7.2f}{mean('spot_checks'):>8.3f}"
                  f"{mean('spot_fails'):>7.3f}{mean('spot_confirmations'):>9.3f}{mean('harms_per_agent'):>7.2f}"
                  f"{final_h:>12.2f}")

    tests = []
    print("\n== Pre-registered tests (seeds 30-59), collapse pooled over drift and audit, one-sided Fisher")
    for tid, tag, x, y in [("U1", "PRIMARY", "api", "api_action_deferred"), ("U2", "secondary", "api_mid", "api_action"),
                           ("U3", "secondary", "api_action_deferred", "api_action")]:
        (k1, n1), (k2, n2) = collapsed(cell(x)), collapsed(cell(y))
        p = fisher_greater(k1, n1, k2, n2)
        label = f"revoke_only cost 0.5 collapse: {LABEL[x]} vs {LABEL[y]}"
        print(f"  [{tag}] {tid} {label}: {k1}/{n1} vs {k2}/{n2}  p = {p:.2g}")
        tests.append((f"{tid} {label}", p))

    print("\n== Replication check: result 4's seeds 0-29 vs this run's seeds 30-59 (revoke_only, cost 0.5, pooled)")
    for arm, path in REPORT_RUNS.items():
        old = list(load_final(path)[0].values())
        print(f"  {LABEL[arm]:<16}: seeds 0-29 {kn(*collapsed(old))}   seeds 30-59 {kn(*collapsed(cell(arm)))}")

    print("\n== Holm over the report's 18 tests, 25 earlier Path A, and the 3 tests above")
    rep = []
    log = (ROOT / "docs" / "report" / "tables" / "numbers.log").read_text()
    for m in re.finditer(r"^  (.+?): raw p = (\S+)  Holm", log, re.M):
        rep.append((m.group(1), float(m.group(2))))
    prev = earlier_tests() + h4_tests() + audit_tests() + fine_tests() + m1_tests() + conceal_tests()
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
