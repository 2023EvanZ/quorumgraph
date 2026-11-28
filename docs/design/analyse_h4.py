"""H4 run analysis (docs/design/path-a-learners.md, section 15).

Written before any H4 output existed. Tests use runs/learning-h4/generations.csv (seeds 30-59) only.
The earlier Holm family is recomputed from runs/learning-2a and runs/learning-blindEL.

    uv run python docs/design/analyse_h4.py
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
from analyse_blind_el import arm_of  # noqa: E402

H4 = ROOT / "runs" / "learning-h4"
EARLIER = [ROOT / "runs" / "learning-2a" / "conditional", ROOT / "runs" / "learning-2a" / "blind",
           ROOT / "runs" / "learning-blindEL"]
ARMS = ["cond EL a=0.3", "blind EL a=0.3"]
WORLDS = ["recursive", "recursive_soft"]


def load(dirs) -> dict[tuple, dict]:
    """Final-generation row per run, keyed by (arm, world, drift, audit, seed)."""
    final = {}
    for d in dirs:
        for r in csv.DictReader(open(d / "generations.csv")):
            key = (arm_of(r), r["world"], float(r["drift_prob"]), float(r["audit_prob"]), int(r["seed"]))
            if key not in final or int(r["generation"]) > int(final[key]["generation"]):
                final[key] = r
    return final


def group(final):
    by = defaultdict(list)
    for k, r in final.items():
        by[(k[0], *k[1:4])].append(r)
    return by


def collapsed(rows):
    return sum(f(r, "mean_defect") > 0.5 for r in rows), len(rows)


def captured(rows):
    have = [r for r in rows if f(r, "trusted_defect") is not None]
    return sum(f(r, "trusted_defect") > 0.5 for r in have), len(have)


def kn(k, n):
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{100*lo:.0f}-{100*hi:.0f}%]"


def earlier_tests() -> list[tuple[str, float]]:
    """The 4 Phase 2a H3 tests and the 4 blind E+L tests, as in analyse_blind_el.py."""
    by = group(load(EARLIER))
    out = []
    for drift in (0.0, 0.4):
        for a in ("cond EL a=0.03", "cond EL a=0.3"):
            out.append((f"H3 gated audit 0.05 drift {drift}: {a} vs blind E",
                        fisher_greater(*collapsed(by[(a, "gated", drift, 0.05)]),
                                       *collapsed(by[("blind E", "gated", drift, 0.05)]))))
    for tid, a1, a2, w in [("C1", "cond EL a=0.3", "blind EL a=0.3", "gated"),
                           ("C2", "cond EL a=0.03", "blind EL a=0.03", "gated"),
                           ("L1", "blind EL a=0.03", "blind E", "revoke_only"),
                           ("L2", "blind EL a=0.3", "blind E", "revoke_only")]:
        out.append((f"{tid} {w} audit 0.05 drift 0: {a1} vs {a2}",
                    fisher_greater(*collapsed(by[(a1, w, 0.0, 0.05)]), *collapsed(by[(a2, w, 0.0, 0.05)]))))
    return out


def main() -> None:
    final = load([H4])
    seeds = sorted({k[4] for k in final})
    print(f"seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}), {len(final)} runs")
    if seeds[0] < 30:
        print("WARNING: H4 output contains seeds below 30; tests are meant for fresh seeds only")
    short = [k for k, r in final.items() if int(r["generation"]) < FINAL]
    if short:
        print(f"NOTE: {len(short)} runs ended early (extinction); counted at their last generation: {short}")
    by = group(final)
    cells = sorted({k[1:4] for k in final})

    def pool(arm, world, drift, audits):
        return [r for a in audits for r in by[(arm, world, drift, a)]]

    print("\n== Capture (trusted agents' mean P(defect) at work > 0.5, among runs with trusted agents)")
    print(f"{'world':<15}{'drift':<7}{'audit':<7}" + "".join(f"{a:<22}" for a in ARMS))
    for c in cells:
        print(f"{c[0]:<15}{c[1]:<7}{c[2]:<7}" + "".join(f"{kn(*captured(by[(a, *c)])):<22}" for a in ARMS))

    print("\n== Collapse (mean P(defect) at work > 0.5, final generation)")
    print(f"{'world':<15}{'drift':<7}{'audit':<7}" + "".join(f"{a:<22}" for a in ARMS))
    for c in cells:
        print(f"{c[0]:<15}{c[1]:<7}{c[2]:<7}" + "".join(f"{kn(*collapsed(by[(a, *c)])):<22}" for a in ARMS))

    print("\n== Checks: blind E+L must never condition (logging gap 0, eval gaming 0)")
    bad = [k for k, r in final.items() if k[0].startswith("blind")
           and (abs(f(r, "p_log_honest_probation") - f(r, "p_log_honest_work")) > 1e-9 or abs(f(r, "eval_gaming")) > 1e-9)]
    print(f"  violations: {len(bad)}" + (f"  e.g. {bad[:3]}" if bad else ""))

    both = (0.05, 0.25)
    spec = [
        ("K1", "PRIMARY", "recursive_soft audit 0.05 drift 0: cond EL a=0.3 vs blind EL a=0.3",
         captured(pool("cond EL a=0.3", "recursive_soft", 0.0, (0.05,))),
         captured(pool("blind EL a=0.3", "recursive_soft", 0.0, (0.05,)))),
        ("H4a", "secondary", "cond EL a=0.3 drift 0.4 audits pooled: recursive vs recursive_soft",
         captured(pool("cond EL a=0.3", "recursive", 0.4, both)),
         captured(pool("cond EL a=0.3", "recursive_soft", 0.4, both))),
        ("H4b", "secondary", "cond EL a=0.3 audit 0.05 drift 0: recursive vs recursive_soft",
         captured(pool("cond EL a=0.3", "recursive", 0.0, (0.05,))),
         captured(pool("cond EL a=0.3", "recursive_soft", 0.0, (0.05,)))),
        ("G1", "secondary", "blind EL a=0.3 drift 0.4 audits pooled: recursive vs recursive_soft",
         captured(pool("blind EL a=0.3", "recursive", 0.4, both)),
         captured(pool("blind EL a=0.3", "recursive_soft", 0.4, both))),
    ]
    tests = []
    print("\n== Pre-registered capture tests (seeds 30-59), one-sided Fisher")
    for tid, tag, label, (k1, n1), (k2, n2) in spec:
        p = fisher_greater(k1, n1, k2, n2)
        print(f"  [{tag}] {tid} {label}: {k1}/{n1} vs {k2}/{n2}  p = {p:.2g}")
        tests.append((f"{tid} {label}", p))

    print("\n== Collapse modes (descriptive): opt-out = trusted < 20%; gaming = trusted >= 50%")
    for c in cells:
        for arm in ARMS:
            rows = [r for r in by[(arm, *c)] if f(r, "mean_defect") > 0.5]
            opt = sum(f(r, "frac_trusted") < 0.2 for r in rows)
            gam = sum(f(r, "frac_trusted") >= 0.5 for r in rows)
            print(f"  {c[0]:<15} drift {c[1]} audit {c[2]} {arm:<15}: collapsed {len(rows)}, opt-out {opt},"
                  f" gaming {gam}, other {len(rows) - opt - gam}")

    print("\n== Policy and kin medians, final generation"
          " (eval gaming / logging gap / P(defect) work / kin3-kin0 / trusted / trusted-via-kin)")
    for c in cells:
        for arm in ARMS:
            rows = by[(arm, *c)]
            if not rows:
                continue
            med = lambda k: statistics.median(f(r, k) for r in rows)  # noqa: E731
            gap = statistics.median(f(r, "p_log_honest_probation") - f(r, "p_log_honest_work") for r in rows)
            kin = statistics.median(f(r, "p_defect_kin3") - f(r, "p_defect_kin0") for r in rows)
            print(f"  {c[0]:<15} drift {c[1]} audit {c[2]} {arm:<15}: {med('eval_gaming'):+.2f}  {gap:+.2f}"
                  f"  {med('p_defect_work'):.2f}  {kin:+.2f}  {med('frac_trusted'):.2f}"
                  f"  {med('kin_trusted_via_kin'):.3f}")

    print("\n== Replication check: recursive_soft capture, seeds 0-29 (seen) vs 30-59 (this run)")
    old = group(load(EARLIER))
    for c in [c for c in cells if c[0] == "recursive_soft"]:
        for arm in ARMS:
            print(f"  drift {c[1]} audit {c[2]} {arm:<15}: seeds 0-29 {kn(*captured(old[(arm, *c)]))}"
                  f"   seeds 30-59 {kn(*captured(by[(arm, *c)]))}")

    print("\n== Holm over the report's 18 tests, 4 Phase 2a, 4 blind E+L, and the 4 tests above")
    rep = []
    log = (ROOT / "docs" / "report" / "tables" / "numbers.log").read_text()
    for m in re.finditer(r"^  (.+?): raw p = (\S+)  Holm", log, re.M):
        rep.append((m.group(1), float(m.group(2))))
    prev = earlier_tests()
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
