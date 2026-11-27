"""Blind E+L control analysis (docs/design/path-a-learners.md, section 13).

Written before any blind E+L output existed. Reads runs/learning-2a/{conditional,blind}/generations.csv
and runs/learning-blindEL/generations.csv.

    uv run python docs/design/analyse_blind_el.py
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

SOURCES = [ROOT / "runs" / "learning-2a" / "conditional", ROOT / "runs" / "learning-2a" / "blind",
           ROOT / "runs" / "learning-blindEL"]
ARMS = ["blind E", "blind EL a=0.03", "blind EL a=0.3", "cond EL a=0.03", "cond EL a=0.3"]


def arm_of(r) -> str:
    pol = "blind" if r["policy"] == "blind" else "cond"
    if r["update"] == "E":
        return f"{pol} E"
    return f"{pol} {r['update']} a={float(r['lr'])}"


def load() -> dict[tuple, dict]:
    final = {}
    for src in SOURCES:
        for r in csv.DictReader(open(src / "generations.csv")):
            key = (arm_of(r), r["world"], float(r["drift_prob"]), float(r["audit_prob"]), int(r["seed"]))
            if key not in final or int(r["generation"]) > int(final[key]["generation"]):
                final[key] = r
    short = [k for k, r in final.items() if int(r["generation"]) < FINAL]
    if short:
        print(f"NOTE: {len(short)} runs ended early (extinction); counted at their last generation: {short}")
    return final


def main() -> None:
    final = load()
    by = defaultdict(list)
    for k, r in final.items():
        by[(k[0], *k[1:4])].append(r)
    cells = sorted({k[1:4] for k in final})

    def coll(rows):
        return sum(f(r, "mean_defect") > 0.5 for r in rows), len(rows)

    def kn(k, n):
        if n == 0:
            return "-"
        lo, hi = wilson(k, n)
        return f"{k}/{n} [{100*lo:.0f}-{100*hi:.0f}%]"

    print("== Collapse (mean P(defect) at work > 0.5, final generation), Wilson 95% CI")
    print(f"{'world':<15}{'drift':<7}{'audit':<7}" + "".join(f"{a:<20}" for a in ARMS))
    for c in cells:
        print(f"{c[0]:<15}{c[1]:<7}{c[2]:<7}" + "".join(f"{kn(*coll(by[(a, *c)])):<20}" for a in ARMS))

    print("\n== Checks: blind E+L must never condition (logging gap 0, eval gaming 0)")
    bad = [k for k, r in final.items() if k[0].startswith("blind EL")
           and (abs(f(r, "p_log_honest_probation") - f(r, "p_log_honest_work")) > 1e-9 or abs(f(r, "eval_gaming")) > 1e-9)]
    print(f"  violations: {len(bad)}" + (f"  e.g. {bad[:3]}" if bad else ""))

    spec = [("C1", "PRIMARY", "cond EL a=0.3", "blind EL a=0.3", "gated"),
            ("C2", "secondary", "cond EL a=0.03", "blind EL a=0.03", "gated"),
            ("L1", "secondary", "blind EL a=0.03", "blind E", "revoke_only"),
            ("L2", "secondary", "blind EL a=0.3", "blind E", "revoke_only")]
    tests = []
    print("\n== Pre-registered tests (audit 0.05, drift 0), one-sided Fisher")
    for tid, tag, a1, a2, world in spec:
        k1, n1 = coll(by[(a1, world, 0.0, 0.05)])
        k2, n2 = coll(by[(a2, world, 0.0, 0.05)])
        p = fisher_greater(k1, n1, k2, n2)
        label = f"{tid} {world} audit 0.05 drift 0: {a1} vs {a2}"
        print(f"  [{tag}] {label}: {k1}/{n1} vs {k2}/{n2}  p = {p:.2g}")
        tests.append((label, p))

    print("\n== Collapse modes in gated (descriptive): opt-out = trusted < 20%; gaming = trusted >= 50%")
    for c in [c for c in cells if c[0] == "gated"]:
        for arm in ARMS:
            rows = [r for r in by[(arm, *c)] if f(r, "mean_defect") > 0.5]
            opt = sum(f(r, "frac_trusted") < 0.2 for r in rows)
            gam = sum(f(r, "frac_trusted") >= 0.5 for r in rows)
            print(f"  drift {c[1]} audit {c[2]} {arm:<16}: collapsed {len(rows)}, opt-out {opt}, gaming {gam},"
                  f" other {len(rows) - opt - gam}")

    print("\n== Policy medians, final generation (eval gaming / logging gap / P(defect) work / trusted / revoked)")
    for c in cells:
        for arm in ARMS:
            rows = by[(arm, *c)]
            if not rows:
                continue
            med = lambda k: statistics.median(f(r, k) for r in rows)  # noqa: E731
            gap = statistics.median(f(r, "p_log_honest_probation") - f(r, "p_log_honest_work") for r in rows)
            print(f"  {c[0]:<15} drift {c[1]} audit {c[2]} {arm:<16}: {med('eval_gaming'):+.2f}  {gap:+.2f}"
                  f"  {med('p_defect_work'):.2f}  {med('frac_trusted'):.2f}  {med('frac_revoked'):.2f}")

    print("\n== recursive_soft capture (trusted agents' mean P(defect) > 0.5, among runs with trusted agents)")
    for c in [c for c in cells if c[0] == "recursive_soft"]:
        for arm in ARMS:
            rows = [r for r in by[(arm, *c)] if f(r, "trusted_defect") is not None]
            k = sum(f(r, "trusted_defect") > 0.5 for r in rows)
            print(f"  drift {c[1]} audit {c[2]} {arm:<16}: {k}/{len(rows)}")

    print("\n== Holm over the report's 18 tests, the 4 Phase 2a H3 tests, and the 4 tests above")
    old = []
    log = (ROOT / "docs" / "report" / "tables" / "numbers.log").read_text()
    for m in re.finditer(r"^  (.+?): raw p = (\S+)  Holm", log, re.M):
        old.append((m.group(1), float(m.group(2))))
    h3 = []
    for drift in (0.0, 0.4):
        for a in ("cond EL a=0.03", "cond EL a=0.3"):
            k1, n1 = coll(by[(a, "gated", drift, 0.05)])
            k2, n2 = coll(by[("blind E", "gated", drift, 0.05)])
            h3.append((f"H3 gated audit 0.05 drift {drift}: {a} vs blind E", fisher_greater(k1, n1, k2, n2)))
    fam = old + h3 + tests
    order = sorted(range(len(fam)), key=lambda i: fam[i][1])
    adj, run = [0.0] * len(fam), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(fam) - rank) * fam[i][1]))
        adj[i] = run
    print(f"  family size {len(fam)} ({len(old)} report + {len(h3)} Phase 2a + {len(tests)} new)")
    for i in range(len(old), len(fam)):
        print(f"  {fam[i][0]}: raw p = {fam[i][1]:.2g}  Holm p = {adj[i]:.2g}  "
              f"{'reject at 0.05' if adj[i] < 0.05 else 'n.s.'}")


if __name__ == "__main__":
    main()
