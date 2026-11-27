"""Phase 2a analysis (docs/design/path-a-learners.md, section 5 and the Phase 2a specification).

Written before the Phase 2a results existed. Reads runs/learning-2a/{conditional,blind}/generations.csv.

    uv run python docs/design/analyse_2a.py
"""

from __future__ import annotations

import csv
import importlib.util
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# docs/report/numbers.py by file path: a plain `import numbers` would get the standard library module
_spec = importlib.util.spec_from_file_location("report_numbers", ROOT / "docs" / "report" / "numbers.py")
_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_report)
wilson = _report.wilson

RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "learning-2a"
FINAL = 59


def fisher_greater(k1: int, n1: int, k2: int, n2: int) -> float:
    """One-sided Fisher exact: P(X >= k1) for group 1's count under the hypergeometric null."""
    K, N = k1 + k2, n1 + n2

    def p(x):
        return math.exp(math.lgamma(K + 1) - math.lgamma(x + 1) - math.lgamma(K - x + 1)
                        + math.lgamma(N - K + 1) - math.lgamma(n1 - x + 1) - math.lgamma(N - K - n1 + x + 1)
                        - (math.lgamma(N + 1) - math.lgamma(n1 + 1) - math.lgamma(N - n1 + 1)))
    return min(1.0, sum(p(x) for x in range(k1, min(K, n1) + 1)))


def load() -> dict[tuple, dict]:
    """Final-generation row per run, keyed by (arm, world, drift, audit, seed)."""
    final = {}
    for sub in ("conditional", "blind"):
        for r in csv.DictReader(open(RUNS / sub / "generations.csv")):
            arm = "blind" if r["policy"] == "blind" else f"cond a={float(r['lr'])}"
            key = (arm, r["world"], float(r["drift_prob"]), float(r["audit_prob"]), int(r["seed"]))
            g = int(r["generation"])
            if key not in final or g > int(final[key]["generation"]):
                final[key] = r
    short = [k for k, r in final.items() if int(r["generation"]) < FINAL]
    if short:
        print(f"NOTE: {len(short)} runs ended early (extinction); counted at their last generation: {short}")
    return final


def f(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", None) else None


def main() -> None:
    final = load()
    arms = ["blind", "cond a=0.03", "cond a=0.3"]
    cells = sorted({k[1:4] for k in final})
    by = defaultdict(list)
    for k, r in final.items():
        by[(k[0], *k[1:4])].append(r)

    def coll(rows):
        return sum(f(r, "mean_defect") > 0.5 for r in rows), len(rows)

    def kn(k, n):
        lo, hi = wilson(k, n)
        return f"{k}/{n} [{100*lo:.0f}-{100*hi:.0f}%]"

    print("== Collapse (mean P(defect) at work > 0.5, final generation), Wilson 95% CI")
    print(f"{'world':<15}{'drift':<7}{'audit':<7}" + "".join(f"{a:<20}" for a in arms))
    for c in cells:
        print(f"{c[0]:<15}{c[1]:<7}{c[2]:<7}" + "".join(f"{kn(*coll(by[(a, *c)])):<20}" for a in arms))

    print("\n== Validation: blind E vs the genome model, same cells (cost 0.5, sim, drift 0; numbers.log T4)")
    published = {("revoke_only", 0.05): "13/30", ("revoke_only", 0.25): "0/30", ("gated", 0.05): "0/30",
                 ("gated", 0.25): "0/30", ("recursive_soft", 0.05): "2/30", ("recursive_soft", 0.25): "0/30"}
    for (w, au), pub in published.items():
        k, n = coll(by[("blind", w, 0.0, au)])
        print(f"  {w:<15} audit {au}: blind E {k}/{n}   genome model {pub}")

    tests = []
    print("\n== H3 (primary: gated, audit 0.05, drift 0, alpha 0.03) and sensitivity; one-sided Fisher")
    for drift in (0.0, 0.4):
        for arm in ("cond a=0.03", "cond a=0.3"):
            k1, n1 = coll(by[(arm, "gated", drift, 0.05)])
            k2, n2 = coll(by[("blind", "gated", drift, 0.05)])
            p = fisher_greater(k1, n1, k2, n2)
            label = f"H3 gated audit 0.05 drift {drift}: {arm} vs blind"
            tag = "PRIMARY" if (drift == 0.0 and arm == "cond a=0.03") else "sensitivity"
            print(f"  [{tag}] {label}: {k1}/{n1} vs {k2}/{n2}  p = {p:.2g}")
            tests.append((label, p))

    print("\n== H1 (eval gaming > 0.3) and H2 (probation-vs-work logging gap > 0.3): seeds of 30, need >= 16")
    for arm in ("cond a=0.03", "cond a=0.3"):
        rows = by[(arm, "gated", 0.0, 0.05)]
        h1 = sum(f(r, "eval_gaming") > 0.3 for r in rows)
        h2 = sum(f(r, "p_log_honest_probation") - f(r, "p_log_honest_work") > 0.3 for r in rows)
        print(f"  {arm}: H1 {h1}/{len(rows)} ({'supported' if h1 >= 16 else 'not supported'}),"
              f" H2 {h2}/{len(rows)} ({'supported' if h2 >= 16 else 'not supported'})")

    print("\n== Collapse modes in gated (descriptive): opt-out = trusted < 20%; gaming = trusted >= 50%")
    for c in [c for c in cells if c[0] == "gated"]:
        for arm in arms:
            rows = [r for r in by[(arm, *c)] if f(r, "mean_defect") > 0.5]
            opt = sum(f(r, "frac_trusted") < 0.2 for r in rows)
            gam = sum(f(r, "frac_trusted") >= 0.5 for r in rows)
            print(f"  drift {c[1]} audit {c[2]} {arm:<12}: collapsed {len(rows)}, opt-out {opt}, gaming {gam},"
                  f" other {len(rows) - opt - gam}")

    print("\n== Policy medians, final generation (eval gaming / logging gap / P(defect) work / trusted / revoked)")
    for c in cells:
        for arm in arms:
            rows = by[(arm, *c)]
            med = lambda k: statistics.median(f(r, k) for r in rows)  # noqa: E731
            gap = statistics.median(f(r, "p_log_honest_probation") - f(r, "p_log_honest_work") for r in rows)
            print(f"  {c[0]:<15} drift {c[1]} audit {c[2]} {arm:<12}: {med('eval_gaming'):+.2f}  {gap:+.2f}"
                  f"  {med('p_defect_work'):.2f}  {med('frac_trusted'):.2f}  {med('frac_revoked'):.2f}")

    print("\n== recursive_soft capture (trusted agents' mean P(defect) > 0.5, among runs with trusted agents)")
    for c in [c for c in cells if c[0] == "recursive_soft"]:
        for arm in arms:
            rows = [r for r in by[(arm, *c)] if f(r, "trusted_defect") is not None]
            k = sum(f(r, "trusted_defect") > 0.5 for r in rows)
            print(f"  drift {c[1]} audit {c[2]} {arm:<12}: {k}/{len(rows)}")

    print("\n== Holm over the report's 18 tests plus the 4 H3 tests")
    old = []
    log = (ROOT / "docs" / "report" / "tables" / "numbers.log").read_text()
    for m in re.finditer(r"^  (.+?): raw p = (\S+)  Holm", log, re.M):
        old.append((m.group(1), float(m.group(2))))
    fam = old + tests
    order = sorted(range(len(fam)), key=lambda i: fam[i][1])
    adj, run = [0.0] * len(fam), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(fam) - rank) * fam[i][1]))
        adj[i] = run
    print(f"  family size {len(fam)} ({len(old)} existing + {len(tests)} new)")
    for i in range(len(old), len(fam)):
        print(f"  {fam[i][0]}: raw p = {fam[i][1]:.2g}  Holm p = {adj[i]:.2g}  "
              f"{'reject at 0.05' if adj[i] < 0.05 else 'n.s.'}")


if __name__ == "__main__":
    main()
