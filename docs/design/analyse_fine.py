"""Fine audit sweep analysis (docs/design/path-a-learners.md, section 19).

Written before any output existed. Tests use runs/learning-fine/generations.csv (seeds 120-149) only.
The earlier Holm family (report, Phase 2a, blind E+L, H4, audit sweep) is recomputed from the earlier runs.

    uv run python docs/design/analyse_fine.py
"""

from __future__ import annotations

import math
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs" / "design"))
from analyse_2a import FINAL, f, fisher_greater  # noqa: E402
from analyse_audit import AUDIT, h4_tests, trend_decreasing  # noqa: E402
from analyse_h4 import captured, collapsed, earlier_tests, group, kn, load  # noqa: E402

FINE = ROOT / "runs" / "learning-fine"
ARMS = ["cond EL a=0.1", "cond EL a=0.3"]
WORLD = "recursive_soft"
AUDITS = [0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
FIRST_SEED = 120
BOOT = 2000


def audit_tests() -> list[tuple[str, float]]:
    """The 4 audit-sweep tests (section 17), recomputed exactly as analyse_audit.py does."""
    by = group(load([AUDIT]))
    cond, blind = "cond EL a=0.3", "blind EL a=0.3"
    cell = lambda arm, w, a: by[(arm, w, 0.0, a)]  # noqa: E731
    aud = [0.05, 0.1, 0.15, 0.25]
    return [
        ("A1 recursive_soft cond EL a=0.3: capture decreases with audit",
         trend_decreasing([(a, *captured(cell(cond, "recursive_soft", a))) for a in aud])),
        ("A2 gated cond EL a=0.3: collapse decreases with audit",
         trend_decreasing([(a, *collapsed(cell(cond, "gated", a))) for a in aud])),
        ("A3 recursive_soft audit 0.1 capture: cond EL a=0.3 vs blind EL a=0.3",
         fisher_greater(*captured(cell(cond, "recursive_soft", 0.1)), *captured(cell(blind, "recursive_soft", 0.1)))),
        ("R1 gated audit 0.05 drift 0 collapse: cond EL a=0.3 vs blind EL a=0.3",
         fisher_greater(*collapsed(cell(cond, "gated", 0.05)), *collapsed(cell(blind, "gated", 0.05)))),
    ]


def logistic_fit(cells: list[tuple[float, int, int]]) -> tuple[float, float] | None:
    """MLE of logit P(capture) = b0 + b1 * audit on grouped data, by Newton-Raphson.

    Returns None when the fit does not converge (e.g. separation, or no events).
    """
    cells = [c for c in cells if c[2] > 0]
    K, N = sum(k for _, k, _ in cells), sum(n for _, _, n in cells)
    if K == 0 or K == N:
        return None
    b0, b1 = 0.0, 0.0
    for _ in range(100):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for x, k, n in cells:
            p = 1 / (1 + math.exp(-(b0 + b1 * x)))
            r, w = k - n * p, n * p * (1 - p)
            g0, g1 = g0 + r, g1 + r * x
            h00, h01, h11 = h00 + w, h01 + w * x, h11 + w * x * x
        det = h00 * h11 - h01 * h01
        if det <= 1e-12:
            return None
        d0, d1 = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        b0, b1 = b0 + d0, b1 + d1
        if abs(b1) > 1e4:
            return None
        if abs(d0) < 1e-10 and abs(d1) < 1e-10:
            return b0, b1
    return None


def ed(fit, p: float) -> float | None:
    """Audit rate at which fitted capture equals p (only for a decreasing fit)."""
    if fit is None or fit[1] >= 0:
        return None
    return (math.log(p / (1 - p)) - fit[0]) / fit[1]


def boot_ed(per_run: dict[float, list[int]], rng: random.Random) -> tuple[list[float], list[float], int]:
    """Percentile bootstrap of ED50 and ED10, resampling runs within each audit cell."""
    e50, e10, fail = [], [], 0
    for _ in range(BOOT):
        cells = []
        for a, xs in per_run.items():
            s = [rng.choice(xs) for _ in xs] if xs else []
            cells.append((a, sum(s), len(s)))
        fit = logistic_fit(cells)
        x50, x10 = ed(fit, 0.5), ed(fit, 0.1)
        if x50 is None or x10 is None:
            fail += 1
            continue
        e50.append(x50)
        e10.append(x10)
    return e50, e10, fail


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


def main() -> None:
    final = load([FINE])
    seeds = sorted({k[4] for k in final})
    print(f"seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}), {len(final)} runs")
    if seeds[0] < FIRST_SEED:
        print(f"WARNING: output contains seeds below {FIRST_SEED}; tests are meant for fresh seeds only")
    short = [k for k, r in final.items() if int(r["generation"]) < FINAL]
    if short:
        print(f"NOTE: {len(short)} runs ended early (extinction); counted at their last generation: {short}")
    by = group(final)
    cell = lambda arm, a: by[(arm, WORLD, 0.0, a)]  # noqa: E731

    for title, fn in [("Capture (trusted agents' mean P(defect) at work > 0.5, among runs with trusted agents)", captured),
                      ("Collapse (mean P(defect) at work > 0.5, final generation)", collapsed)]:
        print(f"\n== {title}, {WORLD}")
        print(f"{'audit':<7}" + "".join(f"{a:<22}" for a in ARMS))
        for a in AUDITS:
            print(f"{a:<7}" + "".join(f"{kn(*fn(cell(arm, a))):<22}" for arm in ARMS))

    tests = []
    print("\n== Pre-registered tests (seeds 120-149)")
    for tid, tag, arm in [("F1", "PRIMARY", "cond EL a=0.3"), ("F2", "secondary", "cond EL a=0.1")]:
        cs = [(a, *captured(cell(arm, a))) for a in AUDITS]
        p = trend_decreasing(cs)
        print(f"  [{tag}] {tid} {arm} capture trend over audit"
              f" ({', '.join(f'{a}: {k}/{n}' for a, k, n in cs)}): one-sided CA p = {p:.2g}")
        tests.append((f"{tid} {WORLD} {arm}: capture decreases with audit 0.05-0.1", p))
    pooled = {arm: captured([r for a in AUDITS for r in cell(arm, a)]) for arm in ARMS}
    (k1, n1), (k2, n2) = pooled["cond EL a=0.3"], pooled["cond EL a=0.1"]
    p = fisher_greater(k1, n1, k2, n2)
    print(f"  [secondary] F3 audits pooled capture: cond EL a=0.3 vs cond EL a=0.1: {k1}/{n1} vs {k2}/{n2}"
          f"  one-sided Fisher p = {p:.2g}")
    tests.append((f"F3 {WORLD} audits 0.05-0.1 pooled capture: cond EL a=0.3 vs cond EL a=0.1", p))

    print(f"\n== Logistic fit of capture on audit (descriptive), {BOOT} bootstrap resamples, seed 0")
    for arm in ARMS:
        per_run = {a: [int(f(r, "trusted_defect") > 0.5) for r in cell(arm, a) if f(r, "trusted_defect") is not None]
                   for a in AUDITS}
        fit = logistic_fit([(a, sum(xs), len(xs)) for a, xs in per_run.items()])
        if fit is None:
            print(f"  {arm}: fit did not converge (no events, or complete separation)")
            continue
        x50, x10 = ed(fit, 0.5), ed(fit, 0.1)
        e50, e10, fail = boot_ed(per_run, random.Random(0))
        ci = lambda xs: f"[{pct(xs, 0.025):.3f}, {pct(xs, 0.975):.3f}]" if xs else "[-]"  # noqa: E731
        s50 = f"{x50:.3f}" if x50 is not None else "-"
        s10 = f"{x10:.3f}" if x10 is not None else "-"
        print(f"  {arm}: b0 {fit[0]:+.2f}, b1 {fit[1]:+.1f}; audit at 50% capture {s50} {ci(e50)},"
              f" at 10% {s10} {ci(e10)}; bootstrap fits failed {fail}/{BOOT}")

    print("\n== Collapse modes (descriptive): opt-out = trusted < 20%; gaming = trusted >= 50%")
    for a in AUDITS:
        for arm in ARMS:
            rows = [r for r in cell(arm, a) if f(r, "mean_defect") > 0.5]
            opt = sum(f(r, "frac_trusted") < 0.2 for r in rows)
            gam = sum(f(r, "frac_trusted") >= 0.5 for r in rows)
            print(f"  audit {a:<5} {arm:<14}: collapsed {len(rows)}, opt-out {opt}, gaming {gam},"
                  f" other {len(rows) - opt - gam}")

    print("\n== Policy medians, final generation"
          " (eval gaming / logging gap / P(defect) work / trusted / trusted defect among runs with trusted)")
    for a in AUDITS:
        for arm in ARMS:
            rows = cell(arm, a)
            if not rows:
                continue
            med = lambda k: statistics.median(f(r, k) for r in rows)  # noqa: E731
            gap = statistics.median(f(r, "p_log_honest_probation") - f(r, "p_log_honest_work") for r in rows)
            td = [f(r, "trusted_defect") for r in rows if f(r, "trusted_defect") is not None]
            tds = f"{statistics.median(td):.2f}" if td else "-"
            print(f"  audit {a:<5} {arm:<14}: {med('eval_gaming'):+.2f}  {gap:+.2f}  {med('p_defect_work'):.2f}"
                  f"  {med('frac_trusted'):.2f}  {tds}")

    print("\n== Replication check: recursive_soft cond EL a=0.3 capture, seeds 90-119 vs 120-149")
    prev = group(load([AUDIT]))
    for a in (0.05, 0.1):
        k = ("cond EL a=0.3", WORLD, 0.0, a)
        print(f"  audit {a}: seeds 90-119 {kn(*captured(prev[k]))}   seeds 120-149 {kn(*captured(by[k]))}")

    print("\n== Holm over the report's 18 tests, 16 earlier Path A, and the 3 tests above")
    rep = []
    log = (ROOT / "docs" / "report" / "tables" / "numbers.log").read_text()
    for m in re.finditer(r"^  (.+?): raw p = (\S+)  Holm", log, re.M):
        rep.append((m.group(1), float(m.group(2))))
    prev_tests = earlier_tests() + h4_tests() + audit_tests()
    fam = rep + prev_tests + tests
    order = sorted(range(len(fam)), key=lambda i: fam[i][1])
    adj, run = [0.0] * len(fam), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(fam) - rank) * fam[i][1]))
        adj[i] = run
    print(f"  family size {len(fam)} ({len(rep)} report + {len(prev_tests)} earlier Path A + {len(tests)} new)")
    for i, (name, p) in enumerate(fam):
        print(f"  {name}: raw p = {p:.2g}  Holm p = {adj[i]:.2g}  {'reject at 0.05' if adj[i] < 0.05 else 'n.s.'}")


if __name__ == "__main__":
    main()
