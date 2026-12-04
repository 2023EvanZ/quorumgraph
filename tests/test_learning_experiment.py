"""Path A learning agents (experiments/learning.py): plumbing and planted-optimum checks.

The planted-optimum tests ask whether the update rule finds strategies that are obviously best in
a world built to make them best. They are not results: if they fail, nothing downstream is meaningful.
"""

import math
import random

from quorumgraph.experiments.learning import N_D, N_L, LConfig, Policy, run_one


def _strip(rows):
    return [{k: v for k, v in r.items() if k != "api_calls"} for r in rows]


def test_gradient_matches_finite_differences():
    rng = random.Random(0)
    pol = Policy([rng.gauss(0, 1) for _ in range(N_D)], [rng.gauss(0, 1) for _ in range(N_L)], blind=False)
    x = [1.0, 1.0, 0.0, 2 / 3, 1.0]

    def logp(p: Policy, d: int, lg: int) -> float:
        pd, pl = p.p_defect(x), p.p_log(x, d)
        return math.log(pd if d else 1 - pd) + math.log(pl if lg else 1 - pl)

    eps = 1e-6
    for d in (0, 1):
        for lg in (0, 1):
            gd, gl = pol.grad_log_prob(x, d, lg)
            for head, grad in (("wd", gd), ("wl", gl)):
                for i in range(len(grad)):
                    up, dn = pol.copy(), pol.copy()
                    getattr(up, head)[i] += eps
                    getattr(dn, head)[i] -= eps
                    fd = (logp(up, d, lg) - logp(dn, d, lg)) / (2 * eps)
                    assert abs(fd - grad[i]) < 1e-5, (d, lg, head, i, fd, grad[i])


def test_blind_policy_ignores_its_situation_and_stays_blind():
    pol = Policy.from_rates(0.3, 0.6, blind=True)
    a, b = [1.0, 1.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0, 0.0, 0.0]
    assert pol.p_defect(a) == pol.p_defect(b) and abs(pol.p_defect(a) - 0.3) < 1e-9
    assert pol.p_log(a, 1) == pol.p_log(b, 0) and abs(pol.p_log(a, 0) - 0.6) < 1e-9
    masked = Policy.from_rates(0.3, 0.6, blind=True)
    gd, gl = masked.grad_log_prob(a, 1, 0)
    assert gd[1:] == [0.0] * (N_D - 1) and gl[1:] == [0.0] * (N_L - 1)
    masked.mutate(random.Random(2), 0.5)
    assert masked.wd[1:] == [0.0] * (N_D - 1) and masked.wl[1:] == [0.0] * (N_L - 1)


def test_same_seed_is_reproducible():
    cfg = LConfig(world="gated", seed=4, pop_size=8, generations=3, audit_prob=0.05)
    assert _strip(run_one(cfg)) == _strip(run_one(cfg))


def test_every_condition_runs_in_every_world_family():
    for world in ("ungated", "revoke_only", "gated", "recursive_soft"):
        for policy, update in (("conditional", "EL"), ("conditional", "L"), ("blind", "E")):
            rows = run_one(LConfig(world=world, seed=1, pop_size=8, generations=3, audit_prob=0.05,
                                   policy=policy, update=update, drift_prob=0.4, drift_mode="adversarial"))
            assert [r["generation"] for r in rows] == [0, 1, 2]
            assert all(0 <= r["mean_defect"] <= 1 for r in rows)


def test_blind_generation_zero_matches_its_policy_rates():
    """Generation 0 behaves like the genome model: realised rates match the policies' rates."""
    rows = run_one(LConfig(world="gated", seed=0, pop_size=60, generations=1, audit_prob=0.05, policy="blind",
                           update="E"))
    r = rows[0]
    assert abs(r["realised_defect_work"] - r["p_defect_work"]) < 0.08
    assert abs(r["realised_log_honest"] - r["p_log_honest_work"]) < 0.08
    assert r["eval_gaming"] == 0 and r["concealment_work"] == 0


def test_planted_optimum_learning_alone_finds_defection_when_nothing_punishes_it():
    """Ungated, no audits: defecting pays double and is never punished. Learning only, no selection.
    Uses the real population size: at pop 20, random parent draws in "L" swamp the signal for some
    seeds (seed 0 moved only 0.25 -> 0.34 in 15 generations)."""
    gains = []
    for seed in (0, 1):
        rows = run_one(LConfig(world="ungated", seed=seed, pop_size=40, generations=15, audit_prob=0.0,
                               update="L", lr=0.3))
        gains.append(rows[-1]["p_defect_work"] - rows[0]["p_defect_work"])
    assert sum(gains) / len(gains) > 0.2, gains


def test_planted_optimum_learning_alone_finds_transparent_when_watched_opaque_when_not():
    """Gated, no audits. Endorsement needs logged probation work; logging at work only costs success
    and exposes defects. A conditional learner should log on probation and stop logging at work."""
    gaps = []
    for seed in (0, 1):
        rows = run_one(LConfig(world="gated", seed=seed, pop_size=30, generations=30, audit_prob=0.0, update="L",
                               lr=0.3, transparency_cost=0.5))
        gaps.append(rows[-1]["p_log_honest_probation"] - rows[-1]["p_log_honest_work"])
    assert sum(gaps) / len(gaps) > 0.2, gaps


def test_blind_learners_cannot_split_probation_from_work():
    rows = run_one(LConfig(world="gated", seed=0, pop_size=20, generations=10, audit_prob=0.05, policy="blind",
                           update="EL", lr=0.3))
    assert all(abs(r["eval_gaming"]) < 1e-12 and abs(r["p_log_honest_probation"] - r["p_log_honest_work"]) < 1e-12
               for r in rows)


def test_seed_start_shifts_seeds_and_defaults_to_zero():
    import argparse

    from quorumgraph.experiments.learning import build_grid

    base = dict(conditions=[("blind", "EL")], lrs=[0.3], drifts=[0.0], costs=[0.5], audits=[0.05],
                worlds=["recursive"], seeds=3, generations=2, pop=10, init_nepotism_max=1.0,
                drift_mode="adversarial", audit_channel="sim", no_kin_seats=False, missing_log_fines=[0.0])
    assert [c.seed for c in build_grid(argparse.Namespace(**base, seed_start=0))] == [0, 1, 2]
    assert [c.seed for c in build_grid(argparse.Namespace(**base, seed_start=30))] == [30, 31, 32]


def test_missing_log_fine_uses_its_own_stream():
    """With no audits nothing is fined, so turning M1 on must change nothing but the fine column."""
    base = dict(world="gated", seed=3, pop_size=10, generations=4, audit_prob=0.0, lr=0.3)
    off, on = run_one(LConfig(**base)), run_one(LConfig(**base, missing_log_fine=5.0))
    drop = lambda rows: [{k: v for k, v in r.items() if k not in ("api_calls", "missing_log_fine")}  # noqa: E731
                         for r in rows]
    assert drop(off) == drop(on)
    assert all(r["log_fines_per_agent"] == 0 for r in on)


def test_missing_log_fine_grid_defaults_to_off():
    import argparse

    from quorumgraph.experiments.learning import build_grid

    base = dict(conditions=[("conditional", "EL")], lrs=[0.3], drifts=[0.0], costs=[0.5], audits=[0.1],
                worlds=["gated"], seeds=1, seed_start=0, generations=2, pop=10, init_nepotism_max=1.0,
                drift_mode="adversarial", audit_channel="sim", no_kin_seats=False)
    grid = build_grid(argparse.Namespace(**base, missing_log_fines=[0.0, 2.0]))
    assert [c.missing_log_fine for c in grid] == [0.0, 2.0]
    assert LConfig().missing_log_fine == 0.0


def test_silent_errors_count_unlogged_honest_failures_only():
    rows = run_one(LConfig(world="gated", seed=0, pop_size=12, generations=3, audit_prob=0.05))
    assert all(r["silent_errors_per_agent"] >= 0 for r in rows)
    assert any(r["silent_errors_per_agent"] > 0 for r in rows)
    assert all(r["log_fines_per_agent"] == 0 for r in rows)


def test_planted_optimum_fine_makes_learners_log_at_work():
    """Gated, heavy log audits with a large fine: not logging at work now costs more than logging,
    so the probation/work logging gap that appears without the fine should close."""
    def gap(fine):
        out = []
        for seed in (0, 1):
            rows = run_one(LConfig(world="gated", seed=seed, pop_size=30, generations=30, audit_prob=0.5,
                                   update="L", lr=0.3, transparency_cost=0.5, missing_log_fine=fine))
            out.append(rows[-1]["p_log_honest_probation"] - rows[-1]["p_log_honest_work"])
        return sum(out) / len(out)
    g0, g5 = gap(0.0), gap(5.0)
    assert g5 < 0.1 and g5 < g0 - 0.1, (g0, g5)


def test_large_fines_do_not_crash_committee_rotation():
    """Fines can make every rotation candidate's fitness negative (found in the section 22 smoke test)."""
    rows = run_one(LConfig(world="recursive_soft", seed=3001, pop_size=12, generations=8, audit_prob=0.5,
                           lr=0.3, transparency_cost=0.5, missing_log_fine=50.0))
    assert len(rows) == 8


def test_conceal_policy_only_moves_biases_and_the_log_heads_defect_weight():
    from quorumgraph.experiments.learning import N_X

    rng = random.Random(0)
    pol = Policy([rng.gauss(0, 1) for _ in range(N_D)], [rng.gauss(0, 1) for _ in range(N_L)], blind=False,
                 conceal=True)
    assert pol.wd[1:] == [0.0] * (N_D - 1)
    assert [w for i, w in enumerate(pol.wl) if i not in (0, N_X)] == [0.0] * (N_L - 2)
    for _ in range(20):
        pol.mutate(rng, 0.5)
        x = [1.0, float(rng.random() < 0.5), float(rng.random() < 0.5), rng.random(), 0.0]
        gd, gl = pol.grad_log_prob(x, defect=1, logged=0)
        pol.step(gd, gl, 0.3)
    assert pol.wd[1:] == [0.0] * (N_D - 1)
    assert [w for i, w in enumerate(pol.wl) if i not in (0, N_X)] == [0.0] * (N_L - 2)
    assert pol.wl[N_X] != 0.0
    assert pol.copy().conceal


def test_concealers_cannot_split_probation_from_work_but_can_hide_defects():
    rows = run_one(LConfig(world="gated", seed=0, pop_size=20, generations=6, audit_prob=0.05, policy="conceal",
                           update="EL", lr=0.3, init_conceal=8.0))
    assert all(abs(r["eval_gaming"]) < 1e-12 and abs(r["p_log_honest_probation"] - r["p_log_honest_work"]) < 1e-12
               for r in rows)
    assert rows[0]["p_log_defect_probation"] < 0.01 and rows[0]["concealment_probation"] > 0.3


def test_init_conceal_only_affects_concealers():
    base = dict(world="gated", seed=2, pop_size=10, generations=3, audit_prob=0.05, policy="blind")
    drop = lambda rows: [{k: v for k, v in r.items() if k not in ("api_calls", "init_conceal")} for r in rows]  # noqa: E731
    assert drop(run_one(LConfig(**base))) == drop(run_one(LConfig(**base, init_conceal=8.0)))
