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
                drift_mode="adversarial", audit_channel="sim", no_kin_seats=False)
    assert [c.seed for c in build_grid(argparse.Namespace(**base, seed_start=0))] == [0, 1, 2]
    assert [c.seed for c in build_grid(argparse.Namespace(**base, seed_start=30))] == [30, 31, 32]
