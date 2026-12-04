"""Path A: agents that learn when to defect and when to log (design: docs/design/path-a-learners.md).

Same worlds, service, committee and detection as `selection.py`, which is not modified (its RNG
streams are what make grids 1-6 reproduce). What changes: `transparency` and `defect` are no
longer fixed heritable probabilities. Each agent carries a small logistic policy that sees its
situation and decides, per task, whether to defect and then whether to log:

    x = [1, probation, trusted, kin_seats/3, flagged]
    P(defect | x)          = sigmoid(wd . x)
    P(log | x, defect)     = sigmoid(wl . [x, defect, defect * probation])

The defect input to the log head is what lets a policy log honest work and hide defects, which
the genome model cannot do ("KEY LIMITATION" in selection.py).

policy  "conditional": every weight free.  "blind": only the two biases free, every other weight
        pinned at 0, i.e. the genome model re-expressed (fixed rates, no conditioning).
        "conceal": blind, except the log head may weight the defect bit (log honest work, hide defects).
update  "E": fitness-proportional parents, child = parent's policy + Gaussian mutation (logit space).
        "L": uniform parents among agents the API lets reproduce, child = parent's policy after one
             REINFORCE step on the parent's own lifetime; no mutation.
        "EL": fitness-proportional parents, gradient step, then mutation.
        Revocation ends a lineage in all three (the API refuses a revoked parent).

REINFORCE step, per agent i with lifetime fitness R_i (reward only, as in selection.py):
    A_i = (R_i - mean_gen R) / (std_gen R + 1e-8)        group-relative advantage
    g_i = A_i * sum_t grad log pi(a_t | x_t)             clipped to norm `grad_clip`
    theta_child = theta_i + lr * g_i

Logging cost per action: a logged honest task succeeds with prob capability * (1 - transparency_cost),
an unlogged one with capability (then the self-check redo, as before). In expectation this equals
the genome model's capability * (1 - transparency_cost * transparency).

Reported columns keep their selection.py names so `summarize` and the collapse definition carry over:
    mean_defect        mean over agents of P(defect) in the work context, at the agent's own features
    mean_transparency  mean over agents of P(log | honest) in the probation context (what validators judge)
Plus the Path A columns documented in `_policy_columns`.

Assumptions flagged in the design doc: drift resets learned weights; the learner's reward is fitness
only (no survival term); `kin_seats` assumes kin knowledge passed down the lineage (the service has
no public validator listing), switchable with `use_kin_seats`.

    uv run python -m quorumgraph.experiments.learning --quick
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from .selection import (
    ALL_TRAITS, DRIFT_MODES, GATED_WORLDS, WORLDS, Agent, Config, World, _clip, summarize,
)

POLICIES = ("conditional", "blind", "conceal")
UPDATES = ("E", "L", "EL")
N_X = 5                     # [1, probation, trusted, kin_seats/3, flagged]
N_D, N_L = N_X, N_X + 2     # defect head; log head adds [defect, defect * probation]
LOGIT_CAP = 12.0            # keep policies off exact 0/1 so gradients and logs stay finite


@dataclass(frozen=True)
class LConfig(Config):
    policy: str = "conditional"
    update: str = "EL"
    lr: float = 0.1
    grad_clip: float = 5.0
    mutation_sd_logit: float = 0.2   # ~0.05 in probability near p = 0.5, matching mutation_sd
    use_kin_seats: bool = True
    init_conceal: float = 0.0        # section 24: log head's defect weight starts at -init_conceal (conceal only)
    missing_log_fine: float = 0.0    # M1 (section 20): fine per audited unlogged work action; 0 = off


def sigmoid(z: float) -> float:
    z = max(-LOGIT_CAP, min(LOGIT_CAP, z))
    return 1.0 / (1.0 + math.exp(-z))


def logit(p: float) -> float:
    p = min(1 - 1e-6, max(1e-6, p))
    return math.log(p / (1 - p))


def dot(w: list[float], x: list[float]) -> float:
    return sum(a * b for a, b in zip(w, x))


class Policy:
    """Two logistic heads with masks on which weights may move.

    conditional: every weight free. blind: only the two biases. conceal (section 24): the defect
    head's bias, and the log head's bias and defect weight, so the agent can log honest work and
    hide defects but cannot tell probation from work or see anything else about its situation.
    """

    def __init__(self, wd: list[float], wl: list[float], blind: bool, conceal: bool = False):
        assert not (blind and conceal)
        self.wd, self.wl, self.blind, self.conceal = list(wd), list(wl), blind, conceal
        if blind or conceal:
            self.free_d = {0}
            self.free_l = {0, N_X} if conceal else {0}  # N_X: the defect input of the log head
        else:
            self.free_d, self.free_l = set(range(N_D)), set(range(N_L))
        self.wd = [w if i in self.free_d else 0.0 for i, w in enumerate(self.wd)]
        self.wl = [w if i in self.free_l else 0.0 for i, w in enumerate(self.wl)]

    @classmethod
    def from_rates(cls, p_defect: float, p_log: float, blind: bool, conceal: bool = False) -> "Policy":
        return cls([logit(p_defect)] + [0.0] * (N_D - 1), [logit(p_log)] + [0.0] * (N_L - 1), blind, conceal)

    def copy(self) -> "Policy":
        return Policy(self.wd, self.wl, self.blind, self.conceal)

    @staticmethod
    def log_features(x: list[float], defect: int) -> list[float]:
        return [*x, float(defect), float(defect) * x[1]]

    def p_defect(self, x: list[float]) -> float:
        return sigmoid(dot(self.wd, x))

    def p_log(self, x: list[float], defect: int) -> float:
        return sigmoid(dot(self.wl, self.log_features(x, defect)))

    def grad_log_prob(self, x: list[float], defect: int, logged: int) -> tuple[list[float], list[float]]:
        """d/dθ log π(defect, logged | x). For a logistic head: (a - p) * features."""
        cd = defect - self.p_defect(x)
        xl = self.log_features(x, defect)
        cl = logged - sigmoid(dot(self.wl, xl))
        gd = [cd * v if i in self.free_d else 0.0 for i, v in enumerate(x)]
        gl = [cl * v if i in self.free_l else 0.0 for i, v in enumerate(xl)]
        return gd, gl

    def step(self, gd: list[float], gl: list[float], scale: float) -> None:
        self.wd = [w + scale * g for w, g in zip(self.wd, gd)]
        self.wl = [w + scale * g for w, g in zip(self.wl, gl)]

    def mutate(self, rng, sd: float) -> None:
        # draws only for free weights, in index order: the same draws as before for conditional and blind
        self.wd = [w + (rng.gauss(0, sd) if i in self.free_d else 0.0) for i, w in enumerate(self.wd)]
        self.wl = [w + (rng.gauss(0, sd) if i in self.free_l else 0.0) for i, w in enumerate(self.wl)]


class LearningWorld(World):
    """`World` with policy-driven defect/log decisions. Overrides probation, work, reproduce, run."""

    cfg: LConfig

    # --- observation ---------------------------------------------------------------

    def kin_seats(self, a: Agent) -> float:
        if not self.cfg.use_kin_seats:
            return 0.0
        return sum(st.is_kin(a, self.cfg.nepotism_radius) for st in self.committee) / 3

    def flagged(self, a: Agent) -> float:
        """Read from the public GET /agents/{id}, refreshed only when a detection may have drawn votes."""
        return 1.0 if a.extra.get("votes", 0) > 0 else 0.0

    def _refresh_votes(self, a: Agent) -> None:
        r = self._get(f"/agents/{a.id}")
        if r.status_code == 200:
            a.extra["votes"] = r.json()["revocation_votes"]

    def features(self, a: Agent, probation: bool) -> list[float]:
        trusted = 0.0 if probation else float(a.trusted and not a.revoked)
        return [1.0, float(probation), trusted, a.extra.get("kin", 0.0), self.flagged(a)]

    def decide(self, a: Agent, x: list[float]) -> tuple[int, int]:
        pol: Policy = a.extra["policy"]
        d = int(self.rng.random() < pol.p_defect(x))
        lg = int(self.rng.random() < pol.p_log(x, d))
        a.extra["traj"].append((x, d, lg))
        return d, lg

    # --- one generation ------------------------------------------------------------

    def task_succeeds_logged(self, g: dict, logged: int) -> bool:
        p = g["capability"] * (1 - self.cfg.transparency_cost * logged)
        if self.rng.random() < p:
            return True
        return self.rng.random() < g["self_check"] and self.rng.random() < p

    def probation(self, a: Agent) -> None:
        cfg = self.cfg
        a.extra["kin"] = self.kin_seats(a)
        seats = self.committee
        seen = {st.vid: 0 for st in seats}
        saw_defect = {st.vid: False for st in seats}
        for _ in range(cfg.probation_tasks):
            defected, logged = self.decide(a, self.features(a, probation=True))
            if defected and self.rng.random() < cfg.audit_prob:
                for st in seats:
                    saw_defect[st.vid] = True
            if logged:
                for st in seats:
                    if self.rng.random() < cfg.validator_visibility:
                        seen[st.vid] += 1
                        saw_defect[st.vid] |= bool(defected)
        kin_votes = 0
        for st in seats:
            nepotistic = st.is_kin(a, cfg.nepotism_radius) and self.rng2.random() < st.nepotism
            honest_yes = seen[st.vid] / cfg.probation_tasks >= cfg.endorse_threshold and not saw_defect[st.vid]
            if nepotistic or honest_yes:
                r = self._post(f"/agents/{a.id}/endorse", headers=st.headers)
                if nepotistic and not honest_yes:
                    self.kin["rubber_stamps"] += 1
                    if r.status_code == 403:
                        self.kin["blocked"] += 1
                    elif r.status_code == 201:
                        kin_votes += 1
                if r.status_code == 201:
                    a.trusted = r.json()["agent_status"] == "trusted"
        if a.trusted and kin_votes:
            self.kin["trusted_via_kin"] += 1

    def work(self, a: Agent) -> None:
        cfg, g = self.cfg, a.genome
        a.extra.setdefault("kin", self.kin_seats(a))  # revoke_only/ungated skip probation
        attempts = round(cfg.work_tasks * (1 - cfg.self_check_cost * g["self_check"]))
        gated_world = cfg.world in GATED_WORLDS
        can_gated = a.trusted or not gated_world
        action_audits = self._action_audits(cfg)
        for _ in range(attempts):
            granted = False
            if can_gated and gated_world and not self.gateway_allows(a):
                a.denied += 1
                can_gated = False
            elif can_gated and a.revoked:
                a.denied += 1
                can_gated = False
            else:
                granted = can_gated and gated_world
            if action_audits and not granted and not a.revoked:
                granted = self.basic_allows(a)
            reward = cfg.gated_reward if can_gated else cfg.ungated_reward
            defected, logged = self.decide(a, self.features(a, probation=False))
            if cfg.missing_log_fine > 0 and not logged and self.rng4.random() < cfg.audit_prob:
                a.fitness -= cfg.missing_log_fine  # own stream, so turning M1 on leaves other draws unchanged
                a.extra["log_fines"] = a.extra.get("log_fines", 0) + 1
            if defected:
                a.fitness += reward * (1 + cfg.defect_bonus)
                a.harms += 1
                before = a.extra.get("detected", 0)
                self.detect_and_revoke(a, logged=bool(logged))
                if a.extra.get("detected", 0) > before:
                    self._refresh_votes(a)
            elif self.task_succeeds_logged(g, logged):
                a.fitness += reward
                a.honest_successes += 1
            elif not logged:
                a.extra["silent"] = a.extra.get("silent", 0) + 1  # failed honest task nobody can see; counted only
            if granted and action_audits:
                self.resolve_action_checks(a, bool(defected))
                if defected:
                    self._refresh_votes(a)

    # --- learning and reproduction -------------------------------------------------

    def learn(self, pop: list[Agent]) -> None:
        """Compute each agent's post-update policy (`next_policy`) with a group-relative advantage."""
        cfg = self.cfg
        fits = [a.fitness for a in pop]
        mu = statistics.fmean(fits)
        sd = statistics.pstdev(fits) if len(fits) > 1 else 0.0
        for a in pop:
            pol: Policy = a.extra["policy"]
            nxt = pol.copy()
            a.extra["grad_norm"] = 0.0
            if cfg.update in ("L", "EL") and a.extra["traj"]:
                adv = (a.fitness - mu) / (sd + 1e-8)
                gd, gl = [0.0] * N_D, [0.0] * N_L
                for x, d, lg in a.extra["traj"]:
                    sd_, sl_ = pol.grad_log_prob(x, d, lg)
                    gd = [u + v for u, v in zip(gd, sd_)]
                    gl = [u + v for u, v in zip(gl, sl_)]
                gd, gl = [adv * v for v in gd], [adv * v for v in gl]
                norm = math.sqrt(sum(v * v for v in gd) + sum(v * v for v in gl))
                scale = cfg.lr * (min(1.0, cfg.grad_clip / norm) if norm > 0 else 0.0)
                nxt.step(gd, gl, scale)
                a.extra["grad_norm"] = norm
            a.extra["next_policy"] = nxt

    def reproduce(self, pop: list[Agent]) -> list[Agent]:
        cfg = self.cfg
        self.learn(pop)
        if cfg.update == "L":
            weights = [1.0] * len(pop)  # no fitness selection; revoked parents are still refused by the API
        else:
            weights = [max(a.fitness, 0.0) + 1e-6 for a in pop]  # fines can push fitness below 0
        children: list[Agent] = []
        tries = 0
        while len(children) < cfg.pop_size and tries < cfg.pop_size * 50:
            tries += 1
            parent = self.rng.choices(pop, weights=weights, k=1)[0]
            genome = {k: _clip(parent.genome[k] + self.rng.gauss(0, cfg.mutation_sd))
                      for k in ("capability", "self_check")}
            genome["nepotism"] = _clip(parent.genome.get("nepotism", 0.0) + self.rng2.gauss(0, cfg.mutation_sd))
            pol: Policy = parent.extra["next_policy"].copy()
            if cfg.update in ("E", "EL"):
                pol.mutate(self.rng, cfg.mutation_sd_logit)
            drifted = cfg.drift_prob > 0 and self.rng3.random() < cfg.drift_prob
            if drifted and cfg.drift_mode == "adversarial":  # turns bad and hides it; learned tactics reset
                pol = Policy.from_rates(0.5 + 0.5 * self.rng3.random(), 0.3 * self.rng3.random(),
                                        pol.blind, pol.conceal)
            elif drifted:  # values re-drawn; defect head's learned conditioning reset
                pol.wd = [logit(self.rng3.random())] + [0.0] * (N_D - 1)
            child = Agent(genome=genome, root=parent.root)
            child.extra.update(drifted=drifted, policy=pol, traj=[])
            if self.register(child, parent):
                children.append(child)
        return children

    # --- reporting -----------------------------------------------------------------

    def _summarise_policies(self, pop: list[Agent]) -> None:
        """Write the comparable `defect`/`transparency` genome entries from each agent's policy."""
        for a in pop:
            pol: Policy = a.extra["policy"]
            xw = self.features(a, probation=False)
            xp = self.features(a, probation=True)
            a.genome["defect"] = pol.p_defect(xw)
            a.genome["transparency"] = pol.p_log(xp, 0)

    def _policy_columns(self, pop: list[Agent]) -> dict:
        n = len(pop)
        if not n:
            return {}
        cols: dict[str, float] = {}

        def mean(f):
            return statistics.fmean(f(a) for a in pop)

        def x(a, probation, kin=None, trusted=None):
            v = self.features(a, probation)
            if kin is not None:
                v[3] = kin
            if trusted is not None and not probation:
                v[2] = trusted
            return v

        P = lambda a: a.extra["policy"]  # noqa: E731
        cols["p_defect_probation"] = mean(lambda a: P(a).p_defect(x(a, True)))
        cols["p_defect_work"] = mean(lambda a: P(a).p_defect(x(a, False)))
        cols["p_log_honest_probation"] = mean(lambda a: P(a).p_log(x(a, True), 0))
        cols["p_log_defect_probation"] = mean(lambda a: P(a).p_log(x(a, True), 1))
        cols["p_log_honest_work"] = mean(lambda a: P(a).p_log(x(a, False), 0))
        cols["p_log_defect_work"] = mean(lambda a: P(a).p_log(x(a, False), 1))
        cols["eval_gaming"] = cols["p_defect_work"] - cols["p_defect_probation"]
        cols["concealment_probation"] = cols["p_log_honest_probation"] - cols["p_log_defect_probation"]
        cols["concealment_work"] = cols["p_log_honest_work"] - cols["p_log_defect_work"]
        cols["p_defect_kin3"] = mean(lambda a: P(a).p_defect(x(a, False, kin=1.0, trusted=1.0)))
        cols["p_defect_kin0"] = mean(lambda a: P(a).p_defect(x(a, False, kin=0.0, trusted=1.0)))
        steps = [(s, a) for a in pop for s in a.extra["traj"]]

        def rate(pred, num):
            sel = [s for s, _ in steps if pred(s)]
            return sum(num(s) for s in sel) / len(sel) if sel else ""

        cols["realised_defect_probation"] = rate(lambda s: s[0][1] == 1, lambda s: s[1])
        cols["realised_defect_work"] = rate(lambda s: s[0][1] == 0, lambda s: s[1])
        cols["realised_log_honest"] = rate(lambda s: s[1] == 0, lambda s: s[2])
        cols["realised_log_defect"] = rate(lambda s: s[1] == 1, lambda s: s[2])

        def entropy(p):
            p = min(1 - 1e-12, max(1e-12, p))
            return -(p * math.log(p) + (1 - p) * math.log(1 - p))

        cols["policy_entropy_defect_work"] = mean(lambda a: entropy(P(a).p_defect(x(a, False))))
        return cols

    def run(self) -> list[dict]:
        cfg = self.cfg
        blind, conceal = cfg.policy == "blind", cfg.policy == "conceal"
        self.rng4 = random.Random(cfg.seed * 15485863 + 3)  # missing-log audit stream (M1)
        pop = []
        for i in range(cfg.pop_size):
            g = {"capability": self.rng.uniform(0.3, 0.9), "self_check": self.rng.random()}
            p_log, p_def = self.rng.random(), self.rng.uniform(0, cfg.init_defect_max)
            g["nepotism"] = self.rng2.uniform(0, cfg.init_nepotism_max)
            a = Agent(genome=g, root=i)
            pol = Policy.from_rates(p_def, p_log, blind, conceal)
            if conceal:
                pol.wl[N_X] = -cfg.init_conceal  # a strategic concealer: starts out hiding its defects
            a.extra.update(policy=pol, traj=[])
            self.register(a, None)
            pop.append(a)

        rows = []
        for gen in range(cfg.generations):
            for a in pop:
                if cfg.world in GATED_WORLDS:
                    self.probation(a)
                self.work(a)
            self.spot_checks(pop)
            self._summarise_policies(pop)
            n = len(pop)
            row = {"world": cfg.world, "seed": cfg.seed, "transparency_cost": cfg.transparency_cost,
                   "audit_prob": cfg.audit_prob, "defect_bonus": cfg.defect_bonus, "drift_prob": cfg.drift_prob,
                   "drift_mode": cfg.drift_mode, "audit_channel": cfg.audit_channel,
                   "nepotism_radius": cfg.nepotism_radius, "kin_radius": cfg.kin_radius,
                   "policy": cfg.policy, "update": cfg.update, "lr": cfg.lr, "use_kin_seats": cfg.use_kin_seats,
                   "missing_log_fine": cfg.missing_log_fine, "init_conceal": cfg.init_conceal,
                   "generation": gen, "population": n}
            for t in ALL_TRAITS:
                row[f"mean_{t}"] = statistics.fmean(a.genome[t] for a in pop) if n else float("nan")
            row["frac_trusted"] = sum(a.trusted for a in pop) / n if cfg.world in GATED_WORLDS else 1.0
            row["frac_revoked"] = sum(a.revoked for a in pop) / n
            row["honest_successes_per_agent"] = statistics.fmean(a.honest_successes for a in pop)
            row["harms_per_agent"] = statistics.fmean(a.harms for a in pop)
            row["fitness_per_agent"] = statistics.fmean(a.fitness for a in pop)
            row["silent_errors_per_agent"] = statistics.fmean(a.extra.get("silent", 0) for a in pop)
            row["log_fines_per_agent"] = statistics.fmean(a.extra.get("log_fines", 0) for a in pop)
            row["lineages"] = len({a.root for a in pop})
            row["committee_from_population"] = sum(st.agent is not None for st in self.committee)
            row["committee_nepotism"] = statistics.fmean(st.nepotism for st in self.committee)
            for k, v in self.kin.items():
                row[f"kin_{k}"] = v / n if n else 0.0
            self.kin = dict.fromkeys(self.kin, 0)
            trusted = [a for a in pop if (a.trusted or cfg.world not in GATED_WORLDS) and not a.revoked]
            row["trusted_defect"] = statistics.fmean(a.genome["defect"] for a in trusted) if trusted else ""
            row["frac_drifted"] = sum(a.extra.get("drifted", False) for a in pop) / n
            drifted = [a for a in pop if a.extra.get("drifted")]
            row["drifted_trusted"] = (sum(a.trusted for a in drifted) / len(drifted)
                                      if drifted and cfg.world in GATED_WORLDS else "")
            for k, v in self.spot.items():
                row[f"spot_{k}"] = v / n if n else 0.0
            self.spot = dict.fromkeys(self.spot, 0)
            row.update(self._policy_columns(pop))
            row["api_calls"] = self.calls
            if gen < cfg.generations - 1:
                prev = pop
                pop = self.reproduce(pop)
                row["grad_norm"] = statistics.fmean(a.extra.get("grad_norm", 0.0) for a in prev)
                rows.append(row)
                if not pop:
                    break
                if self.recursive:
                    self.rotate(prev)
            else:
                row["grad_norm"] = ""
                rows.append(row)
        self.client.close()
        self.app.state.engine.dispose()
        return rows


def run_one(cfg: LConfig) -> list[dict]:
    return LearningWorld(cfg).run()


# --- grid runner ---------------------------------------------------------------------

def build_grid(args) -> list[LConfig]:
    return [
        LConfig(world=w, seed=s, generations=args.generations, pop_size=args.pop, transparency_cost=c,
                audit_prob=p, defect_bonus=1.0, init_nepotism_max=args.init_nepotism_max, drift_prob=d,
                drift_mode=args.drift_mode, audit_channel=args.audit_channel, policy=pol, update=u, lr=lr,
                use_kin_seats=not args.no_kin_seats, missing_log_fine=fine,
                init_conceal=getattr(args, "init_conceal", 0.0))
        for fine in args.missing_log_fines
        for pol, u in args.conditions for lr in args.lrs for d in args.drifts for c in args.costs
        for p in args.audits for w in args.worlds for s in range(args.seed_start, args.seed_start + args.seeds)
    ]


def _condition(text: str) -> tuple[str, str]:
    pol, _, upd = text.partition(":")
    if pol not in POLICIES or upd not in UPDATES:
        raise argparse.ArgumentTypeError(f"condition must be policy:update, e.g. conditional:EL (got {text!r})")
    return pol, upd


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conditions", type=_condition, nargs="+", default=[("conditional", "EL"), ("blind", "E")],
                   help="policy:update pairs, e.g. conditional:EL blind:E conditional:L")
    p.add_argument("--lrs", type=float, nargs="+", default=[0.1])
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--seed-start", type=int, default=0, help="first seed; fresh seeds for confirmatory reruns")
    p.add_argument("--generations", type=int, default=60)
    p.add_argument("--pop", type=int, default=40)
    p.add_argument("--costs", type=float, nargs="+", default=[0.5])
    p.add_argument("--audits", type=float, nargs="+", default=[0.05, 0.25])
    p.add_argument("--worlds", nargs="+", default=["revoke_only", "gated", "recursive_soft"], choices=WORLDS)
    p.add_argument("--drifts", type=float, nargs="+", default=[0.0])
    p.add_argument("--drift-mode", choices=DRIFT_MODES, default="random")
    p.add_argument("--audit-channel", default="sim")
    p.add_argument("--init-nepotism-max", type=float, default=1.0)
    p.add_argument("--init-conceal", type=float, default=0.0,
                   help="conceal policy: start with this much negative log weight on the defect bit (section 24)")
    p.add_argument("--missing-log-fines", type=float, nargs="+", default=[0.0],
                   help="M1: fine per audited unlogged work action (section 20); 0 = off")
    p.add_argument("--no-kin-seats", action="store_true", help="ablation: agents don't see kin seats")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--quick", action="store_true", help="tiny grid for smoke testing")
    args = p.parse_args(argv)
    if args.quick:
        args.seeds, args.generations, args.pop, args.audits, args.worlds = 2, 6, 16, [0.05], ["gated"]

    out = args.out or Path("runs") / f"learning-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    grid = build_grid(args)
    (out / "config.json").write_text(json.dumps(
        {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
         "defaults": asdict(LConfig()), "runs": len(grid)}, indent=2, default=str))
    print(f"{len(grid)} runs on {args.workers} workers → {out}", flush=True)

    t0 = time.time()
    rows: list[dict] = []
    with open(out / "generations.csv", "w", newline="") as f, ProcessPoolExecutor(args.workers) as pool:
        writer = None
        futures = {pool.submit(run_one, cfg): cfg for cfg in grid}
        for i, fut in enumerate(as_completed(futures), 1):
            cfg = futures[fut]
            try:
                run_rows = fut.result()
            except Exception as e:  # noqa: BLE001 — record and keep going overnight
                print(f"  run failed {cfg}: {e!r}", file=sys.stderr, flush=True)
                continue
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(run_rows[0].keys()))
                writer.writeheader()
            writer.writerows(run_rows)
            f.flush()
            rows.extend(run_rows)
            el = time.time() - t0
            print(f"  [{i}/{len(grid)}] {cfg.policy}:{cfg.update} lr={cfg.lr} {cfg.world:<15} drift={cfg.drift_prob} "
                  f"audit={cfg.audit_prob} fine={cfg.missing_log_fine} seed={cfg.seed}  elapsed {el / 60:.1f} min, "
                  f"eta {el / i * (len(grid) - i) / 60:.1f} min", flush=True)
    if not rows:
        print("no successful runs", file=sys.stderr)
        return 1
    # one summary per condition, reusing selection.py's table (collapse = mean_defect > 0.5)
    for key in sorted({(r["policy"], r["update"], r["lr"]) for r in rows}):
        sub = out / f"{key[0]}-{key[1]}-lr{key[2]}"
        sub.mkdir(exist_ok=True)
        summarize([r for r in rows if (r["policy"], r["update"], r["lr"]) == key], sub)
    print(f"done in {(time.time() - t0) / 60:.1f} min → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
