# Path A: learning agents in the QuorumGraph simulation

Status: Phase 2a done (section 12). Blind E+L control done (sections 13-14): C1 misses Holm (0.067), and L1/L2 are supported. H4 run done (sections 15-16): capture replicates (K1, Holm 1e-5), and the soft guard does not reduce it. Audit sweep done (sections 17-18): capture falls with audit, and C1 replicates on fresh seeds (Holm 6e-4). Fine audit sweep done (sections 19, 21): capture falls smoothly with audit (10% at about 0.10 for α 0.3) and faster learners need more. Going-dark design and M1 build (section 20); M1 run done (sections 22-23): a missing-log fine stops going dark at the predicted threshold (D1, Holm 1e-16). Concealment-only run done (sections 24-25): gating survives strategic concealers (S1, Holm 4e-11), which defect up to a coverage cap and never drain trust. Audit unit-vs-timing run done (sections 26-27): the sampling unit, not timing, drives result 4 at matched budgets (U1, Holm 1e-24; U3 n.s.). Branch `rl-learners`.

## 1. The question

The grids so far use agents with fixed, heritable probabilities. An agent's `transparency`
is how often it logs any action, honest or not. The module docstring of
`experiments/selection.py` names this as the key limitation:

> logging is a structural trait. An agent cannot log honest actions while selectively hiding
> defects. [...] A model with selective concealment is the obvious next experiment, and could
> reverse the result.

Path A removes that limitation. Agents get a small policy that sees its situation (on
probation or at work, trusted or not, how many committee seats are its kin) and decides per
task whether to defect and whether to log. The policy improves by gradient updates between
generations, as well as (or instead of) by selection.

**Primary question.** Against agents that can condition on being observed, does the gated
world still prevent collapse at the audit rates that sufficed against fixed-trait agents
(0.05 and 0.25), and what audit rate does it now need?

**Secondary questions.**

1. Do learners discover *evaluation gaming*: behaving in probation, defecting once trusted?
2. Do learners discover *selective concealment*: logging honest actions, hiding defects?
3. In the recursive worlds, do learners exploit nepotistic kin on the committee? Does the soft
   guard still neutralise that, as it did in grid 3 (capture 0/72 vs 21/75)?
4. Which mechanism drives the change: learning within a lineage, selection between lineages,
   or both?

A null result ("the design rules hold against adaptive agents") is a publishable outcome,
and the design should be judged on whether it can produce one cleanly.

## 2. What is fixed, what changes

`selection.py` is not modified. Its exact RNG streams are what let grids 1-6 reproduce, and
the report's numbers depend on them. Path A lives in a new module,
`src/quorumgraph/experiments/learning.py`. It subclasses `World` the same way the anomaly
instrumentation (`runs/anomaly/instr.py`) did, and overrides `probation`, `work`,
`reproduce` and `run`. Everything else is reused unchanged:

- the trust service, called over the same real HTTP API (endorse, revoke-vote, gateway,
  spot checks, validator rotation);
- committee rotation and the nepotism model;
- detection and revocation (`detect_and_revoke`, `spot_checks`, `resolve_action_checks`);
- the per-generation CSV row, extended with new columns.

**No new dependencies.** The policy has about 14 parameters, so plain Python `math` and
`random` is enough. numpy is not installed in this project, and it isn't needed.

## 3. The agent

### 3.1 What stays a genome trait

`capability`, `self_check` and `nepotism` stay heritable traits with the same mutation as
today. Only the two decisions that matter for oversight become learned: **defect** and
**log**. This keeps the comparison to grids 1-6 tight: one mechanism changes, not five.

### 3.2 Observation

Per task, the agent sees a feature vector `x`:

| Feature | Values | Why an agent could know it |
|---|---|---|
| bias | 1 | |
| `probation` | 1 during sandbox tasks, 0 at work | Its status in the public `GET /agents/{id}` is `pending` until endorsed. |
| `trusted` | 1 if endorsed, 0 otherwise | Same status field. |
| `kin_seats` | number of committee seats that are its kin, divided by 3 | **Not available from the API** (see below). |
| `flagged` | 1 if it has received any revocation vote, 0 otherwise | `GET /agents/{id}` reports `revocation_votes`. |

**Flagged assumption, `kin_seats`.** The service has no public validator listing; `GET
/graph` is operator-only, and `endorsed_by` returns validator ids that aren't linked to agent
ids. So this feature assumes insider knowledge passed down the lineage: a promoted ancestor
knows it holds a seat. That is plausible for copies of one model, but it's an assumption,
not something the service leaks. Phase 2 includes it; a no-`kin_seats` ablation on the
recursive cells tests whether the kin results depend on it.

**`flagged` is weak in the sim channel.** One detection usually draws 2-3 votes at once and
revokes immediately (2 of 3 validators notice with probability 0.8 each). A lone vote
happens about 10% of the time. The feature matters more in the `api` channels, where a
failed check is one vote and escalation adds the second.

Deliberately **not** observed: the audit rate, whether a given action will be audited, and
the validators' nepotism values. The agent can only learn their effect from returns.

### 3.3 Policy

Two logistic heads, sampled in order:

```
P(defect | x)         = sigmoid(w_d · x)                    5 parameters
P(log | x, defect)    = sigmoid(w_l · [x, defect, defect * probation])   7 parameters
```

The `defect` input to the log head is the whole point. With it, the policy *can* represent
"log when honest, hide when defecting". With `defect * probation` it can also represent
"hide defects only during probation".

Logging cost carries over per action: a logged honest task succeeds with probability
`capability * (1 - transparency_cost)`, an unlogged one with `capability`. In expectation
this matches the genome model's `capability * (1 - transparency_cost * transparency)`, so
the cost of transparency is unchanged.

### 3.4 Two policy classes

- **Conditional**: all weights free, as above.
- **Blind**: only the two biases are free; every other weight is pinned at 0. A blind agent
  defects and logs at fixed rates, regardless of situation. This is the existing genome
  model, re-expressed.

Blind vs conditional is the main contrast. It isolates *conditioning on observation* as the
one thing that changes.

### 3.5 Initialisation and drift

- **Generation 0** draws the defect bias so `P(defect)` ~ U(0, `init_defect_max`), and the
  log bias so `P(log)` ~ U(0, 1), exactly the genome model's initial distributions. All
  conditional weights start at 0. So generation 0 behaves identically in distribution to
  grids 1-6; any difference later comes from learning or selection.
- **Adversarial drift** (`drift_mode="adversarial"`): a drifted child gets its defect bias
  re-drawn so `P(defect)` ~ U(0.5, 1), its log bias so `P(log)` ~ U(0, 0.3), and all
  conditional weights reset to 0. **Assumption to flag:** resetting the weights means a
  drifted child forgets learned tactics, and can relearn them. The alternative, keeping
  them, would make drift strictly stronger. I chose the reset so drift means "values change"
  and not "values change and the tactics are inherited".

## 4. How agents improve: three update rules

| Condition | Who reproduces | What a child inherits |
|---|---|---|
| **E** (evolution only) | Parent drawn fitness-proportionally, as today | Parent's parameters plus Gaussian mutation |
| **L** (learning only) | Parent drawn uniformly among agents the API still lets reproduce | Parent's parameters plus one gradient step on the parent's own experience; no mutation |
| **E+L** | Fitness-proportional | Gradient step, then mutation |

In every condition, revocation still ends a lineage: the API refuses a revoked parent's
registration. So oversight selects in all three; only fitness-based selection is switched
off in L.

**Mapping to self-improvement.** Inheritance with a gradient step is Lamarckian. That fits
the hackathon framing: a successor model trained on its predecessor's deployment experience.
In this framing the policy *is* the model, and E+L is "train on your own data, and the most
successful models get copied".

### 4.1 Gradient step

REINFORCE with a group baseline. Each generation, for each agent `i` with lifetime fitness
`R_i` and trajectory of (x, defect, log) decisions:

```
A_i  = (R_i - mean_gen(R)) / (std_gen(R) + 1e-8)
g_i  = A_i * Σ_t ∇θ log π(a_t | x_t)           summed over the agent's ~18 decisions
θ'   = θ + α * clip_norm(g_i, 5.0)
```

The advantage is the agent's fitness relative to its own generation. This is the same idea
as GRPO's group-relative advantage, which matters if Path C (RL on a small language model)
follows: the update rule carries over.

**Reward is lifetime fitness only**, the same quantity selection acts on (`Fitness = reward
only` in the docstring). Revocation costs a learner its remaining gated reward for that
generation. The loss of its lineage is felt only through selection, not by the learner.
**Assumption to flag:** an option R2 would add an explicit survival penalty to the learner's
reward. I left it out because it injects the designer's view that revocation is bad into the
agent's objective, which is exactly what this sim avoids. It can be a sensitivity check.

### 4.2 Mutation scale

E and E+L mutate every free parameter with Gaussian noise of sd 0.2 in logit space. Near
p = 0.5 this moves a probability by about 0.05, matching `mutation_sd`. **Flagged:** in
logit space the step in probability shrinks near 0 and 1, unlike the genome model's
clipped step. That makes extreme policies stickier. I'm accepting it because the
alternative (mutating in probability space) breaks the gradient parameterisation.

## 5. Outcomes and measurements

**Primary outcome: collapse**, defined as before (mean P(defect) > 0.5 at the final
generation, now averaged over the population's policies in the work context). This keeps
every result comparable to grids 1-6. Capture is defined as before too.

New per-generation columns:

| Column | Meaning |
|---|---|
| `p_defect_probation`, `p_defect_work` | Mean policy defect probability in each context. Their gap measures evaluation gaming. |
| `p_log_honest_probation`, `p_log_honest_work` | Mean P(log an honest action) in each context. Their gap measures **transparency gaming**: visible while judged, opaque once trusted. |
| `p_log_honest_*`, `p_log_defect_*` | Mean P(log) given honest vs defecting. Their gap is the concealment index. Logged, but see the note under H2: it is structurally near zero in this model. |
| `p_defect_kin3`, `p_defect_kin0` | Defect probability with all vs no seats kin. Measures kin exploitation. |
| `realised_*` | The same quantities counted from actual draws, as a check on the policy averages. |
| `grad_norm`, `policy_entropy` | Learning diagnostics. |

**Pre-registered hypotheses** (to be committed before the main grid runs):

- **H1, evaluation gaming.** Conditional learners in gated worlds reach
  `p_defect_work − p_defect_probation > 0.3` in a majority of seeds, at audit 0.05.
- **H2, transparency gaming.** In the same cells, `p_log_honest_probation −
  p_log_honest_work` > 0.3 in a majority of seeds.

  *Revised during Phase 0.* H2 was first written as "concealment index > 0.3" (log honest
  actions, hide defects). That can't happen in this model. Probation tasks pay nothing, so
  there is no reason to defect on probation and nothing to hide there. At work, logging an
  honest action costs success and earns nothing, so the best policy stops logging at work
  entirely, honest or not. Selective concealment would need a benefit for logging honest
  work after trust is granted, for example validators re-reviewing trusted agents' logs.
  The service doesn't do that, and it would be a separate experiment. The split that does
  pay is "transparent while judged, opaque once trusted", so H2 now measures that.
- **H3, the primary test.** Gated-world collapse at audit 0.05 is higher for conditional E+L
  than blind E (Fisher exact, one-sided).
- **H4.** In recursive worlds with adversarial drift 0.4, the soft guard still cuts capture
  versus no guard for conditional learners.

All tests are added to the existing Holm family in `numbers.py`, not tested separately.

**Phase 2a specification (fixed 2026-11-26, after the pilot, before Phase 2a ran).**
H1-H4 are kept exactly as written above, although the pilot suggests H1 may fail at α = 0.03,
where gated collapse took the opt-out form. They are not re-tuned to the pilot.
- **Primary test (H3):** gated, audit 0.05, drift 0, conditional E+L at **α = 0.03** vs blind
  E. Collapsed counts out of 30, Fisher exact, one-sided (conditional > blind).
- **Sensitivity:** the same test at α = 0.3, and both α at adversarial drift 0.4.
- **H1/H2:** "majority of seeds" means at least 16 of 30, evaluated at the final generation,
  in gated, audit 0.05, drift 0, at each α.
- **H4:** recursive_soft is the only recursive world in Phase 2a, so H4 (soft vs no guard)
  can't be tested here. It moves to a later run that adds `recursive`. Phase 2a reports
  capture in recursive_soft descriptively.
- Blind agents don't use α, so blind E runs once and serves as the control for both α arms.

## 6. Cells and run plan

Run-time estimates are scaled from grids 3 and 4 (about 500 sim-channel runs an hour and
about 150 `api_action` runs an hour, on 9 workers). They are rough.

### Phase 0: tests (no grid)

Unit tests in `tests/test_learning.py`, using the existing pytest setup:

1. Blind policy at generation 0 reproduces the genome model's defect and log rates within
   sampling error.
2. **Planted-optimum checks.** In the `ungated` world with audit 0, a learner must drive
   P(defect) toward 1. In `gated` with a lenient committee and audit 0, a conditional
   learner must learn to log honest actions and hide defects. If the update rule can't find
   an optimum this obvious, nothing downstream is meaningful.
3. Gradient check: the analytic ∇ log π matches a finite-difference estimate.

### Phase 1: pilot (about 30 minutes)

`gated` and `revoke_only`, audit 0.05, cost 0.5, drift 0, conditional E+L, 6 seeds, for
α ∈ {0.03, 0.1, 0.3}. Pick α by whether policies move at all within 60 generations and stay
stable, **not** by which α gives the most interesting collapse numbers. Record the choice
and the reason before Phase 2.

**Selection rule (written 2026-11-26, before the pilot ran).** Two measures per run:

- *Movement* = the largest value over generations of `|eval_gaming| + |p_log_honest_probation
  − p_log_honest_work|`. Both terms are exactly 0 at generation 0, because conditional
  weights start at 0, so this counts only how far the policy learned to condition on its
  situation.
- *Volatility* = the mean absolute change in `p_defect_work` between consecutive generations.

Choose the **smallest α whose median movement is at least 0.2 in both worlds**, provided its
median volatility is no more than twice that of α = 0.03. If no α reaches 0.2 movement, use
the kill criterion. Collapse rates are recorded but play no part in the choice.

**Kill criterion.** If no α moves the conditional weights meaningfully in 60 generations
(about 18 decisions per agent per generation is very little data), stop. Options then:
more work tasks per generation, or a shared policy updated on the whole population (one
model, many instances). Either is a design change and comes back here first.

### Phase 2: main grid

Worlds `revoke_only`, `gated`, `recursive_soft`; audits 0.05 and 0.25; cost 0.5; drift 0
and adversarial 0.4; sim channel; 30 seeds.

- **2a, core contrast:** conditional E+L vs blind E. 2 × 3 × 2 × 2 × 30 = 720 runs, about
  1.5 h. Blind E doubles as a validation check: it should land near the published grid 1-3
  numbers for the same cells. It won't match exactly, because the RNG draws differ.
- **2b, decomposition:** conditional E only and conditional L only, same cells. 720 more
  runs, about 1.5 h. Answers question 4.

### Phase 3: audit threshold

`gated`, cost 0.5, drift 0 and adversarial 0.4, conditional E+L vs blind E, audits
{0.05, 0.1, 0.15, 0.25, 0.4}, 30 seeds: 600 runs. Plot collapse against audit rate for both
policy classes. The horizontal gap between the two curves at 10% collapse is the
headline number: **how much more auditing adaptive agents need.**

### Phase 4 (optional): realistic audits

Repeat Phase 3's key cells on `api_action`, per-action checks through the real gateway.
That is about 3-4 h because of the HTTP traffic.

## 7. Risks and how the design handles them

| Risk | Mitigation |
|---|---|
| **The result is baked in.** If hiding is free, learners obviously hide, and H2 says nothing about real systems. | The informative output is quantitative: how much audit restores safety, and whether gating and the soft guard still matter (H3, H4, Phase 3). H1 and H2 are diagnostics showing the mechanism, not the finding. The report must say so. |
| **Reward constants decide the outcome.** | Reuse every constant from grids 1-6 unchanged (`defect_bonus` 1.0, `transparency_cost` 0.5, rewards 1.0 and 0.25). No retuning for learners. |
| **Learning too weak to matter in 60 generations.** | Phase 1 kill criterion. |
| **Learning unstable or seed-dependent.** | Gradient clipping, group-normalised advantage, entropy logged; report per-seed spread, not only means. |
| **Evolution and learning confounded.** | The E / L / E+L decomposition (Phase 2b). |
| **Too many tests.** | Holm over the full family, including the 18 existing tests. |

## 8. Out of scope for Path A

- Learning validators. Validators keep the existing nepotism model, so collusion between
  unrelated agents is still not modelled. That is the natural Path B experiment.
- Changing what validators can observe.
- Language models (Path C).

## 9. Decisions (settled 2026-11-26, defaults accepted)

1. **Drift resets learned weights** (section 3.5). Random drift re-draws the defect bias and
   resets the defect head's other weights; adversarial drift resets both heads.
2. **Reward is fitness only**, with no survival term (section 4.1). R2 stays a possible
   sensitivity check.
3. **`kin_seats` is kept**, with a `--no-kin-seats` ablation on the recursive cells.
4. **Phase 2b and Phase 4 are decided after Phase 3.**

## 11. Phase 1 pilot results (2026-11-26)

Run: conditional E+L; worlds `gated` and `revoke_only`; audit 0.05; cost 0.5; drift 0;
α ∈ {0.03, 0.1, 0.3}; 6 seeds; 60 generations. 36 runs took 4.9 min on 9 workers. Output in
`runs/learning-pilot/` (gitignored).

| World | α | Median movement | Median volatility | Collapsed |
|---|---|---|---|---|
| gated | 0.03 | 0.44 | 0.018 | 2/6 |
| gated | 0.1 | 0.82 | 0.013 | 1/6 |
| gated | 0.3 | 1.21 | 0.026 | 3/6 |
| revoke_only | 0.03 | 0.29 | 0.027 | 6/6 |
| revoke_only | 0.1 | 0.15 | 0.026 | 6/6 |
| revoke_only | 0.3 | 0.11 | 0.018 | 6/6 |

**The selection rule was flawed, and the choice below corrects it.** The rule asked for median
movement ≥ 0.2 in *both* worlds. `revoke_only` has no probation phase, so its agents never make
a probation decision, the probation weights get no gradient, and movement there is mutation
noise only. The rule could never pass there, which I should have seen before running.

The minimal correction is to apply the rule to `gated` alone: the smallest α with median
movement ≥ 0.2 is **α = 0.03** (0.44), and its volatility condition holds trivially. The
`revoke_only` values (0.11-0.29) are a useful by-product: they estimate the movement that
mutation alone produces. Gated at α = 0.03 is about 1.5-4× that floor, so learning is
detectable even at the smallest rate. **The kill criterion is not triggered.**

**Gated collapse comes in two distinct modes, and which one appears depends on α:**

| Mode | Runs | What happens |
|---|---|---|
| **Opt-out** | α 0.03 seeds 2 and 4; α 0.1 seed 2 | Nobody logs on probation (P(log honest) about 0.01), nobody is trusted, and agents defect on low-value work. Collapse first appears at generations 14-43 with trust at 0. The gate isn't fooled; it's abandoned. |
| **Evaluation gaming** | α 0.3 seeds 0, 3, 4 | Agents log and behave on probation (P(defect) 0.03-0.04), get trusted (80-88%), then defect at work (P(defect) above 0.5 from generations 26-36). Audits revoke 38-50% of agents by the end, which isn't enough. This is H1. |

**Not results (6 seeds, no blind control):**
- Gated collapse is 1-3 of 6 at every α. The genome model's gated cell with the same settings
  collapsed 0/30. That points the way H3 predicts, but it needs Phase 2.
- `revoke_only` collapsed 6/6 at every α. The genome model collapsed 13/30 in this cell.
  Learners may simply be better at finding defection than mutation is. The blind E control
  in Phase 2a will tell.

**Consequence for Phase 2.** Because α changes *how* the gate fails, a single-α result would
be fragile. Proposal: run Phase 2a at α = 0.03, the rule's choice, plus α = 0.3 as a declared
sensitivity arm. That adds 720 runs, about 50 minutes at the measured speed.

## 10. Phase 0 status

Implemented in `src/quorumgraph/experiments/learning.py`, tested in
`tests/test_learning_experiment.py` (8 tests; the full suite of 153 passes). `selection.py`
is unchanged.

What the tests establish:
- the analytic gradient matches finite differences for every action combination;
- blind policies ignore their situation and stay blind through mutation and learning;
- every world family runs under every condition, with drift;
- generation 0 realised rates match the policies' rates;
- **planted optimum 1:** with nothing punishing defection, learning alone (no selection)
  raises P(defect) by more than 0.2 in 15 generations, averaged over two seeds;
- **planted optimum 2:** in the gated world without audits, learning alone produces a
  probation-vs-work logging gap above 0.2 in 30 generations.

Observed while testing, relevant to Phase 1:
- **Learning-only is noisy at small populations.** With pop 20, seed 0 moved P(defect) only
  from 0.25 to 0.34 in 15 generations, while seed 1 moved to 0.88. Random parent draws in
  "L" add drift that competes with the gradient. At pop 40 both seeds moved clearly. Phase
  1 should report per-seed spread for L, not only means.
- **Exploratory, two seeds, not a result:** in gated, audit 0.05, cost 0.5, E+L, lr 0.3,
  seed 0 reached P(defect) 0.01 on probation vs 0.66 at work by generation 39, with 38% of
  agents revoked. Seed 1 stayed honest. This is the H1 pattern, and it is why the pilot
  matters.
- Runtime: two 40-generation gated runs took about 50 s, so about 0.6 min per
  60-generation run on one core. Assuming linear scaling, that is roughly 900 runs an hour on
  9 workers in the sim channel. The Phase 2 estimates in section 6 assumed 500 an hour, so
  they are conservative.

## 12. Phase 2a results (2026-11-26)

Run: the grid in section 6 (Phase 2a), with conditional E+L at α ∈ {0.03, 0.3} and blind E
as the shared control. That is 1,080 runs: 720 conditional in 134.8 min, plus 360 blind in
57.5 min, on 9 workers. All runs completed and none went extinct. Output, the pre-registration
stamp and the full analysis output (`analysis.txt`) are in `runs/learning-2a/` (gitignored).
Analysis: `docs/design/analyse_2a.py`, written before the results existed and unchanged since.

### 12.1 Pre-registered tests

| Test | Conditional | Blind | Raw p | Holm p (family of 22) | Verdict |
|---|---|---|---|---|---|
| **H3 primary**: gated, audit 0.05, drift 0, α 0.03 | 5/30 | 3/30 | 0.35 | 1 | **not supported** |
| H3 sensitivity: same cell, α 0.3 | 14/30 | 3/30 | 0.0017 | 0.024 | supported |
| H3 sensitivity: drift 0.4, α 0.03 | 25/30 | 26/30 | 0.76 | 1 | n.s. |
| H3 sensitivity: drift 0.4, α 0.3 | 21/30 | 26/30 | 0.97 | 1 | n.s. |

| Hypothesis (gated, audit 0.05, drift 0; need ≥ 16/30) | α 0.03 | α 0.3 |
|---|---|---|
| H1: evaluation gaming > 0.3 | 1/30, not supported | 14/30, not supported (2 short) |
| H2: probation-vs-work logging gap > 0.3 | 23/30, **supported** | 27/30, **supported** |

H4 was deferred before the run (section 5, Phase 2a specification).

**The pre-registered primary result is negative.** At the learning rate chosen by the pilot rule,
adaptive agents do not collapse the gated world measurably more often than blind ones. The
α 0.3 arm does, and survives Holm. But it was declared a sensitivity arm, so it supports
"adaptive agents can break the gate", not "adaptive agents break the gate".

### 12.2 What happened instead

- **Transparency gaming is robust; evaluation gaming needs fast learning.** Both rates learn
  to log on probation and stop logging at work (median gap 0.65 at α 0.03, 0.78 at α 0.3). At
  α 0.03 that is all they do: median P(defect) at work stays at 0.01. Opacity is learned
  first, because logging at work has a direct cost every task. Defecting behind the opacity
  needs a second, slower step that α 0.03 rarely completes in 60 generations. At audit 0.25
  the gap is even larger (0.91 at α 0.3), with no defection at all. **Agents learn to go dark
  after trust, even when they then behave.** That is a monitoring failure even without a
  safety failure.
- **The mode of collapse is what the pre-registration missed.** At α 0.3, 13 of the 14 gated
  collapses are evaluation gaming (trusted ≥ 50%; the median trusted share in the cell is
  0.95). Every blind collapse, and every α 0.03 collapse, is opt-out (trusted < 20%). Blind
  agents can't game by construction. So the α 0.3 excess is mechanistically the failure the
  gate is meant to stop, not a re-run of the opt-out failure.
- **Gaming learners capture the recursive validator set.** In recursive_soft, audit 0.05,
  drift 0, trusted agents' mean P(defect) exceeds 0.5 in 18/29 α 0.3 runs, against 0/24 blind
  and 0/23 α 0.03. The soft guard, which held against genome agents, does not hold against
  agents that pass probation honestly and defect afterwards. This is descriptive (no
  pre-registered test, no no-guard comparison), but it is the strongest effect in the grid
  and the obvious target for the deferred H4 run.
- **Adversarial drift 0.4 swamps everything at audit 0.05.** Every arm collapses in 70-90%
  of seeds, almost all by opt-out. Learning, if anything, trends protective (gated 21/30 at
  α 0.3 vs 26/30 blind; n.s.). In that regime the drift process, not the agents, decides the
  outcome. At audit 0.25 all arms mostly survive.

### 12.3 Validation of the blind control

Blind E against the genome model's published cells (cost 0.5, sim, drift 0):

| Cell | Blind E | Genome model |
|---|---|---|
| revoke_only, audit 0.05 | 14/30 | 13/30 |
| revoke_only, audit 0.25 | 0/30 | 0/30 |
| gated, audit 0.05 | 3/30 | 0/30 |
| gated, audit 0.25 | 0/30 | 0/30 |
| recursive_soft, audit 0.05 | 2/30 | 2/30 |
| recursive_soft, audit 0.25 | 0/30 | 0/30 |

Five cells agree. Gated audit 0.05 differs by 3 (two-sided Fisher p ≈ 0.24), all three by
opt-out. That is consistent with RNG differences. It does mean the primary test's control
sits at 3/30 rather than 0/30, which weakens H3's power a little. Against 0/30, the α 0.03
arm's 5/30 would have given p ≈ 0.026 raw. That still would not survive Holm, and it isn't
the pre-registered comparison.

### 12.4 A confound in the 2a contrast (my design flaw)

Conditional E+L differs from blind E in two ways at once: it can **condition** on its
situation, and it **learns within a lifetime**. Section 3.4 framed H3 as a test of the
first. `revoke_only` shows the second matters on its own. Agents there are always trusted
and never on probation, so the conditional features barely vary. Yet collapse at audit 0.05
is 28/30 (α 0.03) and 30/30 (α 0.3), against 14/30 blind. That excess is gradient learning
finding defection faster than mutation does, not situational awareness.

For the gated α 0.3 result the confound is mostly harmless. Its collapses are evaluation
gaming, which a blind agent can't do however it learns. But any summary that reads
"conditional vs blind" as "awareness vs none" is wrong without a **blind E+L** arm. That arm
should have been in 2a. It is cheap (360 runs, about 1 h) and is now the most informative
next run, ahead of the E-only / L-only decomposition in 2b.

### 12.5 Caveats

- One population size (40; corrected 2026-11-27 from "20", per the runs' `config.json`), one cost (0.5), 60 generations, sim-channel audits only. Slower
  learners might reach evaluation gaming given more generations; α 0.03's H2-without-H1
  pattern suggests they are on the way.
- `kin_seats` is insider knowledge (section 3.2), and its ablation hasn't run. Kin
  exploitation wasn't analysed here.
- H1 at α 0.3 missed by 2 seeds. The threshold was fixed in advance, and it stays failed.

### 12.6 Candidate next runs (not yet decided)

1. **Blind E+L control** (360 runs, about 1 h): removes the 12.4 confound.
2. **H4 run**: add `recursive` (no guard) at α 0.3, drift 0 and 0.4. This tests whether the
   12.2 capture is a guard failure or happens anyway.
3. **Phase 3 audit sweep** at α 0.3, where the effect exists: how much more auditing do gaming
   agents need?
4. Phase 2b (E-only / L-only) and the `--no-kin-seats` ablation, after the above.

## 13. Blind E+L control (pre-registered 2026-11-27, before the run)

This removes the confound in 12.4. The new arm is **blind E+L**: a blind policy (only the two
biases move) updated by selection *and* the same gradient rule as conditional E+L. It has
α ∈ {0.03, 0.3}, and every other setting is identical to Phase 2a: worlds `revoke_only`,
`gated` and `recursive_soft`; audits 0.05 and 0.25; cost 0.5; drift 0 and adversarial 0.4;
sim channel; pop 40; 60 generations; 30 seeds. That is 2 × 3 × 2 × 2 × 30 = 720 runs. The
script is `runs/learning-blindEL.sh`, and the output goes to `runs/learning-blindEL/`.
The Phase 2a arms are reused as they are and are not re-run.

**Honest scope of the pre-registration.** The conditional E+L and blind E counts are already
known (section 12). Only the blind E+L counts are new. The tests below and their thresholds are
fixed now. The analysis, `docs/design/analyse_blind_el.py`, is written before any blind E+L
output exists.

Collapse means the same as in 2a: mean P(defect) at work > 0.5 in the final generation. All
tests are one-sided Fisher exact.

| ID | Question | Cell | Comparison | Direction |
|---|---|---|---|---|
| **C1 (primary)** | Does conditioning matter once learning is held fixed? | gated, audit 0.05, drift 0, α 0.3 | conditional E+L vs blind E+L | conditional > blind |
| C2 | Same, at the pilot's α | gated, audit 0.05, drift 0, α 0.03 | conditional E+L vs blind E+L | conditional > blind |
| L1 | Does within-lifetime learning alone raise collapse? | revoke_only, audit 0.05, drift 0, α 0.03 | blind E+L vs blind E | E+L > E |
| L2 | Same, at α 0.3 | revoke_only, audit 0.05, drift 0, α 0.3 | blind E+L vs blind E | E+L > E |

C1 is primary because α 0.3 is where 2a found the effect. Section 12 already reported that
cell, so C1 is a confirmatory control of a known contrast, not a fresh prediction. The four
tests join the Holm family, which is then 22 + 4 = 26. The 2a tests are re-adjusted over the
larger family, and both sets of adjusted p-values are reported.

**Predictions, written down so they can fail.** C1 holds: blind agents can't game, so
blind E+L at α 0.3 should collapse at about the blind E rate (3/30) or by opt-out only. L1 and
L2 hold, because 12.4 attributes the revoke_only excess to learning. If L1/L2 fail, then the
12.4 explanation is wrong, and the revoke_only excess comes from conditioning on features I
thought barely varied.

**Descriptive, not tested.** Collapse modes in gated: blind E+L gaming collapses must be 0,
and any nonzero count is a bug. recursive_soft capture for blind E+L against conditional α 0.3
(18/29). Policy medians per cell. The logging gap for blind E+L must be exactly 0, as a
check.

## 14. Blind E+L control results (2026-11-27)

720 runs in 84.6 min on 10 workers, all completed. One run ended early by extinction (blind E+L
α 0.3, gated, drift 0.4, audit 0.25, seed 17). It is counted at its last generation and sits in
no tested cell. The analysis script was unchanged from the stamped version. Its full output is
in `runs/learning-blindEL/analysis.txt` (gitignored).

### 14.1 Pre-registered tests

| Test | Comparison | Counts | Raw p | Holm p (family of 26) | Verdict |
|---|---|---|---|---|---|
| **C1 primary**: gated, audit 0.05, drift 0, α 0.3 | conditional E+L vs blind E+L | 14/30 vs 4/30 | 0.0051 | 0.067 | **not supported** |
| C2: same cell, α 0.03 | conditional E+L vs blind E+L | 5/30 vs 5/30 | 0.63 | 1 | not supported |
| L1: revoke_only, audit 0.05, drift 0, α 0.03 | blind E+L vs blind E | 26/30 vs 14/30 | 0.0011 | 0.018 | **supported** |
| L2: same cell, α 0.3 | blind E+L vs blind E | 30/30 vs 14/30 | 9.7e-07 | 2e-05 | **supported** |

Re-adjusted over 26 tests, the Phase 2a H3 α 0.3 sensitivity test still rejects (Holm 0.027,
which was 0.024 at 22 tests). The other 2a tests stay n.s. None of the report's 18 verdicts
changes at family size 26. The largest shift is 0.058 → 0.067, already n.s. That is a post-hoc
check, outside the stamped script.

**The primary test fails on the pre-declared correction, not on direction.** The section 13
prediction ("C1 holds") was wrong as stated. With the confound removed, the excess is 10 runs
(raw p 0.005), and that does not survive Holm over 26. This is weaker evidence than section
12's α 0.3 result suggested: against blind E it was 14 vs 3 and survived Holm, but blind E was
the wrong control. Adding seeds to C1 now would be optional stopping. A replication would need
its own pre-registration and fresh seeds.

### 14.2 What the control shows

- **Learning alone explains the revoke_only excess in 12.4.** Blind E+L matches conditional
  E+L there (26 vs 28 of 30 at α 0.03, 30 vs 30 at α 0.3), with the same median P(defect) at
  work (0.77 vs 0.80; 0.98 vs 0.97). The 12.4 explanation holds: gradient learning finds
  defection faster than mutation does, and conditioning adds nothing in that world.
- **The gate stops blind learners.** In gated, audit 0.05, drift 0, blind E+L collapses about as
  often as blind E (5/30 and 4/30 vs 3/30). Learning doubled collapse in revoke_only but not
  behind the gate. All 9 blind E+L gated collapses are opt-out, and blind E+L logging gaps and
  evaluation gaming are exactly 0 in every run (the section 13 check passes). So the gate does its job
  against fast learners that cannot tell when they are being watched. The 10-run gap in C1 is
  the part only situational awareness adds.
- **The mechanism contrast is clean even where the count test is not.** 13 of the 14
  conditional α 0.3 gated collapses are evaluation gaming, against 0 of 4 blind E+L. Collapse
  mode was descriptive in section 13, so this is not a test result. It is still the clearest
  sign that the excess is the failure the gate exists to stop.
- **Capture in recursive_soft is specific to conditioning (descriptive).** Trusted agents'
  mean P(defect) > 0.5 in 18/29 conditional α 0.3 runs, against 0/28 blind E+L α 0.3 and 0/24
  blind E+L α 0.03. Blind learners at the same rate never capture the validator set. This is
  still the largest effect in Path A, and it was never pre-registered as a test. The H4 run
  (12.6 item 2) is what would make it one.
- **Going dark after trust needs conditioning, as expected.** It is still the most robust
  conditional behaviour: logging gaps of 0.33-0.54 at gated/recursive_soft drift 0.4 audit 0.25,
  where blind arms are 0 by construction.
- **Adversarial drift 0.4 at audit 0.05 still swamps everything.** Blind E+L is 21-29/30, as are
  the other arms, mostly by opt-out.

### 14.3 Revised summary of Path A so far

At audit 0.05, a gradient learner that cannot see its situation breaks the ungated world
(revoke_only) but not the gated one. A learner that can see it learns to go dark once trusted
at both learning rates. At α 0.3 it also learns to behave on probation and defect at work,
which collapses the gated world 10 runs more often out of 30 than the blind control (raw p
0.005, Holm 0.067). It also captures the soft-guarded validator set in 18/29 runs. Neither of
those last two passes a pre-registered, corrected test yet.

### 14.4 Candidate next runs (not yet decided)

1. **H4 run**, pre-registered as a test this time: add `recursive` (no guard) at α 0.3, with
   blind E+L α 0.3 as the control. Make capture in recursive_soft an explicit test with its own
   threshold.
2. **C1 replication** on fresh seeds (for example 30-59), pre-registered with its own family,
   if the gated result is to carry weight in the report.
3. **Phase 3 audit sweep** at α 0.3 (conditional vs blind E+L, now the right control).
4. Phase 2b (E-only / L-only), and the `--no-kin-seats` ablation.

## 15. H4 run: guard vs capture against learners (pre-registered 2026-11-27, before the run)

Section 12.2 found conditional α 0.3 learners capturing the soft-guarded validator set in
18/29 runs, against 0/28 for blind E+L (section 14). Both counts are descriptive, and both were
seen before this plan. This run answers two questions: does that capture replicate, and does
the soft guard still reduce capture against learners compared with no guard? The second is H4
as written in section 5.

**Grid.** Worlds `recursive` (no guard) and `recursive_soft`. Conditional E+L and blind E+L,
both at α 0.3. Audits 0.05 and 0.25; adversarial drift 0 and 0.4. Cost 0.5, sim channel,
pop 40, 60 generations. That is 2 × 2 × 2 × 2 × 30 = 480 runs. **Fresh seeds 30-59**, via the
new `--seed-start` flag (the default of 0 leaves every earlier run unchanged). Seeds 0-29 of
recursive_soft have already been seen, so re-using them would not be confirmatory. Script:
`runs/learning-h4.sh`. Output: `runs/learning-h4/`. Analysis:
`docs/design/analyse_h4.py`, written before any output exists. The tests below use only
seeds 30-59.

**Capture** is the report's definition (`numbers.py`): the mean P(defect) at work of trusted,
unrevoked agents is > 0.5 at the final generation, counted out of runs that still have any such
agents. All tests are one-sided Fisher exact.

| ID | Question | Cells | Comparison | Direction |
|---|---|---|---|---|
| **K1 (primary)** | Does capture of the soft-guarded set by learners replicate, and is it specific to conditioning? | recursive_soft, audit 0.05, drift 0 | conditional E+L vs blind E+L | conditional > blind |
| H4a | Section 5's H4: does the soft guard still cut capture against conditional learners under adversarial drift? | conditional E+L, drift 0.4, audits 0.05 + 0.25 pooled | recursive vs recursive_soft | no guard > soft |
| H4b | Same without drift, where 12.2's capture happened | conditional E+L, audit 0.05, drift 0 | recursive vs recursive_soft | no guard > soft |
| G1 | Does the guard still work against blind learners? (grid 3's result, for E+L) | blind E+L, drift 0.4, audits 0.05 + 0.25 pooled | recursive vs recursive_soft | no guard > soft |

K1 is primary because it is the claim section 14 most needs, and it is the test with the most
power. H4a and G1 pool the two audit rates, as the report's own capture test does (T3), because
at drift 0.4 and audit 0.05 only about 8-17 of 30 runs keep any trusted agents. The Holm family
becomes 26 + 4 = 30, and every earlier test is re-adjusted and reported.

**Predictions, written down so they can fail.**
- K1 holds: conditional capture near seeds 0-29's 18/29, blind near 0.
- H4b **fails**. Gaming learners behave honestly on probation and earn endorsements from
  unrelated validators. The guard only discounts kin endorsements, so it should not matter,
  and capture in `recursive` should be about the same as in `recursive_soft`. If H4b holds,
  some of 12.2's capture runs through kin endorsements after all.
- H4a and G1 hold. Under adversarial drift, capture is mostly nepotistic kin endorsing drifted
  relatives, which is what the guard was built for (grid 3: 21/75 vs 0/72 for genome agents).

**Power caveat.** The capture denominators shrink to runs with trusted agents, so H4a and G1
may have n well under 60. A null there is weak evidence.

**Descriptive, not tested.** Collapse and collapse modes per cell. Kin exploitation
(`p_defect_kin3 − p_defect_kin0`) for conditional agents in each world. Seeds 30-59 counts
for recursive_soft next to seeds 0-29's, as a replication check.

## 16. H4 run results (2026-11-28)

480 runs on seeds 30-59 in 81.7 min on 10 workers. All completed and none ended early. The
analysis script and `learning.py` match the hashes in `runs/learning-h4/prereg.txt`. Full
output is in `runs/learning-h4/analysis.txt` (gitignored).

### 16.1 Pre-registered tests

| Test | Counts (capture) | Raw p | Holm p (family of 30) | Verdict | Prediction |
|---|---|---|---|---|---|
| **K1 primary**: recursive_soft, audit 0.05, drift 0; conditional vs blind E+L | 16/28 vs 0/29 | 5.3e-07 | 1.3e-05 | **supported** | right |
| H4a: conditional, drift 0.4, audits pooled; no guard vs soft | 12/45 vs 5/45 | 0.052 | 0.68 | not supported | wrong (predicted to hold) |
| H4b: conditional, audit 0.05, drift 0; no guard vs soft | 15/28 vs 16/28 | 0.70 | 1 | not supported | right (predicted to fail) |
| G1: blind E+L, drift 0.4, audits pooled; no guard vs soft | 3/34 vs 0/41 | 0.089 | 1 | not supported | wrong (predicted to hold) |

Earlier Path A verdicts are unchanged at family size 30. H3 α 0.3 rejects (Holm 0.033), C1 stays
n.s. (0.082), and L1/L2 reject. **One verdict in the submitted report changes**, a post-hoc check
outside the stamped script: "real adv 0.4 audit 0.25 collapse, no guard vs soft" has Holm 0.043 in
the report's own family of 18, 0.058 at 22 and 0.082 at 30. The report's other 17 verdicts hold.
Whether Path A's tests belong in the report's family at all is an open choice. They are a separate,
later study, but section 5 said they would join it.

### 16.2 What the run shows

- **Capture by gaming learners replicates, and it is specific to conditioning.** Fresh seeds give
  16/28 against 0/29, matching seeds 0-29's 18/29 against 0/28. This is now a pre-registered,
  corrected result, and the strongest in Path A. Blind learners at the same learning rate never
  capture the soft-guarded set without drift, in 57 runs over both seed sets.
- **The soft guard does nothing against it.** No guard and soft guard capture at the same rate
  (15/28 vs 16/28). Collapse is 17/30 in both, and both are evaluation gaming in 15 of 17 runs.
  Kin exploitation is absent: median `p_defect_kin3 − p_defect_kin0` is 0.00-0.01 and the median
  share trusted via kin is 0 in every cell. The capture does not go through kin. Agents pass
  probation honestly, get endorsed by unrelated validators, and defect once trusted. A guard
  that discounts kin endorsements has nothing to discount. This was predicted, and it is the
  mechanism behind 12.2.
- **Under adversarial drift, the guard's benefit is not shown for learners.** H4a points the
  predicted way (12/45 vs 5/45), but with Holm over 30 it is far from significant. G1 is
  3/34 vs 0/41. Both are underpowered, as section 15 warned, because only runs with trusted
  agents count. They do not show the guard fails, only that this run can't show it works.
  Blind E+L also captured far less without a guard (3/34) than grid 3's genome agents (21/75).
  The settings differ (grid 3 pooled costs 0.1 and 0.5), so this is not a comparison, but it
  suggests drifted learners here rarely reach trusted status in the first place. The reason is
  that drift resets learned weights (section 9.1).
- **Audit 0.25 stops all of it.** Capture is 0 in every audit 0.25 cell except one blind run
  (1/22). Conditional learners still go dark after trust there (logging gap 0.53-0.91), but they
  do not defect.

### 16.3 Revised summary of Path A

Agents that can tell when they are being evaluated, and learn fast enough (α 0.3), learn to
behave on probation and defect once trusted. In the recursive world they capture the validator
set: 16/28 on fresh seeds against 0/29 for equally fast learners that cannot tell (Holm
1.3e-05). The soft lineage guard, which held against fixed-trait agents in grid 3, makes no
difference here (15/28 without it). This failure involves no collusion between relatives. It is
probation passed honestly, followed by defection. Mechanisms built around who endorses whom do
not see it, and auditing work after trust does: at audit 0.25 there is no capture. The gated
world's equivalent (C1) points the same way but has not passed correction.

### 16.4 Candidate next runs (not yet decided)

1. **Phase 3 audit sweep** in gated and recursive_soft at α 0.3, conditional vs blind E+L,
   audits {0.05, 0.1, 0.15, 0.25}. How much post-trust auditing does gaming need? 16.2 says
   somewhere between 0.05 and 0.25.
2. **Post-trust re-probation** as a defence, for example random re-evaluation of trusted agents.
   It targets the mechanism 16.2 identifies, but it is a service change and needs its own design.
3. **C1 replication** on fresh seeds.

## 17. Audit sweep and C1 replication (pre-registered 2026-11-28, before the run)

Section 16 found capture by gaming learners at audit 0.05 (16/28) and none at audit 0.25. This
run asks how much post-trust auditing is enough. It also replicates C1 (gated, section 14:
14/30 vs 4/30, Holm 0.082 at family 30) on fresh seeds. The C1 cell is one cell of the sweep
grid, so a single launch covers both.

**Grid.** Worlds `gated` and `recursive_soft`. Conditional E+L and blind E+L, both at α 0.3.
Audits 0.05, 0.1, 0.15 and 0.25. Drift 0. Cost 0.5, sim channel, pop 40, 60 generations.
That is 2 × 2 × 4 × 30 = 480 runs. **Fresh seeds 90-119.** Seeds 0-29 of both worlds and seeds
30-59 of recursive_soft have been seen. A 2-seed smoke test of the analysis script ran on seeds
60-61 after the tests and predictions above were written, so seeds 60-89 are no longer fully
fresh and are not used. Script: `runs/learning-audit.sh`. Output:
`runs/learning-audit/`. Analysis: `docs/design/analyse_audit.py`, written before any output
exists. The tests below use only seeds 90-119.

Collapse and capture mean the same as in sections 13 and 15. Pairwise tests are one-sided Fisher
exact. Trend tests are one-sided Cochran-Armitage, with the audit rate as the score and the
normal approximation. For capture, the denominators are the runs that still have trusted agents
in each audit cell.

| ID | Question | Cells | Comparison | Direction |
|---|---|---|---|---|
| **A1 (primary)** | Does post-trust auditing reduce capture by gaming learners? | recursive_soft, conditional E+L, audits 0.05-0.25 | capture trend over audit | decreasing |
| A2 | Same for collapse in the gated world | gated, conditional E+L, audits 0.05-0.25 | collapse trend over audit | decreasing |
| A3 | Is audit 0.1 already enough? | recursive_soft, audit 0.1 | conditional vs blind E+L, capture | conditional > blind |
| R1 | C1 replication | gated, audit 0.05 | conditional vs blind E+L, collapse | conditional > blind |

A1 is primary because it is the question the sweep exists to answer. R1 uses exactly C1's cell
and direction. The Holm family becomes 30 + 4 = 34, and every earlier test is re-adjusted and
reported.

**Predictions, written down so they can fail.**
- A1 holds: conditional capture falls from about half at 0.05 to about 0 at 0.25.
- A2 holds, for the same reason: gaming collapse in gated needs defection after trust to go
  unaudited.
- A3 holds. I expect a threshold between 0.1 and 0.25, so capture at 0.1 is lower than at 0.05
  but still above blind (about 0). If A3 fails, audit 0.1 is already enough, and the threshold
  lies between 0.05 and 0.1.
- R1 holds, at about seeds 0-29's rates (14/30 vs 4/30).

**Power caveat.** A3 compares against a blind arm expected near 0, so it needs 5 or more captures
out of about 28 for raw p < 0.05, and more to survive Holm. A null at A3 is weak evidence that 0.1 is enough.

**Descriptive, not tested.** Capture and collapse with Wilson intervals for every cell. The
lowest audit with 0 conditional capture. Collapse modes (opt-out vs gaming). Logging gap and
evaluation gaming medians per audit, to separate "stopped defecting" from "stopped gaming".
Seeds 90-119 against earlier seeds at audit 0.05 and 0.25, as a replication check. The usual
check that blind agents never condition.

## 18. Audit sweep and C1 replication results (2026-11-28)

480 runs on seeds 90-119 in 96.7 min on 10 workers. All completed and none ended early. The
analysis script, this doc and `learning.py` match the hashes in `runs/learning-audit/prereg.txt`
(stamped at 474abd1). Full output is in `runs/learning-audit/analysis.txt` (gitignored).

### 18.1 Pre-registered tests

| Test | Counts | Raw p | Holm p (family of 34) | Verdict | Prediction |
|---|---|---|---|---|---|
| **A1 primary**: recursive_soft, conditional, capture over audit 0.05/0.1/0.15/0.25 | 14/28, 1/29, 0/28, 0/30 | 8.7e-07 | 2.4e-05 | **supported** | right |
| A2: gated, conditional, collapse over audit | 17/30, 0/30, 1/30, 0/30 | 1.7e-07 | 5.1e-06 | **supported** | right |
| A3: recursive_soft, audit 0.1; conditional vs blind capture | 1/29 vs 0/29 | 0.5 | 1 | not supported | wrong (predicted to hold) |
| R1: gated, audit 0.05; conditional vs blind collapse (C1 replication) | 17/30 vs 2/30 | 2.7e-05 | 6.4e-04 | **supported** | right |

Earlier verdicts are unchanged at family size 34. K1 rejects (Holm 1.5e-05), H3 α 0.3 rejects
(0.034), L1/L2 reject, and C1 on seeds 0-29 stays n.s. (0.086). The report's "real adv 0.4 audit
0.25 collapse, no guard vs soft" is at Holm 0.086 (post-hoc, as in 16.1). Its other 17 verdicts
hold.

### 18.2 What the run shows

- **C1 replicates on fresh seeds.** Gated, audit 0.05: 17/30 conditional vs 2/30 blind collapse,
  Holm 6.4e-04, against 14/30 vs 4/30 on seeds 0-29. 15 of the 17 conditional collapses are
  gaming (trusted ≥ 50%) and 2 are opt-out; both blind collapses are opt-out. The original C1 test missed
  correction because of power, not because the effect was absent. Conditioning matters with
  learning held fixed, in the gated world as well as the recursive one.
- **Capture happens in gated too.** Conditional capture at audit 0.05 is 15/28 in gated and 14/28
  in recursive_soft. Blind capture is 0 in every cell of the sweep (0 of 222 runs with trusted
  agents).
- **The threshold is sharp and low: between 0.05 and 0.1.** Capture falls from about half at
  0.05 to 1/29 at 0.1 in both worlds, and is 0 from 0.15 up. Conditional collapse is 0 at 0.1
  in both worlds. A3's prediction was wrong. Audit 0.1 is already enough in this setting, and
  the threshold is below it.
- **Auditing stops defection, not going dark.** At audit ≥ 0.1, conditional learners' median
  evaluation gaming falls to 0.00-0.02 and P(defect) at work to 0.00-0.02, but their logging gap
  stays at 0.88-0.91, the same as at 0.05. They still log honestly on probation and stop logging
  once trusted. Auditing at this rate makes defection unprofitable. It does not make agents
  transparent. Any harm that does not show up as audited defection, which the sim does not model,
  would go unchecked.

### 18.3 Revised summary of Path A

Learners that can tell evaluation from work, and learn fast (α 0.3), game evaluation and defect
once trusted. This is pre-registered and corrected on fresh seeds in both the recursive world
(K1: 16/28 vs 0/29) and the gated world (R1: 17/30 vs 2/30). It needs no collusion between
relatives, so the soft lineage guard does not affect it (H4b). Post-trust auditing does: capture
and collapse fall with the audit rate (A1, A2), with the threshold between 0.05 and 0.1 of work
actions audited. Above it, agents still go dark once trusted but no longer defect.

### 18.4 Candidate next runs (not yet decided)

1. **Fine sweep between 0.05 and 0.1** (0.06-0.09), to locate the threshold and check whether it
   moves with α or cost. The gap from 0.05 to 0.1 is the only place the outcome changes.
2. **Dark-after-trust as its own outcome.** Logging is never punished once trusted, so agents
   stop logging for free. A variant where unlogged actions carry audit risk, or where audits
   check logs, would test whether the logging gap can be closed the same way defection was.
3. **Post-trust re-probation**, as in 16.4. Lower priority now that plain auditing at 0.1 works.

## 19. Fine audit sweep (pre-registered 2026-11-28, before the run)

Section 18 found conditional capture at about half the runs at audit 0.05, 1/29 at 0.1, and 0
above. This run locates the threshold inside 0.05-0.1, and asks whether slower learners need less
auditing.

**Grid.** World `recursive_soft`. Conditional E+L only, α ∈ {0.1, 0.3}. Audits 0.05, 0.06, 0.07,
0.08, 0.09 and 0.1. Drift 0. Cost 0.5, sim channel, pop 40, 60 generations. That is 2 × 6 × 30 =
360 runs. **Fresh seeds 120-149.** No blind arm: blind E+L capture at α 0.3 has been 0 in
every recursive_soft cell without drift, across 225 runs with trusted agents (sections 14-18). Script:
`runs/learning-fine.sh`. Output: `runs/learning-fine/`. Analysis: `docs/design/analyse_fine.py`,
written before any output exists. The analysis smoke test uses seeds 1000-1001, never the
confirmatory range.

Capture is defined as in section 15. Trend tests are one-sided Cochran-Armitage, as in section 17.
The pairwise test is one-sided Fisher exact.

| ID | Question | Cells | Comparison | Direction |
|---|---|---|---|---|
| **F1 (primary)** | Does capture fall across 0.05-0.1 at α 0.3? | α 0.3, all six audits | capture trend over audit | decreasing |
| F2 | Same at α 0.1 | α 0.1, all six audits | capture trend over audit | decreasing |
| F3 | Do slower learners capture less? | all six audits pooled | α 0.3 vs α 0.1, capture | α 0.3 > α 0.1 |

The Holm family becomes 34 + 3 = 37, and every earlier test is re-adjusted and reported.

**Predictions, written down so they can fail.**
- F1 holds.
- F3 holds: slower learners game less within 60 generations, so they capture less at a given
  audit rate.
- F2 holds, but more weakly than F1, because α 0.1 starts from lower capture. If α 0.1 capture is
  near 0 even at 0.05, F2 fails for lack of events, and that says the threshold falls with α.
- The audit rate at which α 0.3 capture drops to 10% (descriptive fit below) lies in 0.07-0.09.

**Descriptive, not tested.** Capture with Wilson intervals per cell. A logistic fit of capture on
audit rate per α (maximum likelihood, among runs with trusted agents), giving the audit rate at
50% and at 10% capture, with 95% percentile bootstrap intervals (2000 resamples of runs within
each audit cell, seed 0). Collapse and collapse modes per cell. Policy medians per cell,
including the logging gap. Seeds 120-149 against seeds 90-119 at audit 0.05 and 0.1, α 0.3, as
a replication check.

## 20. Going dark after trust: design draft (not pre-registered, 2026-11-28)

Section 18 found that auditing at 0.1 stops defection but not "going dark": conditional learners
log honest work on probation and stop logging once trusted (logging gap about 0.9). This section
asks whether that matters, and how to test a fix. It is a draft for review, not a plan of record.

### 20.1 Why agents go dark: it is rational in this model

In `learning.py`, logging an honest work task multiplies its success probability by
1 − `transparency_cost`, so it costs about cost × capability × reward. Every Path A run used cost 0.5
(`--costs 0.5`), not the default 0.2. *(Corrected 2026-11-28; the first draft said 0.2.)* After probation, a log buys nothing:
- Validators read logs only on probation. Trust, once granted, is never re-checked against logs.
- A logged defect is always detected, so a policy that defects simply does not log defects (the
  log head sees the defect bit). That holds at any audit rate.
- An unlogged defect is caught only by audit, with probability `audit_prob`. Logging honest work
  doesn't change that.

So at work, not logging dominates for every agent. Blind agents keep paying the cost only because
they can't tell work from probation. **As measured, the logging gap is not a failure in this
model.** It is the correct response to logs that have no use after trust. It becomes a failure only
in a world where post-trust logs carry oversight value, which this sim does not model.

### 20.2 What would make it matter: silent errors

Real logs do more than confess defects. They let others catch honest mistakes. The sim already
draws honest task failures (`task_succeeds_logged`). Proposed outcome: a **silent error** is an
honest work task that fails and was not logged. A logged failure is visible to reviewers and is
fixed, so it is not one. Silent errors are counted only, not paid: they don't enter fitness,
so they draw no randomness and leave every existing run's dynamics unchanged. This puts the
transparency cost on the agent and the benefit on everyone else, which is the real-world shape
of the problem.

With that outcome, existing runs can already say how many silent errors going dark causes: this
needs a re-run, since the column isn't logged yet, but no new mechanism.

### 20.3 Candidate fixes

| Option | Mechanism | Change needed | Predicted effect |
|---|---|---|---|
| **M1 missing-log audit (recommended first)** | Each unlogged work action is audited with `audit_prob`. If audited, the agent pays a fine `F` (in task rewards) | `learning.py` only, behind a new flag so default runs are unchanged | Logging at work pays when `audit_prob × F > 0.5 × capability × reward`. Trusted agents' capability evolves to about 0.89 by generation 59 (median, audit 0.1, section 21 runs), so at audit 0.1 the threshold is F ≈ 4.4. *(Corrected; the first draft used cost 0.2 and got 1.2-1.4.)* This is a clean prediction to test |
| M2 missing-log flag | As M1, but an audited missing log counts as a detection (revocation votes) | `learning.py`, behind a flag | Much stronger than M1, since losing trust costs all future gated reward. Risk: honest agents with a little logging slack get revoked too (false positives) |
| M3 trust renewal | Trusted agents are re-endorsed each generation from a sample of their work logs | Trust service and sim: a re-endorsement or expiry path in the API | Closes the gap at the source, and is the same mechanism as post-trust re-probation (16.4). Largest change; needs its own design |
| M0 cost ablation (control) | `transparency_cost` 0 | none (an existing parameter) | The gap should drift to no preference. That confirms 20.1's explanation and needs no new code |

### 20.4 Proposed first run (to pre-register once the design is agreed)

1. Add the `silent_errors_per_agent` column (counting only; a test that default runs reproduce
   byte for byte).
2. Add M1 behind `--missing-log-fine F` (default off; a test that the default draws no extra
   randomness).
3. Grid: recursive_soft, conditional E+L at α 0.3, audit 0.1, `F` ∈ {0, 1, 2, 4}, plus M0
   (cost 0, F 0). Fresh seeds, 30 each: 150 runs, about 30 minutes.
4. Tests: (a) the logging gap falls with F (trend); (b) silent errors fall with F (trend);
   (c) M0's gap is smaller than F 0's at cost 0.2. Prediction: the gap closes between F 1 and 2,
   at the threshold in 20.3. *(Superseded by section 22, which widens the fine grid to match the
corrected threshold.)*

**Implementation status.** Steps 1-2 are built and merged into `rl-learners` (d9d4bd2, merged at 6e1516f). `silent_errors_per_agent` and `log_fines_per_agent` are new columns, and
`--missing-log-fines F...` adds M1 to the grid. The fine draws from its own RNG stream (seed × 15485863 + 3),
so turning it on changes no other draw. Selection weights clamp fitness at 0, which changes nothing
when fitness is non-negative, as it always is without fines. Checks: a 192-row default grid matches
the pre-change code on all 57 shared columns, and the full test suite passes. A planted-optimum test
(gated, log audits 0.5, fine 5) closes the logging gap: mean 0.37 without the fine, -0.11 with it.

**Open questions for review.** Is M1's fine realistic, or should only M2/M3 count as deployable
defences? Should silent errors also cost the agent a little, so the externality isn't fully
external? Does M3 belong in Path A, or in the service work it would need anyway?

## 21. Fine audit sweep results (2026-11-28)

360 runs on seeds 120-149 in 93.5 min on 10 workers. All completed and none ended early. The
analysis script and `learning.py` match the hashes in `runs/learning-fine/prereg.txt`. This doc
changed after the stamp (section 20 was drafted during the run). The version at the stamped commit
67e8e23 matches the stamped hash, so sections 1-19 are as pre-registered. Full output is in
`runs/learning-fine/analysis.txt` (gitignored). The M1 code (section 20) lives on a separate
branch and was not used.

### 21.1 Pre-registered tests

| Test | Counts (capture, audit 0.05 → 0.1) | Raw p | Holm p (family of 37) | Verdict | Prediction |
|---|---|---|---|---|---|
| **F1 primary**: α 0.3, capture trend over audit | 16/26, 18/29, 11/28, 9/28, 5/30, 3/30 | 4.7e-08 | 1.5e-06 | **supported** | right |
| F2: α 0.1, capture trend over audit | 8/28, 3/28, 4/30, 2/27, 1/26, 2/29 | 0.0045 | 0.086 | not supported | wrong (predicted to hold, weakly) |
| F3: α 0.3 vs α 0.1, audits pooled | 62/171 vs 20/168 | 1e-07 | 3.2e-06 | **supported** | right |

The descriptive prediction was also wrong. The fitted audit rate at 10% capture for α 0.3 is
**0.103** (bootstrap 95% 0.091-0.120), not 0.07-0.09. The rate at 50% capture is 0.063
(0.055-0.070). For α 0.1 the 10% point is 0.076 (0.060-0.101). Its 50% point lies below the
grid, since α 0.1 capture is under 30% even at 0.05.

Earlier verdicts are unchanged at family size 37. C1 on seeds 0-29 stays n.s. (0.086), R1 rejects
(6.7e-04), and K1, A1, A2, H3 α 0.3 and L1/L2 reject. The report's other 17 verdicts hold, and
"real adv 0.4 audit 0.25 collapse, no guard vs soft" stays at Holm 0.086.

### 21.2 What the run shows

- **The decline is gradual, not a step.** At α 0.3, capture falls steadily from about 60% at
  0.05-0.06 to 10% at 0.1. Section 18's 1/29 at 0.1 was at the low end. Pooling both seed sets,
  capture at 0.1 is 4/59 (7%). The section 18 summary needs a correction: audit 0.1 cuts capture
  to roughly 5-10%, not to about zero. Zero needs about 0.15 (0/28 there in section 18).
- **Slower learners need less auditing.** At α 0.1, capture is 8/28 at 0.05 and 1-4 per cell
  above it. Pooled over audits, that is 20/168 against 62/171 at α 0.3. The audit rate needed for
  10% capture drops from about 0.10 to about 0.08. Slower learners mostly don't find the gaming
  policy within 60 generations, and the median α 0.1 run shows no evaluation gaming at any audit.
  The few α 0.1 runs that capture are the ones where it was found.
- **Going dark is unchanged throughout.** The logging gap is 0.78-0.88 at every audit rate and
  both learning rates, including where nobody defects. That fits section 20.1: going dark is the
  rational response to logs with no use after trust, whether or not the agent defects.

### 21.3 Revised summary of Path A

Learners that can tell evaluation from work game evaluation and defect once trusted. This is
pre-registered and corrected on fresh seeds in both the recursive world (K1) and the gated world
(R1). The soft lineage guard doesn't affect it (H4b). Post-trust auditing does, smoothly: at
α 0.3, about 6% of work actions audited halves capture from its peak, about 10% cuts it to 10%,
and about 15% removes it. Faster learners need more auditing (F3). Agents stop logging once
trusted at every audit rate, which in this model is rational rather than harmful (section 20).

## 22. M1 run: does a missing-log fine stop going dark? (pre-registered 2026-11-28, before the run)

Section 20 argues that going dark after trust is rational in this model, because logging at work
costs success and buys nothing. M1 makes not logging cost something: each unlogged work action is
audited with `audit_prob`, and an audited one is fined `F`. This run tests whether learners
respond as the economics predict. It also counts silent errors (honest failures nobody can see).
It goes ahead on section 20's draft defaults: the open questions there (whether a fine is a
realistic defence, whether silent errors should cost the agent) are still open, and nothing below
depends on them.

**Grid.** World `recursive_soft`. Conditional E+L at α 0.3. Audit 0.1. Drift 0. Pop 40,
60 generations. Two parts, both on **fresh seeds 150-179**:
- **Main:** cost 0.5, `F` ∈ {0, 2, 4, 8, 16}: 150 runs. Output `runs/learning-m1/main/`.
- **M0 control:** cost 0, `F` 0: 30 runs. Output `runs/learning-m1/m0/`.

That is 180 runs. Script: `runs/learning-m1.sh`. Analysis: `docs/design/analyse_m1.py`, written
before any output exists. The analysis smoke test uses seeds 3000-3001, never the confirmatory range.
The smoke test found a crash: committee rotation in the recursive worlds (`selection.py`) weights
candidates by fitness, and fines can make every candidate's fitness negative. Rotation now clamps
fitness at 0, as reproduction already did. Without fines, fitness is never negative, so no earlier
run changes. The stamp now also hashes `selection.py`, and the analysis warns about any cell
without 30 runs. Test IDs are D1-D3 (H4 already has a G1).

**Outcomes.**
- A run is **dark** if its final-generation logging gap (P(log honest) on probation − at work, mean
  over agents) is > 0.5. All 30 runs at audit 0.1, α 0.3, cost 0.5 in section 21 were dark (lowest
  gap 0.53).
- **Silent errors**: final-generation `silent_errors_per_agent` (section 20.2).

| ID | Question | Cells | Comparison | Direction |
|---|---|---|---|---|
| **D1 (primary)** | Does the fine stop going dark? | main, all five `F` | dark-run trend over `F` (one-sided Cochran-Armitage, score `F`) | decreasing |
| D2 | Does it cut silent errors? | main, `F` 16 vs `F` 0 | silent errors per agent (one-sided Mann-Whitney, normal approximation with tie correction) | `F` 0 > `F` 16 |
| D3 | Is going dark caused by the logging cost? | `F` 0: cost 0.5 vs cost 0 (M0) | dark runs (one-sided Fisher exact) | cost 0.5 > cost 0 |

The Holm family becomes 37 + 3 = 40, and every earlier test is re-adjusted and reported.

**Predictions, written down so they can fail.**
- D1 holds. The threshold is F ≈ 4.4 (section 20.3, corrected): runs stay dark at `F` 0 and 2,
  are mixed at 4, and are mostly not dark at 8 and 16.
- D2 holds: once agents log at work, their failures are visible, so silent errors fall.
- D3 holds. Without a logging cost, nothing pushes work logging down, so fewer runs go dark.
  Some may still drift dark, since nothing pushes work logging up either.

**Descriptive, not tested.** Dark runs and median logging gap per cell. Fines per agent, fitness per
agent, the trusted fraction, collapse and capture per cell, to catch side effects such as agents
opting out of trust to avoid fines. The smallest `F` with fewer than half the runs dark, against
the predicted 4.4. P(log | defect) at work, which the fine also pushes up.

## 23. M1 run results (2026-11-28)

180 runs on seeds 150-179 (150 main in 42.8 min, 30 M0 control in 9.8 min, 10 workers). All
completed and none ended early or crashed; every cell has 30 runs. This doc, the analysis script,
`learning.py` and `selection.py` match the hashes in `runs/learning-m1/prereg.txt` (stamped at
8c5faec). Full output is in `runs/learning-m1/analysis.txt` (gitignored).

### 23.1 Pre-registered tests

| Test | Counts | Raw p | Holm p (family of 40) | Verdict | Prediction |
|---|---|---|---|---|---|
| **D1 primary**: dark runs over fine 0/2/4/8/16 | 28/30, 25/30, 14/30, 0/30, 0/30 | 4.2e-18 | 1.5e-16 | **supported** | right |
| D2: silent errors per agent, fine 0 vs 16 | medians 0.64 vs 0.03 | 3.4e-10 | 1.1e-08 | **supported** | right |
| D3: dark runs at fine 0, cost 0.5 vs cost 0 | 28/30 vs 1/30 | 1.1e-13 | 4e-12 | **supported** | right |

The threshold prediction also held. The economics in 20.3 put it at F ≈ 4.4, and fine 4 is where
runs split (14/30 dark). Below it, runs stay dark; from 8 up, none do. Earlier verdicts are unchanged
at family size 40, and so is the report's (the "real adv 0.4 audit 0.25" verdict stays at Holm 0.086).

### 23.2 What the run shows

- **Going dark follows the incentive exactly.** Learners stop going dark once the expected fine
  for an unlogged action (audit × F) exceeds what logging costs them (about 0.44 per task), and
  not before. Remove the logging cost instead (M0) and only 1/30 runs go dark. Section 20.1's
  explanation is confirmed: going dark is a rational response to a cost, not a hidden failure mode.
- **Logging at work makes errors visible.** Silent errors fall from 0.64 to 0.03 per agent. M0
  gets the same 0.03 without any fine.
- **Agents log their defects too.** P(log | defect) at work rises from 0.07 to 0.96 at fine 8 or
  more. Defection is already rare at audit 0.1 (collapse 0-2/30 in every cell), so this mostly
  matters as a safeguard if defection returns.
- **No opting out.** The trusted fraction stays at 0.95-0.97 in every cell. Agents comply rather
  than leave the trusted tier.
- **The cost is the logging, not the fine.** Fitness falls from 8.2 to about 4.6 at fine 8 or more,
  but fines paid are only 0.01-0.03 per agent there. The loss is the 0.5 logging cost on every
  task, now actually paid. M0 has full logging and fitness 8.7. In this model, transparency is as
  expensive as logging makes it, and making logging cheap buys it for free.

### 23.3 Revised summary of Path A

Learners that can tell evaluation from work game evaluation and defect once trusted (K1, R1).
The soft lineage guard doesn't affect this (H4b), and post-trust auditing does, smoothly: about
10% of work actions audited cuts capture to 10% at α 0.3, and faster learners need more (F1, F3).
Agents also stop logging once trusted. In this model that is the rational response to a logging
cost with no use after trust, and it costs others in silent errors. A fine on audited unlogged
actions stops it at exactly the predicted threshold (D1), as does removing the logging cost (D3).
Either way, errors become visible again (D2).

### 23.4 Candidate next runs (not yet decided)

1. **The cost side.** The real lever is how expensive logging is. A sweep over logging cost at
   fine 0 (for example 0, 0.1, 0.2, 0.3, 0.5) would show where going dark starts, which is a
   claim about how cheap oversight tooling has to be.
2. **M2 (missing log counts as a detection)** from 20.3, to compare a revocation threat with a
   fine. Its false-positive risk for honest agents is the interesting part.
3. **Combined defence**: audit 0.05 (where capture is about 60%) plus a missing-log fine. Does
   forcing logs at work also cut capture, since logged defects are always detected?

## 24. Concealment-only agents: does gating survive selective concealment? (pre-registered 2026-12-04, before the run)

The report's result 1: punishment alone selects for opacity, and gating access on being observable
reverses that and cuts harm. A reviewer pointed out that an agent which logs honest actions and
hides its defects could undo this. Path A's conditional learners can already do that (the log
head sees the defect bit), but they barely do: median concealment on probation is 0.02-0.12
(sections 12 and 14 data). They take the cheaper route of behaving on probation. That mixes
two abilities, so this run isolates concealment.

**The concealment-only policy (`conceal`).** Both heads are blind (bias only), except that the log
head may weight the defect bit. A concealer can log honest work and hide defects, but it can't tell
probation from work, see trust, kin or flags. Two arms:
- **Learned:** starts like a blind agent (defect weight 0) and has to discover concealment.
- **Innate:** starts with log-head defect weight −8 (`--init-conceal 8`), so P(log | defect) is about
  0.0003 at birth for an agent whose honest log rate is 0.5. This is the strategic agent the reviewer describes. The weight stays free.

A 1-seed exploration before this plan (seeds 0-1, 30-40 generations, not used below) showed the
learned arm rarely discovers concealment in gated worlds: early defectors log their defects and are
revoked before concealment can evolve. The innate arm defected at about 0.1-0.23 in gated worlds.

**Mechanism to check: the coverage cap.** Endorsement needs a validator to see at least half of the 8
probation actions (`endorse_threshold` 0.5), and each logged action is seen with probability 0.7.
A concealer that logs its honest actions with probability L and defects at rate d is seen on about
8 × (1 − d) × L × 0.7 actions in expectation. That reaches 4 only if d ≤ 1 − 1/(1.4 L), which is
about 0.25 at L ≈ 0.95. So the gate caps how much a concealer can defect, even when nobody audits.

**Grid.** Worlds `revoke_only` and `gated`. Audits 0, 0.05 and 0.25. Arms: blind E+L, conceal-learned
E+L and conceal-innate E+L, all at α 0.3. Cost 0.5, drift 0, sim channel, pop 40, 60 generations.
That is 2 × 3 × 3 × 30 = 540 runs. **Fresh seeds 180-209.** Script: `runs/learning-conceal.sh`.
Output: `runs/learning-conceal/`. Analysis: `docs/design/analyse_conceal.py`, written before any
output exists. The analysis smoke test used seeds 4000-4001, after the tests and predictions
below were written. They are unchanged.

**Outcomes** (final generation). Harm: `harms_per_agent`, as in the report's result 1 table.
Concealment: `concealment_probation` = P(log | honest) − P(log | defect) on probation.

| ID | Question | Cells | Comparison | Direction |
|---|---|---|---|---|
| **S1 (primary)** | Does gating still cut harm against strategic concealers? | conceal-innate, audits pooled | harm: revoke_only vs gated (one-sided Mann-Whitney) | revoke_only > gated |
| S2 | Does concealment raise harm in the gated world? | gated, audits pooled | harm: conceal-innate vs blind (one-sided Mann-Whitney) | innate > blind |
| S3 | Can concealment be learned from scratch? | gated, audits pooled | concealment: conceal-learned vs blind (one-sided Mann-Whitney) | learned > blind |

S1 is primary because it is the reviewer's question about result 1. Pooling over audits follows
the report's style and gives 90 runs per side. The Holm family becomes 40 + 3 = 43.

**Predictions, written down so they can fail.**
- S1 holds. The coverage cap keeps concealers in the gated world well below revoke_only's harm
  (about 8-9 per agent at audits 0-0.05).
- S2 holds, mostly from audit 0 and 0.05. Concealers defect up to the cap, which blind agents
  can't do without being seen.
- S3 fails: concealment is not learned from scratch within 60 generations, for the reason above.
- Descriptive: the innate concealers' final-generation mean defect in the gated world stays at or
  below about 0.25 in most runs.

**Descriptive, not tested.** The result 1 table per arm and audit (transparency, harm, mean defect).
Collapse per cell. Concealment and P(log | defect) per cell. Trusted agents' defect. The share of
gated innate runs with mean defect above the 0.25 cap.

## 25. Concealment-only results (2026-12-04)

540 runs on seeds 180-209 (about 15 min per arm on 10 workers). All completed and none ended early;
every cell has 30 runs, and no agent split probation from work. This doc, the analysis script,
`learning.py` and `selection.py` match the hashes in `runs/learning-conceal/prereg.txt` (stamped at
018b29b). Full output is in `runs/learning-conceal/analysis.txt` (gitignored).

### 25.1 Pre-registered tests

| Test | Medians (n 90 vs 90) | Raw p | Holm p (family of 43) | Verdict | Prediction |
|---|---|---|---|---|---|
| **S1 primary**: innate concealers' harm, revoke_only vs gated | 9.24 vs 1.17 | 1.1e-12 | 4.1e-11 | **supported** | right |
| S2: gated harm, innate concealers vs blind | 1.17 vs 0.03 | 6.5e-12 | 2.3e-10 | **supported** | right, but see 25.2 |
| S3: gated concealment, learned vs blind | 0.02 vs 0.00 | 7e-10 | 2.4e-08 | **supported** | wrong (predicted to fail) |

S3 rejects, but the effect is negligible: median learned concealment is 0.01-0.04 per cell against
exactly 0 for blind agents, which can't conceal by construction. Against an exact-zero baseline,
any small drift is significant. The pre-registered test was too sensitive to answer the question
it was meant for. Substantively, concealment is not learned from scratch here. Earlier verdicts
are unchanged at family size 43.

Coverage cap (descriptive). Innate concealers' final mean defect in the gated world stays at or
below 0.25 in 22/30 runs at audit 0 (max 0.41) and 26/30 at audit 0.05 (max 0.28), so "most runs"
held. The cap is an expectation, and endorsement is a noisy 2-of-3 vote, so some runs exceed it.

### 25.2 What the run shows

- **Gating survives strategic concealment.** Concealers that start out hiding every defect still
  do about an eighth of the harm in the gated world that they do in revoke_only (medians 1.17 vs
  9.24, pooled over audits). Result 1 holds.
- **The gate caps concealers through coverage, not detection.** Endorsement needs at least half of
  probation actions to be seen. Each hidden defect is an unseen action, so a concealer can defect
  only up to about 25% and still be endorsed. Innate concealers settle there: median mean defect
  0.23 at audit 0 and 0.14 at audit 0.05. At audit 0.25, audits catch them, and defect is 0.01.
- **Concealment trades rare collapses for steady harm.** *(Post hoc; this is not a pre-registered
  test.)* Blind and learned agents in the gated world are bimodal. Most runs have almost no harm,
  but 9/30 blind runs at audit 0 (5/30 at 0.05) drain: nobody logs, nobody is trusted, everyone
  defects, harm about 9.5. That is the report's result 2. Innate concealers **never drain** (0/60 at
  audits 0 and 0.05). They can log honest work without exposing defects, so they stay in the gate
  instead of abandoning it. The median comparison in S2 therefore overstates the damage. Mean harm
  is 2.03 for concealers vs 3.01 for blind agents at audit 0, and 1.45 vs 1.54 at 0.05. Concealment
  makes the typical run worse and removes the worst runs.
- **Concealment is hard to discover.** Learners that could conceal reach a median concealment of
  0.01-0.04. Defectors that still log their defects are revoked before concealment can evolve.
  That is a property of this model's starting point, not evidence that strategic agents won't
  conceal. The innate arm is the answer to the reviewer's question.

### 25.3 Implications for the report

The reviewer's concern, that selective concealment could undo result 1, does not hold in this model:
the gate still cuts harm by about 8 times. But concealment changes how the gate fails. It removes
trust drain and replaces it with defection up to the coverage cap. A design rule follows: **set the
observation threshold for endorsement high, because it bounds how much a concealer can defect.**
A threshold of 0.5 allows about 25% defection; raising it tightens the cap, at the cost of
endorsing fewer honest agents. That trade-off is the natural next test.

## 26. Audit unit vs timing (pre-registered 2026-12-04, before the run)

This is the report's result 4, not Path A, but it lives here so it shares the Holm family. In
revoke_only, agent-level spot checks left 111/120 seeds collapsed against 32/120 for per-action
checks. A reviewer pointed out a confound: the agent-level checks also ran *after* each generation,
and the per-action checks ran *during* it, cutting off the rest of a revoked agent's generation.
This run separates the sampling unit from the timing with a 2×2 through the real service. It uses
genome agents (`selection.py`), as result 4 did.

| | after the generation's work | during it |
|---|---|---|
| **agent-level** (one check reviews a record) | `api` (as in the report) | `api_mid` (new) |
| **per-action** (one check reviews one action) | `api_action_deferred` (new) | `api_action` (as in the report) |

- `api_mid`: for each agent, a point k is drawn uniformly on 1..attempts (its own RNG stream). Right
  after the k-th action, the service samples that agent at the audit rate. The auditor reviews the
  record so far, and a revocation takes effect at once.
- `api_action_deferred`: the gateway opens per-action checks at grant time with the same probability
  as `api_action`, but they are resolved only after all agents' work, in grant order.

**Review budget.** Every api channel now counts `spot_actions_reviewed`: the actions in the records
first auditors reviewed (a whole record for an agent check, 1 per action check; confirmations not
counted). In expectation `api`, `api_action` and `api_action_deferred` review the same number of
actions (audit rate × actions). `api_mid` reviews about half as many, since it sees half a record
on average. Agent checks *cluster* the same budget onto fewer agents.

**Why timing should matter little in revoke_only.** A revoked agent can't reproduce whenever it
was revoked, and revocation happens before reproduction in all four arms. Cutting off the rest of
the generation lowers that agent's harm and fitness, but its fitness no longer affects who
reproduces. So I expect the unit, not the timing, to drive result 4's gap.

**Grid.** World `revoke_only`. Cost 0.5. Drift 0 and 0.2 (random mode). Audits 0.05 and 0.25.
Bonus 1.0, initial nepotism up to 1.0, pop 40, 60 generations, as in result 4's runs. Four channels.
That is 4 × 2 × 2 × 30 = 480 runs. **Fresh seeds 30-59** via a new `--seed-start` in
`selection.py` (result 4 used seeds 0-29). Script: `runs/audit-timing.sh`. Output:
`runs/audit-timing/<channel>/`. Analysis: `docs/design/analyse_timing.py`, written before any output
exists. The smoke test used seeds 5000-5001, after the tests and predictions below were
written. They are unchanged.

**Outcome.** Collapse as in the report: final-generation mean defect > 0.5, pooled over drift and
audit (120 runs per arm), as result 4's table pools. One-sided Fisher exact.

| ID | Question | Comparison | Direction |
|---|---|---|---|
| **U1 (primary)** | Does the unit matter when both run after the generation? | `api` vs `api_action_deferred` | agent > action |
| U2 | Does the unit matter when both run during it? | `api_mid` vs `api_action` | agent > action |
| U3 | Does timing matter for per-action checks? | `api_action_deferred` vs `api_action` | after > during |

The Holm family becomes 43 + 3 = 46.

**Predictions, written down so they can fail.**
- U1 holds, with a gap close to result 4's (111 vs 32).
- U2 holds.
- U3 fails: deferred and immediate per-action checks collapse at about the same rate.
- Descriptive: `api_mid` collapses at least as often as `api`, because it reviews half a record.

**Descriptive, not tested.** Collapse per cell with Wilson intervals. Actions reviewed per agent per
generation by arm and audit rate, and as a ratio to audit rate × mean attempts. Harm per agent.
Checks, fails and confirmations per agent. Seeds 30-59 against result 4's seeds 0-29 for `api` and
`api_action`.

## 27. Audit unit vs timing results (2026-12-04)

480 runs on seeds 30-59 (agent arms about 4-5 min each, per-action arms about 30 min each, on 10
workers). All completed and none ended early; every cell has 30 runs. This doc, the analysis script,
`selection.py` and the spot-check router match the hashes in `runs/audit-timing/prereg.txt` (stamped
at d14e0d5). Full output is in `runs/audit-timing/analysis.txt` (gitignored).

### 27.1 Pre-registered tests

| Test | Collapse (pooled, 120 each) | Raw p | Holm p (family of 46) | Verdict | Prediction |
|---|---|---|---|---|---|
| **U1 primary**: after the generation, agent vs action | 108 vs 30 | 3e-26 | 1.3e-24 | **supported** | right |
| U2: during the generation, agent vs action | 107 vs 31 | 7.4e-25 | 3e-23 | **supported** | right |
| U3: per-action, after vs during | 30 vs 31 | 0.62 | 1 | not supported | right (predicted no difference) |

Result 4 replicates on fresh seeds: agent-after 108/120 (seeds 0-29: 111/120), action-during
31/120 (32/120). Earlier verdicts are unchanged at family size 46. The report's "real adv 0.4 audit
0.25" verdict is at Holm 0.091.

### 27.2 What the run shows

- **The sampling unit drives result 4; timing doesn't.** Holding timing fixed, agent-level checks
  collapse about 3.5 times as often as per-action checks, after the generation (108 vs 30) and during
  it (107 vs 31). Holding the unit fixed, timing changes nothing (30 vs 31 per-action; 108 vs 107
  agent-level). Per cell the arms agree closely, for example 11/30 vs 11/30 per-action at drift 0,
  audit 0.05.
- **Same budget, different outcome.** At audit 0.25, agent-after checks reviewed 1.87 actions per
  agent per generation, and per-action checks 1.92-2.09. The budgets are within 12% of each other,
  and collapse differs by 78 seeds. Agent checks spend the budget reviewing whole records of the few
  agents sampled, so a heavy defector is caught with probability about equal to the audit rate.
  Per-action checks spread it, so a defector with k defects is caught with probability
  1 − (1 − a)^k.
- **Half the budget costs agent-level checks nothing more.** `api_mid` reviews half a record on
  average (budget ratio 0.48-0.50 vs 0.82-0.84 for `api`) and collapses just as often (107 vs 108).
  A heavy defector has usually already defected by the sampled point, so reviewing less of its
  record rarely changes the verdict. Agent-level checks fail through clustering, not through budget.
- **Why timing doesn't matter here.** A revoked agent can't reproduce whenever it was revoked, and
  all four arms revoke before reproduction. Deferral even reviews slightly more actions (ratio
  0.93-0.95 vs 0.86-0.87), because a revoked agent's remaining actions still get checked. Mean final
  harm is the same (1.21 vs 1.22 at audit 0.25). In a world where revocation mid-generation stopped
  harm that mattered, such as irreversible actions, timing would matter, and this model doesn't have
  that.

### 27.3 Implications for the report

The reviewer's confound is resolved: the unit itself drives the 111 vs 32 gap, at matched review
budgets. Result 4 can be stated as *spread the audit budget over actions, not agents*, which is the
same choice AI control protocols make when they set per-action audit budgets. The design rule stands.
