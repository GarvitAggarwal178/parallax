# Parallax — Guardrails

**What this file is for.** The blueprint says *what to build*. This says *what not to do and why*, and *why the project has the shape it has*. Read it before starting each phase, and before publishing any number, issue, or email. It is short on purpose.

**Only two files exist for this project: the blueprint and this. If a third appears, that is itself the failure this document warns about.**

---

## Part 0 — Why this project exists at all

Retain this chain. If you forget everything else, retain this.

1. Every modern RL fine-tuning stack is split: an inference engine generates rollouts, a training backend computes gradients. Same weights, different kernels, different numbers.
2. Policy-gradient math assumes sampled tokens came from the exact policy being differentiated. When engine and trainer logprobs disagree, nominally on-policy training is silently off-policy with biased gradients. Clipping does not fix infrastructure-level off-policyness.
3. The field agrees the disease is real and is busy shipping cures — TIS, MIS, bitwise alignment, batch-invariant kernels. Almost nobody measures the disease cleanly, with controls, reproducibly.
4. **You are building the ruler, not the cure.** Measurement is winnable on a 3050 because the scarce input is rigor, not compute. Mitigation is a compute race you would enter under-resourced.
5. Tools get absorbed into frameworks. Methodologies and reference datasets get cited. So the artifact is *methodology + reference numbers + a published dataset*, not a product.

**Why measurement is defensible even as detection commoditizes:** rollout-diff and NeMo's metric already detect. Neither has a noise floor, clustered statistics, cross-engine matrices, source attribution, or an answer to the only question a practitioner has — *how much divergence is too much*. That last one is what makes the word "conformance" earned rather than borrowed.

**Why you specifically:** it is the only project on your board that forces you to compute logprobs, run fine-tunes, and read traces by hand. It closes your one demonstrated gap. That is the reason it outranks better-designed projects with zero decay.

---

## Part 1 — The four failure patterns that have already happened

These are not hypotheticals. Each occurred in this project. Learn the *shape*, because it will recur wearing different clothes.

### Pattern 1 — Post-hoc gate redefinition
**What happened:** A4 was "measurable, structured, above noise floor" — three predicates, no numbers. Results came back 2-of-3. The third was reclassified as "an open question for Phase 1" and the gate was declared passed.

**Why it's fatal:** a gate exists to be able to kill the project. A criterion with no number is a criterion you pass by deciding you passed. Once you have seen the results, any reconstruction of the criteria will be reconstructed to fit them — this is unavoidable and not a character flaw, which is exactly why the numbers must be written first.

**The guardrail:** every criterion has a number, is committed to `configs/gates.yaml` before the run it judges, and specifies its statistic. Conjunctive by default. If a criterion is meant to be disjunctive, it says so *in advance*. A criterion that cannot be given a number is deleted from the gate before running, never exempted after.

**Detection signal:** if you find yourself writing "for Phase N, not a closed question" about a criterion you just failed, stop. That sentence is the pattern.

### Pattern 2 — The harness has the bug it measures
**What happened:** a calibration gap of 0.0297 appeared at `temp=1.0, top_p=1.0`, where the sampling transform is the identity and the expected gap is exactly 0.0. It went into the report as a validation, not an alarm. The leading explanation is cast-point asymmetry — log-softmax in bf16 on one side, fp32 on the other — which would manufacture an error of the same magnitude as the entire reported signal.

**Why it's fatal:** the whole project is a measuring instrument. An instrument with unquantified self-noise produces numbers indistinguishable from its own error. Everything downstream inherits it silently.

**The guardrail:** log-softmax in fp32 from raw logits on both sides, cast points documented in `notes/cast_points.md`. HF fp32 ↔ HF fp32 must be bitwise identical before any cross-engine number is trusted. Gate criterion (d) enforces harness self-noise ≤10% of signal.

**Detection signal:** any measurement that should be exactly zero and isn't. Do not explain it away. A null that fails is the highest-information event available to you.

### Pattern 3 — Category-error conflation
**What happened:** free-running token disagreement (24%) was reported as "the noise floor" for a teacher-forced Δlogprob metric. Three distinct quantities — per-step divergence hazard, per-sequence first-divergence rate (44%), and cascade-inflated token disagreement (24%, dominated by 84–97% downstream contamination) — were merged into one number. Then a floor measured at one config was used to justify a claim at a different config.

**Why it's fatal:** it produces conclusions that sound quantitative and are unfalsifiable, because the number doesn't measure the thing the sentence claims. A reviewer who notices it discards everything else you wrote.

**The guardrail:** name the quantity before reporting it. Free-running results are E0c and carry their own separate claim. Teacher-forced floors are E0a/E0b. Cascade-inflated aggregates are never reported without the per-step hazard beside them. A floor measured at config X licenses nothing at config Y.

**Detection signal:** the same number appearing in two arguments about different things.

### Pattern 4 — Document proliferation as disguised planning
**What happened:** four planning artifacts accumulated across sessions that could not see each other, while the project had zero committed code. Two of them disagreed about whether the A1 code read was a kill criterion or a report-back. Operating "under whichever document you're holding" is optionality you exercise after the fact — which is how Pattern 1 became possible.

**Why it's fatal:** a menu is not a plan. Reading and planning feel like progress and produce no evidence. Your own rule: a week with no committed code or logged data failed, regardless of what was read.

**The guardrail:** two files, this one and the blueprint. Research phases are timeboxed to two hours, not weeks. When two documents disagree, the blueprint wins and the other is deleted — not reconciled, not kept "for reference."

**Detection signal:** you are about to open a new .md file to think in.

### Pattern 5 — Prose criteria, and the reviewer's version of post-hoc redefinition
**What happened:** a gate criterion was specified in prose ("any main effect or interaction CI excludes zero"). It was operationalized into `gates.yaml` as `ci_lo > 0.005` with a documented rationale, pre-run. After results came back at the boundary, the prose reading was invoked to relabel the outcome. The prose reading was also statistically unsound: across 31 effects at 95% CIs, ~1.5 spurious exclusions are expected under pure noise, and a 1.5%-of-variance effect pointing the wrong direction cleared it.

**Why it's fatal:** Pattern 1 does not only apply to you. It applies to anyone reinterpreting a criterion after seeing the result — a collaborator, a reviewer, an assistant. Prose criteria are ambiguous by construction, and ambiguity is what post-hoc reinterpretation feeds on.

**The guardrail:**
- Criteria are **executable predicates**, committed before the run. The encoded version is authoritative; prose is commentary.
- Any gate over a multi-effect design states a multiple-comparison correction or a pre-specified effect-size threshold. "CI excludes zero" alone is invalid when many effects are tested.
- **When an instruction conflicts with an artifact committed before the run it describes, the committed artifact wins.** Report the conflict; do not resolve it in the record.
- Separate the *process* verdict (extend / stop / retry) from the *scientific* question (is the effect material). The first is a gate label. The second is answered in the writeup with intervals, never with a word.

**Detection signal:** someone — including me — explaining why a fired trigger doesn't really count. Twice is a bad sign; three times means the gate system is decorative.

---

## Part 2 — Claims that will get you killed by the first knowledgeable reader

Each of these is a sentence you must never write. The reason is given because the reason is what generalizes.

| Never write | Why |
|---|---|
| "First tool to measure the mismatch" | rollout-diff and NeMo `gen_kl_error` exist. Any first-claim dies the moment someone searches. Position against them explicitly instead. |
| Presenting the processed-logprobs temperature trap as a finding | TRL #4159 documented and fixed it. It is calibration for your pipeline, zero novelty. |
| "GRPO with vs without TIS shows..." | TIS is a default config flag in TRL. Flipping someone else's flag is not a result. |
| A cross-engine delta without its floor | The first competent reviewer asks "how much of that is the engines disagreeing with themselves?" and you have no answer. This is the single most common way this genre of work dies. |
| A training-collapse reproduction as a headline | Collapse demos in the literature run at scales your card cannot reach. Never make success contingent on hardware you don't have. |
| Any threshold transfer to larger/MoE/multi-GPU | Your findings are single-GPU dense bf16/fp16 at ≤1B. Say so, and frame it as the slice most open-source RL users actually run. |
| A mean without a distribution | The tail is the phenomenon. A mean of 0.023 is consistent with "uniformly tiny" and with "99% zero, 1% catastrophic." |

**The honesty is the signal.** The scope statement is published verbatim, not buried. Explicit non-goals with one-sentence justifications read as senior; unstated limits read as ignorance the moment someone finds one.

---

## Part 3 — Engineering rules and their reasons

- **Engines are sealed black boxes. Never hook the model runner.** Instrumenting for per-layer tensors typically forces eager mode, which changes kernel selection, which changes the numerics you are measuring. The observer perturbs the observed. Attribution is by controlled config diffs and fp64-oracle arbitration instead — which is engine-agnostic by construction, something hooks never were. *If you catch yourself monkey-patching, stop.*
- **Teacher-forced scoring in E0a/E0b/E1/E2.** Comparing free-running generations confounds sampling randomness with numerics — two effects, one number.
- **Prompt-clustered bootstrap, never token-level.** Tokens are autocorrelated within a sequence and clustered within a prompt. Token-level CIs are fiction and a statistician will say so in one line.
- **fp32 log-softmax from raw logits on both sides, cast points documented.** See Pattern 2.
- **Importance ratio first, mean delta last.** `r = exp(logp_A − logp_B)` is what enters the gradient and what every mitigation thresholds on. Logprob deltas are its ingredients, not the decision-relevant quantity.
- **Corpus must contain rare tokens, and is frozen with a hash before any measurement.** Divergence concentrates at low-probability tokens (your own data: −1.70 vs −1.10). A corpus without them under-measures systematically.
- **Factorial with variance decomposition, not one-at-a-time.** Knobs interact — dtype × kernel especially. One-at-a-time toggling sold as attribution is wrong attribution.
- **Full environment metadata in every results file.** Versions, driver, GPU, seed, config hash, corpus hash. A number without them is unreproducible and therefore worth nothing. Non-reproducible run = discarded run.
- **One process on the GPU at a time.** 6GB forces sequential dump-and-swap. This is fine because the analysis pipeline is offline by design.
- **Every figure regenerates from `results/` with one command.** If a number in the writeup can't be regenerated by a command in the README, it doesn't go in the writeup.

---

## Part 4 — Scope creep: the named pattern, with the specific temptations

Your risk register rates over-investment **High** and it is the correct rating. Each item below is something that will feel like an improvement at the moment you think of it.

| Temptation | Why no |
|---|---|
| A third or fourth inference engine | Two engines + HF reference spans the claim. A third is collecting, not sharpening. |
| Implementing your own TIS/MIS/GSPO variant | The frameworks won that race. You measure; they fix. Crossing that line changes what the project is. |
| MoE / R3 / multi-GPU | Outside hardware reach. Stated in scope. Stays there. |
| A live divergence leaderboard site | Maintenance liability in a demo costume. A README table across versions captures the value. |
| A plugin system, a config DSL, "a framework" | The moment a plugin interface appears, senior signal has reverted to junior signal. It is a harness and a report. |
| A workshop paper | Ledger owns that slot. Splitting dilutes both. Outputs here are an engineering report and upstream issues. |
| Observability stack, traffic simulation, dashboards | Evidence, not surface. |
| Building Phase 2 before Phase 1's gate | The dose-response study is meaningless until the baseline instrument is trustworthy. Designing Phase 3 while Phase 1 is unbuilt is planning-relapse in a lab coat. |

**The general test:** does this produce *evidence*, or does it produce *surface*? Surface is anything a reader would have to take your word for, or anything that makes the repo larger without making a number more trustworthy.

---

## Part 5 — Pre-flight checklists

### Before starting any phase
- [ ] Gate criteria for this phase are written, numbered, and committed to `configs/gates.yaml`.
- [ ] The failure branch is written down. What outcome ends or repivots the project?
- [ ] Expected outcomes are pre-registered where a null is likely (e.g. flat position curves).
- [ ] Prior phase's gate genuinely passed — not passed-with-an-exemption.

### Before reporting any number
- [ ] Does it have a noise floor beside it, measured at the same config, on the same quantity?
- [ ] Prompt-clustered CI, with the clustering unit stated in the caption?
- [ ] Distribution and exceedance fractions, not just a mean?
- [ ] Full environment metadata in the results file?
- [ ] Does it regenerate from seed + config by a stranger?
- [ ] Am I certain which quantity this is, and that the sentence around it claims that same quantity?

### Before filing an upstream issue
- [ ] Minimal repro, runnable by a maintainer in under five minutes.
- [ ] Searched for prior art on this exact behavior — code, not announcements.
- [ ] Is this a quantification of documented behavior, or genuinely new? If the likely reply is "working as intended, use the flag," don't file it.
- [ ] Confounds ruled out and stated (e.g. was batch composition pinned?).

### Before sending a cold email
- [ ] It contains a specific finding, in brackets in the template. Without one, don't send.
- [ ] Nothing in it is a claim from Part 2.
- [ ] Everything cited is verified by your own runs or by a source you actually read.

---

## Part 6 — Kill triggers

**Standing conflict of interest, stated so you can watch for it.** Parallax now runs alongside SpecGuard, so killing Parallax buys hours for a project you rate as the cheapest conversion from effort to external proof. That gives you a *motive to find Parallax dead* — the exact mirror of the Phase 0 failure, same mechanism, opposite direction. Every trigger below therefore carries a number and is committed before the run that tests it. A kill without a number is as unreliable as a pass without one.

**Log every firing.** One line into `reports/decisions.md`: date, which trigger fired, the number that fired it. No exceptions.

### 6.1 Evidence triggers

| Trigger | Condition | Action |
|---|---|---|
| **Terminal kill** | (a) cross-engine mean \|Δlogp\| CI includes zero **AND** (c) cross-engine p99 \|log r\| < 5× within-engine teacher-forced floor | **KILL.** No signal, nothing to measure. One week spent. Correct outcome. |
| **Compound kill** | (c) fails **AND** batch composition was not pinned across capture processes (Phase 0.5 item 7) | **KILL.** Primary claim and repivot target die together: no cross-engine signal above floor, and the class-4 finding reduces to documented batch-composition dependence. **Most likely genuine death. Item 7 is a five-minute check — do it in the first hour.** |
| **Repivot** | (c) fails **but** batch composition *was* pinned | **NOT a kill.** Cross-process nondeterminism at fixed composition is real and unclaimed. Parallax becomes a class-4 self-consistency project — roughly 3 weeks, not 9. Re-evaluate against SpecGuard at the *new* cost. |
| **Fix** | (d) fails — cast-point asymmetry explains 0.0297 | **NOT a kill.** Repair pipeline, re-run, re-gate. Bounded by §6.3. |
| **Not a kill** | (b) fails on both position and rarity axes | Divergence present, above floor, unstructured is still measurable with a defensible null. Weakens the story; does not end it. |

### 6.2 Phase 1 triggers — write into `gates.yaml` now, not in week four

- **Empty attribution table.** E2's factorial shows no factor accounting for divergence variance beyond floor with a CI excluding zero. The attribution table is the headline artifact; nothing attributes → the differentiator is gone. **Kill.**
- **No anomaly at Phase 1 close.** Zero upstream-issue-worthy findings with a minimal repro after the full matrix. The entire conversion strategy runs on issues; no fuel means a report nobody reads. **Kill, or downgrade to "publish the dataset and stop."**
- **Preemption.** Someone ships a rigorous general harness with noise floors and clustered statistics mid-build. **Pivot** to verification-of-their-tool plus upstream issues — a two-week job, not nine.

### 6.3 Cost triggers — the ones that fire on the realistic failure mode

None of the above catches the likely outcome: Parallax producing marginal, defensible, unexciting evidence while consuming every evening. These are hard caps.

- **Phase 0.5 caps at day 5.** If 0.0297 is unexplained or HF↔HF is not bitwise identical by then → shelve Parallax, all-in on SpecGuard, revisit in a month. A pipeline you cannot debug in five days is not one you can defend in an interview.
- **Phase 1 caps at 4 weeks.** Week 6 with the matrix incomplete → stop and ship whatever E0/E1 exists as a standalone engineering note plus dataset. Partial Parallax is publishable; endless Parallax is not.
- **The SpecGuard test, weekly, one line in the log:** *did SpecGuard move this week?* **Two consecutive weeks of SpecGuard not moving → Parallax pauses**, regardless of how well Parallax is going. SpecGuard's entire value is its cost structure — CPU-only iteration, minutes-long feedback loops, and a merged upstream PR as the college-filter bypass. This rule protects it.
- **Evidence-per-week.** A week with no committed code and no logged data failed. Two consecutive → shelve.

### 6.4 Explicitly NOT kill reasons

Tedium. A null result. A hard debugging week. Discovering the effect is smaller than hoped. Under the standing conflict of interest above, you will be tempted to read each of these as a death sentence. The triggers are the numbers in 6.1–6.3 and nothing else.

---

## Part 7 — Three things to remember when it gets tedious

1. **A well-characterized null is a result.** "BF16 accumulation does not manifest measurably at 0.5B over short sequences, here is the instrument and here are the intervals" is publishable content and is more credible than a marginal positive. Your instinct will be to keep tuning until something shows up. That instinct is the enemy.
2. **The project dying at a gate is a success of process, not a failure of you.** It cost one week and produced a self-consistency finding that survives independently. Cheap death is what the gates are for. The repivot branch exists so that "the signal is inside the noise" moves the project rather than ending it.
3. **Credibility compounds through issues and reproducibility, not stars.** The published dataset — where anyone can redo your statistics without a GPU — is your hostile-questioning defense made physical. It is worth more than any figure in the writeup.