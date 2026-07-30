# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

This is a tooling/orientation file, not a planning document — the guardrails' "three files total, no fourth" rule governs planning artifacts (`architecture.md`, `guardrails.md`, `fix_list.md`). This file is repo-convention documentation, the same category as a README. It doesn't count against that rule and a future session shouldn't relitigate it.

## Precedence

1. Committed repo artifacts (git history, `reports/decisions.md`, `configs/gates.yaml`)
2. `architecture.md` — authoritative blueprint (v3)
3. `fix_list.md` — prioritized work queue
4. Any prose instruction (session prompts, chat)

If a number you compute from committed data disagrees with the fix list or the blueprint, the data wins — report the discrepancy, don't silently reconcile it. **Artifacts committed before a run outrank instructions about that run.** If an instruction conflicts with a gate criterion, recorded outcome, or decision-log entry already committed, stop and report the conflict rather than rewriting history to match the instruction.

## Shell requirement

This session's default shell has no access to the project's real environment. Concretely, on this machine the harness tool runs Windows git-bash by default, which cannot `import torch`/`transformers`/`vllm` — those only exist in the WSL2 Ubuntu venv at `/root/parallax/.venv`, alongside the GPU driver passthrough.

**Every command that touches the venv, CUDA, or the model must be run inside real WSL2 Ubuntu**, not just "a bash tool." From a Windows-side shell, prefix with:

```
wsl.exe -d Ubuntu -- bash -lc "cd /root/parallax && source .venv/bin/activate && <command>"
```

Two required env vars for any vLLM run (see README "Setup"): `VLLM_WSL2_ENABLE_PIN_MEMORY=1`, `VLLM_USE_FLASHINFER_SAMPLER=0`.

**Don't build an argv-forwarding wrapper script for this.** `wsl.exe`'s Windows↔Linux interop collapses trailing arguments instead of preserving them as a clean argv array — a wrapper that does `exec wsl.exe ... -- "$@"` silently mangles any argument containing spaces or flags (confirmed by direct test). Use the explicit `bash -lc "..."` string form above, with the full command spelled out inside the quotes, every time. State which shell (git-bash prefix vs. run natively inside WSL2) any reported reproduction command assumes.

`for`-loops and other multi-statement constructs passed as a `-lc` string through this same Windows→WSL boundary have also broken unpredictably in practice (garbled word-splitting). Prefer writing anything beyond a couple of chained `&&` commands to a real `.sh`/`.py` file first, then invoke that file through the prefix above, rather than inlining control flow into the `-lc` string.

## Scope

New experiment axes, new inference engines, plugin surfaces, dashboards, or any other scope addition beyond what's explicitly authorized in the current session's instructions require explicit authorization before starting — stop and report rather than proceeding.

## Where things are

- `architecture.md` — blueprint: claim, scope, evidence ledger, phase gates, not-to-do list
- `guardrails.md` — named failure patterns from this project's own history, engineering rules, kill triggers
- `fix_list.md` — current prioritized work queue
- `configs/gates.yaml` — gate criteria as executable predicates, committed before the run each one judges
- `reports/decisions.md` — one line per gate/trigger firing: date, condition, the number that fired it
- `docs/archive/` — superseded planning documents, kept for provenance, not current
