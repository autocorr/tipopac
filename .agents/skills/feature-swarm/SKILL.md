---
name: feature-swarm
description: >-
  Orchestrate high-correctness, multi-module feature work in tipopac using a
  four-role pipeline: Explorer, Implementer, Reviewer/Auditor, and Verifier.
  Use when carrying out substantial feature work, architectural refactors, or
  physics/schema changes that warrant independent exploration, scoped
  implementation, spec auditing, and full verification gates.
---

# Feature Swarm Orchestration (`tipopac`)

Coordinate substantial feature work across four specialist roles defined in
`.agents/agents/`:

- **Explorer** (`.agents/agents/explorer.md`) — read-only spec/codebase mapping
- **Implementer** (`.agents/agents/implementer.md`) — scoped code & unit-test changes
- **Reviewer** (`.agents/agents/reviewer.md`) — independent read-only spec & correctness audit
- **Verifier** (`.agents/agents/verifier.md`) — independent test, regression & numerical gate

Skip this skill for trivial 1–2 file edits, pure Q&A, or quick probes.

## Execution Pipeline

Run the four phases in order. Do not skip or collapse Reviewer and Verifier into
the Implementer's turn—independence is the point.

### Phase 1 — Explore & Lock the Spec

1. Spawn **Explorer** (`workspace="inherit"`, `model="flash"`).
2. Have it return: governing `design/design.md` sections, affected files/callers,
   existing test fixtures, invariants/risks, and candidate disjoint file slices.
3. **Stop gate:** If Explorer surfaces a design ambiguity, schema change, or
   tension with `design/design.md`, resolve it with the user *before* writing code.

### Phase 2 — Slice & Implement

1. Decompose the work into **1–3 disjoint file slices** (no two concurrent
   implementers may touch the same file). Keep `design/design.md` edits assigned
   to one explicit owner (or the coordinator).
2. Choose workspace mode:
   - Single implementer or strictly sequential slices → `workspace="inherit"`.
   - Parallel implementers → `workspace="share"` (fast shared `.git` working
     copy per worker); integrate/merge each worker's changes cleanly on the
     coordinator before moving to Phase 3.
3. Give each **Implementer** a self-contained brief (template below). Every
   implementer must run targeted `pytest`, `ruff`, and `ty` before reporting back.

### Phase 3 — Independent Spec & Correctness Audit

1. Spawn **Reviewer** (`workspace="inherit"`) on the integrated diff plus the
   governing `design/design.md` sections.
2. Require an explicit `APPROVE` or `REQUEST_CHANGES` verdict.
3. **Loop gate:** Any `BLOCKING` or `MAJOR` finding goes back to an
   **Implementer** for fixes, followed by a re-review of the updated diff. Never
   waive a `BLOCKING` finding silently; escalate to the user if a spec decision
   is required.

### Phase 4 — Independent Verification Gate

1. Spawn **Verifier** (`workspace="inherit"`), passing any unverified assumptions
   or edge cases noted by the Reviewer.
2. Verifier runs the full suite (`uv run pytest`, `uv run ruff check .`,
   `uv run ruff format --check .`, `uv run ty check src/tipopac`, and
   `uv run pytest -m slow` when core pipeline stages are touched) plus targeted
   numerical/edge-case probes.
3. **Release gate:** Require an explicit `PASS`. On `FAIL`, route the minimal
   reproduction back to Phase 2 and re-run Phases 3–4 on the fix.

## Self-Contained Handoff Brief Template

Spawned agents start with a **clean context** (no parent chat history). Every
worker brief must include:

```text
Role: <explorer | implementer | reviewer | verifier>
Goal: <1–2 sentence objective>
Governing spec: design/design.md §<sections> (and any approved spec decisions)
Owned files / scope: <exact paths allowed to edit, or "READ-ONLY">
Context & invariants: <relevant Explorer findings or Reviewer notes>
Checks to run: <exact uv run commands>
Done when: <concrete acceptance criteria and required output format>
```

## Choosing an Antigravity Mechanism

- **Interactive `/swarm <task>`**: Best when you want named workers coordinating
  live on the shared message board (`Alt+S` / `/swarm board`). Use the role
  prompts from `.agents/agents/*.md` as the worker briefs and apply the
  workspace rules above (`share` for parallel writers, `inherit` for readers,
  reviewers, and verifiers).
- **Subagents (`invoke_subagent`)**: Best inside a normal session when the
  coordinator sequences the 4 phases directly. If a role isn't auto-registered
  as a custom subagent type in the session, define it once with `define_subagent`
  using the body of `.agents/agents/<role>.md` (`EnableWriteTools: false` for
  `explorer` and `reviewer`; `EnableWriteTools: true` for `implementer` and
  `verifier`).
- **Dynamic workflow (`run_workflow`)**: Best for repeatable fan-out audits
  (e.g., running Reviewer across multiple modules in parallel with a structured
  JSON schema before aggregating findings).
