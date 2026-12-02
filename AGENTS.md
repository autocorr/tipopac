# AGENTS.md

This is a clean-Python rewrite of the legacy CASA task `tipopac` (VLA
tipping-curve opacity / Tcal estimation). The package is `tipopac` under
`src/tipopac/`.

- `design/design.md` — the spec / requirements contract. Check it
  first for ambiguities concerning API shape, schema, fit modes, the
  Stage-A/Stage-B fit architecture, or acceptance criteria. Flag
  disagreements with code and raise them to the user.
- `vendor/tipopac_v2.6/lastversion/tipping/private/task_tipopac.py` —
  **read-only** legacy reference (~1900 lines). Useful for
  understanding behaviour; do not import from it and do not modify it.
- `old_context/` — superseded design notes (`initial_design.md`,
  `independent_tau_fit.md`, `model_refactor.md`, …). Historical
  context only; `design/design.md` overrides any of these on conflict.
- `references/ms_v2_memo_229.html` — MeasurementSet v2 spec.

## Toolchain & commands

`uv` with `pyproject.toml` + `uv.lock`. Python ≥ 3.13. Always use
`uv run python`, never bare `python` (if `uv`'s global cache is read-only
inside a sandbox, invoke `.venv/bin/{python,pytest,ruff,ty}` directly).

```bash
uv sync                                # install / sync deps
uv run pytest                          # non-slow, non-network tests (default via pyproject.toml addopts)
uv run pytest -m ""                    # all tests (including slow integration & live network)
uv run pytest -m slow                  # integration tests only (needs data/tip_test.ms & data/tip_test.sdm)
uv run ruff check . && uv run ruff format .
uv run ty check src/tipopac            # type-check — `ty`, NEVER mypy
```

Integration tests are gated by `pytest.mark.slow` (requiring the ~7 GB MS at
`data/tip_test.ms` and SDM at `data/tip_test.sdm`) and live Open-Meteo tests by
`pytest.mark.network`; both are deselected by default via `pyproject.toml`
`addopts`.

## Conventions that aren't visible from any one file

- **`design/design.md` is the contract.** If implementation forces a
  change to the schema, the fit architecture, the anchor algorithm,
  or acceptance criteria, update `design/design.md` in the same
  commit. Do not let code-vs-doc skew accumulate silently.
- **The canonical `xarray.Dataset` schema is defined in
  `src/tipopac/schema.py` and spec'd in design.md §4.** Both readers
  (MS, SDM) must produce the same dataset; the SDM↔MS column-mapping
  table in design.md §3 is the parity contract, not something to
  re-derive.
- **Antenna dim is retained even when degenerate.** `tau_zenith`
  carries an `antenna` dim in both modes; under `independent_tau_solve`
  the per-antenna values broadcast equal. Same for `pwv(antenna)`.
  Downstream code simplification — deliberate.
- **Time axis is per-scan-local and NaN-padded.** No MultiIndex; the
  `flag` array masks the pad. `flag` is a uint8 reason bitmask
  (`schema.FlagBit`); test it with `schema.flagged` / `!= 0`, never `~`. Reductions over `time` must go through
  `schema.apply_flags(ds, var)`, never `ds[var]` directly. The two
  sanctioned exceptions (design.md §4.1) are `fit.valid_samples` on the
  numpy fit path and station-level weather, which takes no flag mask.
- **Online-flag application is one interval-overlap expression**, not
  the four-case interval expansion at v2.6 lines ~1117–1199. If a
  contributor reintroduces case splitting, push back.
- **am runs once per analysis** (during `build_atm_grids`), never
  inside the per-sample fit loop. Stage B is a 1-D bounded scalar
  fit against the precomputed `PwvGrid` — no second am call.
- **Local `amwrap/`** is a checkout; the reproducible pin is the git
  URL in `pyproject.toml` `[tool.uv.sources]`.
- **"No CASA at runtime"** means no `buildmytasks` and no `casa`
  process. `casatools.table` / `casatools.calibrater` are ordinary
  imports used by readers and the caltable writers.
- **v2.6 numerical parity is not tested.** The rewrite uses
  radiometer-eq σ + `soft_l1` + single-tier bounds + an identifiability
  ratio in place of v2.6's unit-weight L2 + 2σ clip + 3-pass bound
  escalation + geometric `dz`/`min(z)` gates, so drift is expected;
  testing is regression-focused instead.
- **`data/` is a symlink** to `../data/`. The MS is large and shared;
  don't write to it.

## Multi-agent roles & orchestration

- Specialist agent roles live in `.agents/agents/` (`explorer`, `implementer`,
  `reviewer`, `verifier`).
- For substantial multi-module feature work, activate the `feature-swarm` skill
  (`.agents/skills/feature-swarm/SKILL.md`) to coordinate the
  Explorer → Implementer → Reviewer → Verifier pipeline.
