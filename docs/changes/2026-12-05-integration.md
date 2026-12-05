---
type: change
status: merged
updated: 2026-12-05
---

# `integration`

## Summary

The branch brings the five reviewed branches onto `master` in one step. It holds one merge commit for each of `ksiam-animations`, `conjugacy-schematic`, `inn-schematics`, `conventions-sync` and `manuscript-plan`, in that order, and then the fixes that the merges and the checks forced. Joon reviews the conflict resolutions and the fixes here, since each branch was reviewed in its own change document.

The fixes add no feature. They remove a function that two branches had each made public, split one test for the complexity limit, move one bibliography entry into the generated source, and close the change documents of the merged branches.

## Design

No decision here meets the test for an ADR: each is undone by reverting a commit.

1. **One branch for the five merges.** The rejected alternative is to land each branch separately, which costs four round trips of merge and review for branches that are already reviewed. Undone by not merging this branch.
2. **`resolve_colors` is the one color helper.** The review of `deformation-plots` on `master` made `_curve_colors` public as `resolve_colors`, and `conjugacy-schematic` made the same function public as `curve_colors`. The two bodies are equal line for line. `curve_colors` is removed and its five callers use `resolve_colors`, because `master`'s name was reviewed later. Undone by renaming.
3. **The notebooks take the `conjugacy-schematic` side.** Joon decided on 2026-12-05 that this side holds his latest figures. The one edit follows an interface change: `inverse=True` meant "play the stages backward" when the notebook was written, and that argument is now `reverse=True`. Three cells that only `master` had are added after the strip cell, with their outputs cleared: the pullback animation on `latent_trajs`, its `fhn_inverse.mp4` export and the pullback strip. Joon asked for them on 2026-12-05, under the rule that the notebook holds the latest of each cell.
4. **`.gitignore` takes `/data/`.** Joon's pattern on `conjugacy-schematic` ignores the whole directory, which includes the two narrower patterns of `master`. No file under `data/` is tracked.
5. **Two more documents join `OLD_FORMAT`.** The `auto-docs` and `manuscript-plan` change documents were written on `master` in the earlier format, after `conventions-sync` had counted 24. The rejected alternative is to rewrite them into rounds, which would change two reviewed documents.
6. **The merged change documents close as `merged`.** Seven documents take that status in this branch, so that the rounds check skips them once `master` holds them. Their review columns are unchanged.
7. **The assembly function of `conjugacy-schematic` is dropped.** Joon decided on 2026-12-05 that `plot_conjugacy_schematic` is not written, since the figure is redrawn for the manuscript. The four drawers stay.
8. **Coarse rows for what the merges bring.** The rounds check needs a row for each of the 120 files that differ from `master`. A file that a resolution or a fix touched has its own row. The rest are covered by one row per directory or root file, because their own documents already list them.

## Bugs fixed

None. The merge of `conjugacy-schematic` left one test calling `resolve_colors` with a name that the other side had renamed, and the merge commit corrects it.

## Tests

Joon set the gate for this branch on 2026-12-05: `just check` and the test files of the plotting and the checks, at the `dev` profile. The full tier runs in CI when `master` is pushed.

- `just check`: clean at the tip.
- `just test dev tests/test_plotting.py tests/test_phase_portrait.py tests/test_checks.py tests/test_imports.py`: 83 passed in 230 s on two workers, run on the tip's code.
- `tests/test_auto_stages.py` did not run, because the session has no AUTO-07p tree. The split of its one test is checked by ruff only until CI runs the AUTO tier.

## Open issues

- **The three pullback cells of `prototype_analysis.ipynb` have not run in this notebook.** They were written for the `fhn` run with `source[:20]`, and the notebook now loads `fhn-easy` with `source[:10]`.
- **The full, slow and AUTO tiers have not run on the merged tree.** CI runs them on the push to `master`, and a failure there is fixed on a new branch.
- **The review rows marked "To be discussed" are not acted on here.** The next branch lists them as roadmap items. The plotting rows split in two. The shared drawing functions and the bijection figure follow the test-scope round, and the redesign of `phase_portrait/` waits until an animation is needed.

## Review notes

### Round 1: from `f762816`

| Change | Thoughts | Modifications |
|---|---|---|
| `.gitignore` — the conflict takes `/data/` from `conjugacy-schematic`, which covers master's two `data/**` patterns | Confirmed | None |
| `prototype.ipynb` — the `conjugacy-schematic` side, whole | Confirmed | None |
| `prototype_analysis.ipynb` — the `conjugacy-schematic` side, with `inverse=True` of its one `animate_deformation` call renamed to `reverse=True`, and the three pullback cells of `master` added without outputs | Confirmed | None |
| `src/deep_isochron/plotting/__init__.py` — master's `factor_ticks` and `resolve_colors` exports beside the schematic exports, without `curve_colors` | Confirmed | None |
| `src/deep_isochron/plotting/style.py` — `curve_colors` of `conjugacy-schematic` removed, since master's `resolve_colors` is the same function | Confirmed | None |
| `src/deep_isochron/plotting/schematic.py` — the four drawers call `resolve_colors` | Confirmed | None |
| `src/deep_isochron/plotting/deformation/figures.py` — `draw_trajectories` of `inn-schematics` with master's body: `style.halo`, `resolve_colors` and `_start_marker` | Confirmed | None |
| `tests/test_plotting.py` — both import sets, the test name `test_resolve_colors_forms`, and `resolve_colors` in the schematic test | Confirmed | None |
| `tests/test_auto_stages.py` — the row assertions of `test_the_guides_stage_table_is_what_the_stages_pass` move into `_assert_row_states_constants` and `_assert_row_states_settings`, for `C901` | Confirmed | None |
| `docs/references.bib` — the entry `koyama2026`, moved from the hand-written page of `manuscript-plan` | Confirmed | None |
| `docs/references.md` — generated again, with `Koyama & Kobayashi 2026` | Confirmed | None |
| `scripts/checks/check_changes.py` — `OLD_FORMAT` gains the `auto-docs` and `manuscript-plan` documents | Confirmed | None |
| `docs/document-conventions.md` — 26 old-format documents, counted to the day the rounds format reached `master` | Confirmed | None |
| `docs/coding-standards.md` — the same count in the row of the rounds check, and master's `updated` date kept in the conflict | Confirmed | None |
| `docs/architecture.md` — the `scripts/` tree lists both `dump_auto_problem.py` and `scripts/docs/` | Confirmed | None |
| `docs/index.md` — the `manuscript-plan` row after `conventions-sync`, and the row of this document | Confirmed | None |
| `docs/roadmap.md` — the `updated` date of `manuscript-plan` kept in the conflict, and one ledger row for this branch | Confirmed | None |
| `docs/changes/2026-10-30-auto-docs.md` — status `merged`, with the earlier status as the last line | Confirmed | None |
| `docs/changes/2026-10-30-deformation-plots.md` — the reviewed rows of master under the status `merged` | Confirmed | None |
| `docs/changes/2026-11-02-ksiam-animations.md` — the reviewed rows under the status `merged` | Confirmed | None |
| `docs/changes/2026-11-04-conjugacy-schematic.md` — the reviewed rows under the status `merged`, and ledger item 3 recorded as dropped | Confirmed | None |
| `docs/changes/2026-11-04-inn-schematics.md` — the reviewed rows under the status `merged` | Confirmed | None |
| `docs/changes/2026-11-25-conventions-sync.md` — status `merged` | Confirmed | None |
| `docs/changes/2026-12-03-manuscript-plan.md` — status `merged`, with the earlier status as the last line | Confirmed | None |
| `docs/changes/2026-12-05-integration.md` — this document | Confirmed | None |
| `docs/` — everything else under `docs/`, as the five branches left it and as their change documents list it | Confirmed | None |
| `src/` — everything else under `src/`, as the five branches left it | Confirmed | None |
| `tests/` — everything else under `tests/`, as the five branches left it | Confirmed | None |
| `scripts/` — everything else under `scripts/`, from `conventions-sync` | Confirmed | None |
| `.claude/` — the rules, hooks, settings and agent file of `conventions-sync` and `inn-schematics` | Confirmed | None |
| `.github/` — the CI change of `conventions-sync` | Confirmed | None |
| `configs/` — the configs that Joon changed on `conjugacy-schematic` | Confirmed | None |
| `.gitmodules` — from `manuscript-plan` | Confirmed | None |
| `paper` — the submodule of `manuscript-plan` | Confirmed | None |
| `CLAUDE.md` — from `conventions-sync` | Confirmed | None |
| `README.md` — from `conventions-sync` | Confirmed | None |
| `justfile` — from `conventions-sync` | Confirmed | None |
| `prek.toml` — from `conventions-sync` | Confirmed | None |
| `pyproject.toml` — from `conventions-sync` | Confirmed | None |
| `uv.lock` — from `conventions-sync` | Confirmed | None |
| `ksiam_animations.ipynb` — Joon's commit on `conjugacy-schematic` | Confirmed | None |
| `ksiam_schematics.ipynb` — from `inn-schematics` | Confirmed | None |
