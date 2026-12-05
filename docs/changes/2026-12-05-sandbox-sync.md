---
type: change
status: in-progress
updated: 2026-12-05
---

# `sandbox-sync`

## Summary

The branch is the first one after the integration of 2026-12-05. It rewrites the body of the roadmap so that the plan comes first, fixes the basin of `BautinNormalForm`, and adds a recipe that updates the manuscript submodule. The conventions of the `sandbox` repository are its fourth part. That part is not started, and it waits for Joon's answers on which of `sandbox`'s rules apply here.

## Design

No decision here meets the test for an ADR: each is undone by reverting a commit.

1. **The roadmap body is ordered as a reader needs it.** It opens with the branches in the order they are taken, then the manuscript plan, the analysis items that are still open, and the open review themes. Joon asked for this order in the reviews of four branches. The tables of the finished phases A to D and P are removed from the body, because each of their items is a row of the *Done* ledger. The rejected alternative keeps them under a heading at the end, which leaves two lists of finished work. Undone by `git revert`, since the ledger is unchanged.
2. **The manuscript plan, the open analysis rows and *Parked* are moved, not reworded.** The rows O3 to O7, M, D2, D3, E8 and D5 are copied as they stood. The rows E1, O1 and O2 were done, and E7 had become the manuscript plan.
3. **The open review rows are grouped into six themes.** Each theme links the change documents that hold its rows and names the branch that takes it. A row-by-row list was rejected, since the rows stay where Joon wrote them.
4. **`BautinNormalForm.basin_radii` returns the outer repelling cycle.** For $-1 < b < 0$ the outer radius is $1/\sqrt{-b}$, and for $b \ge 0$ it is infinite. `in_basin`, `to_phase_amplitude` and `isochron` read the radii, so a point beyond the outer cycle is now outside the basin and its chart value is `nan`. Joon asked for the fix in the review of `ksiam-animations`. A latent point beyond the outer cycle during training now gives `nan` where the closed form gave a value without meaning, which is the constraint $b > -1/\max r_0^2$ made visible. **[unconfirmed]**
5. **`just paper` moves the submodule to its remote's newest commit.** It runs `git submodule update --init --remote paper` and prints the submodule's status. The new commit pointer is left unstaged for Joon to commit. A README paragraph with the same command was the alternative that Joon named, and a recipe is the one place for a command in this repository.

## Bugs fixed

- `BautinNormalForm.in_basin` accepted points beyond the outer repelling cycle for $-1 < b < 0$, because the class did not override `basin_radii`. The symptom was found while testing the basin error of the kick animation.

## Tests

- `tests/test_normal_forms.py::test_bautin_basin_ends_at_the_outer_cycle` pins the outer radius, `in_basin` and the chart on both sides of the outer cycle, and the infinite radius at $b = 0$.
- `just test dev tests/test_normal_forms.py tests/test_symbolic.py tests/test_data.py tests/test_phase_portrait.py`: 101 passed in 151 s on two workers, run on the tip's code.
- `just check`: clean at the tip.

## Open issues

- **The `sandbox` conventions are not ported yet.** The differences that are conventions, and not facts of that repository, are listed in the session's message of 2026-12-05 for Joon to decide.
- **Three questions of theme T5 are not answered yet.** They are the configurable minus sign of `kick.py`, the equinox problem noted in `coupling_warp.py`, and the reason `check_references.py` skips `plans/`.
- **CI on `master` after the integration had not finished when this branch was cut.** A failure there is fixed on this branch.

## Review notes

### Round 1: from `28c3e0e`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/roadmap.md` — the body rewritten with the plan first: the branches in order, the manuscript plan, the open analysis items, the open review themes and *Parked*. The tables of the finished phases are removed, and three ledger rows are appended | | |
| `src/deep_isochron/systems/normal_forms/bautin.py` — `basin_radii` returns $(0, 1/\sqrt{-b})$ for $-1 < b < 0$ and $(0, \infty)$ otherwise | | |
| `tests/test_normal_forms.py` — `test_bautin_basin_ends_at_the_outer_cycle` | | |
| `justfile` — the recipe `paper` | | |
| `docs/index.md` — the row of this document | | |
| `docs/changes/2026-12-05-integration.md` — status `merged`, so that the rounds check skips it | | |
| `docs/changes/2026-12-05-sandbox-sync.md` — this document | | |
