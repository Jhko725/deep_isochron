---
type: change
status: merged
updated: 2026-12-05
---

# `sandbox-sync`

## Summary

The branch is the first one after the integration of 2026-12-05. It rewrites the body of the roadmap so that the plan comes first, fixes the basin of `BautinNormalForm`, and adds a recipe that updates the manuscript submodule. Its fourth part ports four conventions of the `sandbox` repository, which Joon chose on 2026-12-05: how a commit by Claude is recognized, the paper records and experiment reports, two lines of the session start, and the roadmap text in a handoff.

## Design

No decision here meets the test for an ADR: each is undone by reverting a commit.

1. **The roadmap body is ordered as a reader needs it.** It opens with the branches in the order they are taken, then the manuscript plan, the analysis items that are still open, and the open review themes. Joon asked for this order in the reviews of four branches. The tables of the finished phases A to D and P are removed from the body, because each of their items is a row of the *Done* ledger. The rejected alternative keeps them under a heading at the end, which leaves two lists of finished work. Undone by `git revert`, since the ledger is unchanged.
2. **The manuscript plan, the open analysis rows and *Parked* are moved, not reworded.** The rows O3 to O7, M, D2, D3, E8 and D5 are copied as they stood. The rows E1, O1 and O2 were done, and E7 had become the manuscript plan.
3. **The open review rows are grouped into six themes.** Each theme links the change documents that hold its rows and names the branch that takes it. A row-by-row list was rejected, since the rows stay where Joon wrote them.
4. **`BautinNormalForm.basin_radii` returns the outer repelling cycle.** For $-1 < b < 0$ the outer radius is $1/\sqrt{-b}$, and for $b \ge 0$ it is infinite. `in_basin`, `to_phase_amplitude` and `isochron` read the radii, so a point beyond the outer cycle is now outside the basin and its chart value is `nan`. Joon asked for the fix in the review of `ksiam-animations`. A latent point beyond the outer cycle during training now gives `nan` where the closed form gave a value without meaning, which is the constraint $b > -1/\max r_0^2$ made visible.
5. **`just paper` moves the submodule to its remote's newest commit.** It runs `git submodule update --init --remote paper` and prints the submodule's status. The new commit pointer is left unstaged for Joon to commit. A README paragraph with the same command was the alternative that Joon named, and a recipe is the one place for a command in this repository.
6. **A commit is Claude's by its author or by its trailer.** `check_changes.py` read the author email only, so a session in Joon's local clone, which commits under his identity, would have counted as a review. It now also reads the `Co-Authored-By` trailer, as `sandbox` does. `CLAUDE.md`, the implementer agent and the document conventions state the rule. Undone by reverting `review_commits`.
7. **Paper records and experiment reports become document types.** `docs/papers/<paper>.md` ties each figure, equation, parameter and number of a draft to the code, and `docs/experiments/<date>-<slug>.md` answers one question with runs. The forms are `sandbox`'s, and `check_docs.py` holds their statuses and headings. No record is written here: the first paper record comes with the first manuscript number, in S1. `sandbox`'s dataset records are not adopted, since Joon chose the two types above.
8. **A handoff carries the roadmap text of its round.** The rule is one bullet of § Plans. The required headings of a plan are unchanged, so the committed plan of `conventions-sync` still passes.
9. **`sandbox`'s jit rule is not adopted.** Joon dropped it on 2026-12-05. A function stays undecorated here and the caller jits, as `.claude/rules/python.md` says.
10. **The questions of theme T5 are answered.** Joon decided each on 2026-12-05.
    - The constant `MINUS` of `phase_portrait/drawing.py` is inlined at its two uses, since no caller could set it.
    - The equinox problem behind `eqx.filter_jit(layer.__call__)` has its cause in `docs/findings.md`, finding 2: a field with `init=False` and a default makes equinox 0.13.8 take the module for a wrapper when it rebuilds it.
    - `test_kick_phase_shift_matches_relaxed_angles` calls `phase_difference` in place of its own arithmetic.
    - `check_references.py` skips `plans/` because a plan is frozen when committed, and its citations and line numbers refer to the commit it names (`docs/document-conventions.md` § Plans).
    - The test of a kick phase outside $[0, 1)$ pins the argument check of `animate_kick`. Joon wants such tests of input validation removed, in the `test-scope` round.

## Bugs fixed

- CI failed on `master` after the integration, in two tests of `tests/test_experiment.py` that expected no validation split and got `10.0`. Joon's commit on `conjugacy-schematic` had set `windows.sampling` in `configs/train.yaml` to `mixed` with `split_idx: 50` for his runs, and the tests read the file's default as `uniform`. The tests now state `uniform` in their own overrides, so they no longer depend on the settings of the current runs. The cheap gate of the integration did not include this test file.
- `BautinNormalForm.in_basin` accepted points beyond the outer repelling cycle for $-1 < b < 0$, because the class did not override `basin_radii`. The symptom was found while testing the basin error of the kick animation.

## Tests

- `tests/test_normal_forms.py::test_bautin_basin_ends_at_the_outer_cycle` pins the outer radius, `in_basin` and the chart on both sides of the outer cycle, and the infinite radius at $b = 0$.
- `just test dev tests/test_normal_forms.py tests/test_symbolic.py tests/test_data.py tests/test_phase_portrait.py`: 101 passed in 151 s on two workers, run on the tip's code.
- `tests/test_check_changes.py`, copied from `sandbox`, pins which commits count as reviews: neither a commit that Claude authored nor one under a `Co-Authored-By` trailer of Claude is a review.
- `just test dev tests/test_check_changes.py tests/test_checks.py`: 9 passed, run on the tip's code.
- `just test dev tests/test_phase_portrait.py` after the minus sign and the helper: 21 passed, run on the tip's code.
- `just test ci tests/test_experiment.py` after the sampler is stated: 23 passed, at the profile of the failing CI job.
- `just check`: clean at the tip.

## Open issues

- **The check scripts of the two repositories still differ in other places.** Only the lines behind the four chosen conventions were ported. A full comparison of the scripts was not made.
- **The equinox problem of finding 2 is not reported upstream.** Whether to report it is Joon's decision.
- **`master` stays red in CI until this branch merges.** The run of 2026-12-05 passed the checks, the slow tier and the AUTO tier, and failed the two tests named under *Bugs fixed*.

## Review notes

### Round 1: from `28c3e0e`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/roadmap.md` — the body rewritten with the plan first: the branches in order, the manuscript plan, the open analysis items, the open review themes and *Parked*. The tables of the finished phases are removed, and three ledger rows are appended | Confirmed | None |
| `src/deep_isochron/systems/normal_forms/bautin.py` — `basin_radii` returns $(0, 1/\sqrt{-b})$ for $-1 < b < 0$ and $(0, \infty)$ otherwise | Looks good. | None |
| `tests/test_normal_forms.py` — `test_bautin_basin_ends_at_the_outer_cycle` | Confirmed | None |
| `justfile` — the recipe `paper` | Confirmed | None |
| `docs/index.md` — the row of this document | Confirmed | None |
| `scripts/checks/check_changes.py` — `review_commits` reads the `Co-Authored-By` trailer beside the author email | Confirmed | None |
| `tests/test_check_changes.py` — new, from `sandbox`: which commits count as reviews | Confirmed | None |
| `scripts/checks/check_docs.py` — the types `paper` and `experiment` with their statuses and headings, and a `planned` experiment needs its first two sections only | Confirmed | None |
| `docs/document-conventions.md` — the sections *Paper records* and *Experiment reports*, their rows in the two tables, the trailer in the definition of a review commit, and the roadmap text of a handoff | Confirmed | None |
| `CLAUDE.md` — `just setup` first in a fresh clone, `docs/findings.md` in the reading list, the roadmap's current branch, and how a commit by Claude is authored | Confirmed | None |
| `.claude/agents/implementer.md` — a commit is authored as Claude with `--author` | Confirmed | None |
| `src/deep_isochron/plotting/phase_portrait/drawing.py` — the constant `MINUS` removed, the minus sign written in `_clock_label` | Confirmed | None |
| `src/deep_isochron/plotting/phase_portrait/kick.py` — the minus sign written in `_shift_label` | Confirmed | None |
| `tests/test_phase_portrait.py` — `test_kick_phase_shift_matches_relaxed_angles` calls `phase_difference` | Confirmed | None |
| `docs/findings.md` — finding 2, the cause of the equinox `__name__` problem | Confirmed | None |
| `tests/test_experiment.py` — `TINY_RUN` states the `uniform` sampler, which two tests had read from the default of `configs/train.yaml` | Confirmed | None |
| `docs/changes/2026-12-05-integration.md` — status `merged`, so that the rounds check skips it | Confirmed | None |
| `docs/changes/2026-12-05-sandbox-sync.md` — this document | Confirmed | None |

2026-12-05: Joon confirmed decision 4 of *Design* in his review commit `3fc18c0`, and the marker on it was removed when the branch merged.
