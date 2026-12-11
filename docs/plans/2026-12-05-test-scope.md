---
type: plan
status: executed
updated: 2026-12-05
sources:
  - "Project document claude/test-scope-handoff-2026-12-05.md"
---

# Handoff: `test-scope`

## 1. Header

- **Goal:** write down what a test in `deep_isochron` is for, and slim the whole suite against that rule.
- **How:** Implement with `orchestrate-implementation`.
- **Date:** 2026-12-05.
- **Design settled by:** Joon, in the grilling rounds of 2026-12-05 (questions Q1 to Q14), after a survey of the suite.
- **Repository:** `Jhko725/deep_isochron`, default branch `master`.
- **Branch:** `test-scope` (new), created from `master` at `3fc18c0`.
- **Line numbers** in this document refer to `3fc18c0`.
- A decision below that carries no reason is a gap in this document. The implementing session asks Joon and does not fill it.

The survey behind the design, measured at `3fc18c0`:

- The suite has 368 test functions in 28 files and 9,706 lines, against 19,110 lines under `src/`.
- `tests/test_plotting.py` and `tests/test_phase_portrait.py` hold 65 tests in 1,576 lines and take 21% of the run time. The three tests that save a GIF and count its frames take 158 s.
- 40 tests assert nothing except that an exception is raised, and 50 more mix a raise with other assertions.
- The 10 slowest tests take 28% of the time, and the 40 slowest take 55%.

## 2. Out of scope and assumptions

Out of scope:

- What the library computes. No file under `src/` changes, except where unit 6 needs a private helper made public and Joon has approved that verdict.
- The plotting consolidation (roadmap theme T2) and the redesign of `plotting/phase_portrait/` (theme T3).
- The test tiers and the Hypothesis profiles of `docs/coding-standards.md` § Tiers and commands.
- `isochron2pbvp/`.
- The `code-conventions` skill. Its section 6 gets the same rule through a skill proposal that the planning session sent to Joon on 2026-12-05, and no session edits the skill's files.

Assumptions, which Joon has not decided. Each is marked **[unconfirmed]** where the implementing session writes it down.

- **A1.** The exceptions for private imports are entries of a dictionary `PRIVATE_IMPORTS` in `tests/helpers.py`, name to reason. Joon decided that the exceptions carry a reason (Q13), not where they are written.
- **A2.** "The numerical files" of Joon's gate (Q11) are the fifteen files listed in unit 6. The other thirteen are handled in units 4 and 5 without waiting for him.
- **A3.** Deleting a test that only checks a shape or that a call returns (Q6) proceeds in the thirteen other files like the deletions of Q2, Q3 and Q5. Joon's answer to Q11 named Q2, Q3 and Q5 only.
- **A4.** The verdict table of unit 3 is a Project document, `claude/test-scope-verdicts-2026-12-05.md`, with a column for Joon's reply. It is not committed, since a change document's *Review notes* lists files and not tests.
- **A5.** The smoke test of an animation saves a GIF at the smallest frame count that the function accepts, and asserts nothing about the file. Joon decided that a smoke test inspects nothing (Q3), not how an animation is exercised.
- **A6.** Coverage is measured with `pytest-cov` through `uv run --with pytest-cov`, so no dependency is declared and `uv.lock` does not change.

## 3. What the implementing session does

| Unit | What | Who |
|---|---|---|
| 0 | Create the branch, commit this handoff, close the `sandbox-sync` document, start the change document, apply the first part of the roadmap text | Orchestrator, inline |
| 1 | Write the rule text of sections 5.1 and 5.2 into `.claude/rules/python.md` and `docs/coding-standards.md` | Orchestrator, inline |
| 2 | The test index and the `test-reviewer` agent file | Implementer, `opus` |
| 3 | Measure coverage, run the reviewer over the whole suite, write the verdict table, then stop for Joon | Orchestrator |
| 4 | Slim the two plotting test files | Implementer, `opus` |
| 5 | Slim the eleven other files that are not numerical | Implementer, `opus` |
| 6 | Slim the fifteen numerical files, by the verdicts that Joon has reviewed | Implementer, `opus` |
| 7 | The check `check_tests.py`, the marker `protects`, the list `PRIVATE_IMPORTS` | Implementer, `opus` |
| 8 | Measure coverage again and compare, run the reviewer on the changed files, run the full tier, write the documents | Orchestrator |

## 4. Before anything

- Attach `Jhko725/deep_isochron` with push access. Save the Project copy of this document to disk. Unit 0 commits it.
- In a fresh clone, run `uv run just setup`. A cloud session has no `gfortran`, so run `uv sync` and `uv run prek install` there instead. The tests marked `auto` then skip, and CI runs them.
- A cloud session has 2 cores and 7 GB. The quick tier at the `dev` profile took 627 s there with a cold compilation cache.
- `.claude/agents/implementer.md` exists. It preloads the skills `code-conventions` and `clear-prose`.
- The agent `test-reviewer` is created by unit 2. A session lists its agent types when it starts, so the new type may not be available in the session that creates it. In that case the orchestrator starts a general-purpose subagent on `opus` with the body of `.claude/agents/test-reviewer.md` as the opening of its prompt.
- This session's connection to GitHub could not delete a branch on 2026-12-05. Deleting `test-scope` after the merge is Joon's.
- Read first: `docs/coding-standards.md`, section 6 of the `code-conventions` skill, and `tests/helpers.py`.

## 5. Rule text

The three texts below are written into the repository as they stand. Joon read them in this document.

### 5.1 For `.claude/rules/python.md`, as a new last section

```markdown
## Tests

- A test stays when three things hold. It pins something that this repository's code
  could get wrong. It asserts at a contract, against an expected value from an
  independent source. No other test pins the same thing.
- A test does not check a third party: matplotlib's artists, `copy.replace`, equinox,
  grain or the standard library.
- A raise has a test only when the raise protects a result. That test carries
  `@pytest.mark.protects("<what goes wrong without the raise>")`. A raise that only
  gives a caller a clearer message for a bad argument has no test.
- A figure function has one smoke test, which calls it and inspects nothing. A number
  that plotting code computes is tested like any other number.
- A test under `jit` or `vmap` exists only where the code has something of its own to
  get wrong: a custom JVP, a static argument, a compile-count guard.
- No test only checks a shape or that a call returns. One end-to-end smoke test per
  pipeline covers those.
- A test imports no private name of the package. An exception is an entry of
  `PRIVATE_IMPORTS` in `tests/helpers.py`, with its reason.
```

### 5.2 For `docs/coding-standards.md`, as a new section `## Tests` after `## Tiers and commands`

```markdown
## Tests

A test stays in the suite when three things hold:

1. It pins something that this repository's code could get wrong.
2. It asserts at a contract, against an expected value from an independent source.
3. No other test pins the same thing.

Joon set the rule on 2026-12-05, after a survey found 65 plotting tests that took a
fifth of the run time and 40 tests that asserted only a raise. The reasoning is in the
`code-conventions` skill, section 6. What the three conditions mean here:

- **A third party is not ours to test.** A test does not assert on matplotlib's
  artists, on `copy.replace`, on equinox, on grain or on the standard library. The
  figures are judged by eye, so an assertion on a line style protects nothing.
- **A raise is tested when it protects a result.** The guard against a collapsed
  period, the `nan` validation metric that stops a run, and the refusal to pick a GPU
  each keep a wrong result or a damaged run from going unnoticed. A raise that only
  gives a caller a clearer message for a bad argument has no test. Every test that
  uses `pytest.raises` carries `@pytest.mark.protects("<reason>")`, and the reason
  says what goes wrong without the raise.
- **Plotting.** A number that plotting code computes, such as a cell's area factor or
  a tick rule, is tested like any other number. A public figure function has one smoke
  test, which calls it and inspects nothing. An animation's smoke test saves it at the
  smallest frame count that the function accepts.
- **Transforms.** A test under `jit` or `vmap` exists where the code has something of
  its own to get wrong: a custom JVP, a static argument, a compile-count guard.
- **Shapes and smoke.** No test only checks a shape or that a call returns. One
  end-to-end smoke test per pipeline covers those.
- **Private names.** A test imports no private name of the package. An exception is an
  entry of `PRIVATE_IMPORTS` in `tests/helpers.py` with its reason, and it is removed
  when the reason ends.

Two parts of the rule are checked by `scripts/checks/check_tests.py`: the marker on a
test that uses `pytest.raises`, and the private imports. The rest needs judgment. The
agent `.claude/agents/test-reviewer.md` reads test files against the rule and returns
one verdict per test. It changes nothing. The orchestrator runs it at the end of each
implementation round, on the tests that the round added or changed, and
`uv run just test-index` prints the list of every test that the agent reads beside
them. How long a test may take is a matter for review.
```

Unit 7 also adds one row to the table of `## Deterministic checks`:

```markdown
| a `protects` marker with a reason on every test that uses `pytest.raises`; no private import from the package outside `PRIVATE_IMPORTS` | `scripts/checks/check_tests.py` | `prek`, CI |
```

### 5.3 The file `.claude/agents/test-reviewer.md` (new)

```markdown
---
name: test-reviewer
description: Reads test files against the rule of docs/coding-standards.md § Tests and returns one verdict per test. It changes no file.
model: opus
disallowedTools: Agent, Edit, Write, NotebookEdit
maxTurns: 80
---

You review tests against the rule in `docs/coding-standards.md` § Tests. The brief
names the test files to review. You change no file, and you run no command that
changes one.

Read, in this order:

1. `docs/coding-standards.md` § Tests.
2. The output of `uv run just test-index`: every test of the suite with its file, its
   kind, its length and the first sentence of its docstring. Use it to find another
   test that pins the same thing.
3. Each test file the brief names, in full, and the source that a test exercises when
   the verdict depends on it.

Give every test function of the named files one verdict:

- `keep`: the three conditions hold.
- `trim`: the test stays without some of its assertions. Name them.
- `merge`: the test and another test exercise the same function against the same
  oracle. Name the other test.
- `replace`: the test inspects a figure. A smoke test takes its place.
- `delete`: a condition fails and nothing in the test is worth keeping.

Return one table and nothing else, with one row per test, in file order:

| Test | Verdict | Condition | Evidence |

*Test* is `file::name`. *Condition* is the number of the failed condition, or the
bullet of the rule that the test breaks, and it is empty for `keep`. *Evidence* is one
sentence with the `file:line` that it rests on. For a raise, say what the raise
protects, or that it only reports a bad argument.

A verdict rests on what you read, never on a test's name. When you cannot decide, the
verdict is `keep` and the evidence says what you could not establish. An expected
value is independent when the test does not compute it the way the code does: a
published number, a closed form, a second algorithm, a literal.
```

## 6. Units

### Unit 0: the branch and its records (orchestrator, inline)

- Create `test-scope` from `master` at `3fc18c0` and push it.
- Commit this handoff as `docs/plans/2026-12-05-test-scope.md` (new), under a frontmatter block with `type: plan`, `status: planned`, the date, and `sources` naming `claude/test-scope-handoff-2026-12-05.md`.
- Close `docs/changes/2026-12-05-sandbox-sync.md`. Its `status` becomes `merged`. The marker `**[unconfirmed]**` at line 20 is removed, and one dated line is appended at the end: Joon confirmed decision 4 in his review commit `3fc18c0`. The marker must go in the same commit, because `check_docs.py` fails on a marker in a settled document.
- Start `docs/changes/2026-12-05-test-scope.md` (new), with `sources` linking the plan, and add its row to `docs/index.md`.
- Apply part A of section 11 to `docs/roadmap.md`.
- Evidence: `uv run just check` ends with `All checks passed!`.

### Unit 1: the rule text (orchestrator, inline)

- Append the text of section 5.1 to `.claude/rules/python.md`, which ends at line 42.
- Insert the text of section 5.2 into `docs/coding-standards.md` between `## Tiers and commands` (line 16) and `## Named values` (line 35). Set the document's `updated` date.
- The row for `## Deterministic checks` waits for unit 7, since the script does not exist yet.
- Evidence: `uv run just check` ends with `All checks passed!`.

### Unit 2: the test index and the reviewer (implementer, `opus`)

Goal: give the reviewer its view of the whole suite, and commit the agent file.

May change: `scripts/checks/list_tests.py` (new), `justfile`, `.claude/agents/test-reviewer.md` (new), `tests/test_checks.py`, `scripts/README.md`, `docs/architecture.md`, the change document. Must not change: any other file under `tests/`.

Items:

1. `scripts/checks/list_tests.py` (new) parses every `tests/test_*.py` with `ast` and prints one line per test function: `file::name`, its kinds (`given`, `parametrize`, `slow`, `auto`, `raises` when the body uses `pytest.raises`), its length in lines, and the first sentence of its docstring, as four fields separated by tabs. It imports nothing from the package. Evidence: `uv run python scripts/checks/list_tests.py | wc -l` prints `368` at `3fc18c0`.
2. The recipe `test-index` in the `justfile` runs the script. Evidence: `uv run just test-index | head -1` prints a line that starts with `tests/test_analysis.py::`.
3. `.claude/agents/test-reviewer.md` (new) holds the text of section 5.3, verbatim.
4. One test in `tests/test_checks.py` pins the index on a file written in `tmp_path`: a test with `@given` and a `pytest.raises` in its body is listed with both kinds and with the first sentence of its docstring. Evidence: `uv run just test dev tests/test_checks.py` ends with `9 passed`, one more than the 8 cases collected at `3fc18c0`.
5. `docs/architecture.md` lists the script in its `scripts/` tree, and `scripts/README.md` gets its line.

Decisions: the reviewer reads an index and not the whole suite, so that the third condition is decidable within one call. The index is a script and a recipe, not a committed file, because a committed list goes stale.

### Unit 3: coverage, the first review, and Joon's gate (orchestrator)

1. Measure line coverage of the quick tier before any deletion, and keep the report outside the repository:
   `uv run --with pytest-cov pytest tests -n auto -m "not slow" --hypothesis-profile=dev --cov=deep_isochron --cov-report=json:/tmp/coverage-before.json -q`.
   Evidence: the run ends with `passed` and no `failed`, and the JSON file exists.
2. Run `test-reviewer` over all 28 test files, in calls of at most about 1,500 lines of tests each, one call after another.
3. Join the tables into the Project document `claude/test-scope-verdicts-2026-12-05.md`: the reviewer's four columns and an empty column *Joon*. Open it with the counts of each verdict per file. Evidence: the table has one row for every line of `uv run just test-index`.
4. Stop. Joon reviews the rows of the fifteen numerical files (unit 6). Units 4 and 5 may start while he does, since they do not touch those files.

The orchestrator reads the verdicts before acting on them. A `delete` or `merge` whose evidence does not hold when the cited line is read becomes `keep`, and the table says so.

### Unit 4: the plotting tests (implementer, `opus`)

Goal: `tests/test_plotting.py` (1,170 lines, 52 tests) and `tests/test_phase_portrait.py` (406 lines, 13 tests) keep the tests of numbers and one smoke test per public figure function.

May change: those two files, `tests/helpers.py`, the change document. Must not change: anything under `src/`.

Items:

1. Apply the verdicts of unit 3 for the two files: delete, trim and replace as the table says.
2. Each public figure function has one smoke test that calls it with the smallest valid arguments and asserts nothing about the figure. The functions are `plot_phase_field`, `plot_phase_comparison`, `plot_isochron_match`, `plot_isochron_hairpins`, `plot_source_trajectories`, `plot_deformation`, `plot_deformation_strip`, `plot_coupling_warps` and `plot_inn_stack`, and the four panel drawers of `plotting/schematic.py` in one test. A function that an existing kept test already calls needs no second call.
3. Each of `animate_deformation`, `animate_kick`, `animate_isochron_sync` and `animate_phase_field` has one smoke test that saves a GIF to `tmp_path` at the smallest frame count the function accepts and asserts nothing about the file (assumption A5). For the three animations of `phase_portrait/`, the frame count comes from `n_periods` and from the fields of `PortraitStyle`, changed with `copy.replace`. The three tests named `*_writes_every_frame` are deleted.
4. The tests of raises in the two files are deleted, unless the table gives one the verdict `keep` with what it protects.
5. A kept test that imports a private name keeps doing so. Unit 7 lists it in `PRIVATE_IMPORTS`.

Evidence:

- `uv run just test dev tests/test_plotting.py tests/test_phase_portrait.py` ends with `passed` and no `failed`, in under 120 s on two cores. At `3fc18c0` the two files took 235 s of the 1,137 s of test time.
- `grep -c "get_lines\|get_linestyle\|get_color\|get_text\|len(fig.axes)" tests/test_plotting.py tests/test_phase_portrait.py` prints `0` for both files, or each remaining hit is named in the unit's report with the number it checks.
- `uv run just test-index | grep -c "test_plotting.py\|test_phase_portrait.py"` prints a number near 25, down from 65. A count above 35 is reported with the reason.

Decisions: the figures are judged by eye (Joon, Q3), so no test asserts on an artist, a style or a label. A number that plotting code computes stays tested: the cell metrics of `plotting/deformation/`, `clipped_norm`, `factor_ticks`, the kick's phase shift, the phases of the synchronizing points, the masks of the phase field.

### Unit 5: the eleven other files that are not numerical (implementer, `opus`)

Goal: apply the verdicts in `tests/test_training.py`, `tests/test_experiment.py`, `tests/test_experiment_isochrons.py`, `tests/test_data.py`, `tests/test_windows.py`, `tests/test_registry.py`, `tests/test_checks.py`, `tests/test_check_changes.py`, `tests/test_imports.py`, `tests/test_auto_env.py` and `tests/test_auto_codegen.py`.

May change: those files, `tests/helpers.py`, the change document. Must not change: anything under `src/`, and the fifteen files of unit 6.

Items:

1. Delete each test with the verdict `delete`, and remove the named assertions of each `trim`.
2. A raise that the table keeps stays in its test. Unit 7 adds its marker.
3. Where the table deletes shape-only or runs-only tests of a pipeline, one end-to-end smoke test of that pipeline exists afterward. `tests/test_experiment.py::test_train_writes_a_run_and_load_model_reads_it_back` is that test for training, and `test_autoencoder_run` folds into it only if the table says `merge`.
4. The two tests that pin a document's table against the code (`tests/test_auto_codegen.py::test_the_guides_slot_table_is_the_layout` and its like) are guards and stay, whatever their shape.

Evidence:

- `uv run just test dev` on the eleven files ends with `passed` and no `failed`.
- `uv run just test ci tests/test_experiment.py` ends with `passed` and no `failed`. CI failed on this file on 2026-12-05, at the `ci` profile only.
- The unit's report gives the count of tests per file before and after, and every count matches the table's verdicts.

### Unit 6: the fifteen numerical files (implementer, `opus`)

Starts only after Joon has filled the column *Joon* for these files. Where he wrote nothing for a row, the reviewer's verdict stands only if it is `keep`.

The files: `tests/test_bijections.py`, `tests/test_splines.py`, `tests/test_analytic.py`, `tests/test_constraints.py`, `tests/test_linear.py`, `tests/test_normal_forms.py`, `tests/test_symbolic.py`, `tests/test_systems.py`, `tests/test_analysis.py`, `tests/test_analysis_ode.py`, `tests/test_phase.py`, `tests/test_models.py`, `tests/test_baseline.py`, `tests/test_isochron.py` and `tests/test_auto_stages.py`.

May change: those files, `tests/helpers.py`, `tests/strategies.py`, the change document. A file under `src/` changes only where Joon's reply to a row says so.

Items:

1. Apply each verdict as Joon left it: delete, trim, or merge two tests of one function against one oracle into one.
2. A merge keeps every distinct oracle. Two tests that reach the same number by different routes are two oracles, and both stay.
3. The laws stay (Joon, Q4). No Hypothesis law is deleted for its cost. A slow law gets a cheaper strategy only where the table names it, and the change is reported with the time before and after.

Evidence:

- `uv run just test dev` on the fifteen files ends with `passed` and no `failed`.
- Every deleted or merged test has a row in the verdict table with Joon's reply, and the unit's report lists them.

If the fifteen files' verdicts need more than one reviewable diff, the unit is split by file group: the bijection files, the normal-form and symbolic files, the analysis files.

### Unit 7: the check (implementer, `opus`)

Goal: the two parts of the rule that a script can decide are checked on every commit.

May change: `scripts/checks/check_tests.py` (new), `prek.toml`, `pyproject.toml`, `tests/helpers.py`, `tests/test_checks.py`, every `tests/test_*.py` for the marker only, `docs/coding-standards.md`, `docs/architecture.md`, `scripts/README.md`, the change document.

Items:

1. `pyproject.toml` registers the marker `protects` in the `markers` list (line 127): a test of a raise that protects a result, with the reason as its argument.
2. `scripts/checks/check_tests.py` (new), with `ast`:
   - A test function whose body uses `pytest.raises` and has no `@pytest.mark.protects("...")` with a non-empty string is a problem.
   - A `protects` marker on a test without `pytest.raises` is a problem.
   - An import, in a file under `tests/`, of a name of `deep_isochron` that begins with `_` is a problem, unless the name is a key of `PRIVATE_IMPORTS`.
   - A key of `PRIVATE_IMPORTS` that no test imports is a problem.
   It prints `path:line: reason` per problem and the count, like the other checks.
3. `tests/helpers.py` gets `PRIVATE_IMPORTS: dict[str, str]` (assumption A1). Each kept private import is an entry. The entries for `_kick_scene`, `_sync_scene` and the other names of `plotting/phase_portrait/` give the held redesign, roadmap theme T3, as their reason.
4. Every kept test that uses `pytest.raises` gets its marker. The reason is the reviewer's evidence sentence for that row, shortened to say what goes wrong without the raise.
5. `prek.toml` runs the check as the hook `check-tests` on Python files under `tests/`, and the row of section 5.2 goes into `## Deterministic checks`.
6. Tests in `tests/test_checks.py`, on files written in `tmp_path`: a raise without a marker, a marker without a reason, a marker without a raise, a private import, and a stale key each give one problem, and a clean file gives none. These tests carry no `protects` marker, since they call the check and use no `pytest.raises`.

Evidence:

- `uv run python scripts/checks/check_tests.py` prints `0 problem(s)`.
- `uv run just test dev tests/test_checks.py` ends with `passed` and no `failed`.
- `uv run just check` ends with `All checks passed!`.
- `uv run pytest tests --collect-only -q -m protects | tail -1` shows the number of marked tests, and it equals the number of index lines whose second field holds `raises`: `uv run just test-index | awk -F'\t' '$2 ~ /raises/' | wc -l`.

Decisions: the reason sits beside the test as a marker, so there is no separate list of raises to maintain (Joon, Q8). The check covers a raise inside a test that also asserts other things, because most new raise tests would be added there.

### Unit 8: comparison, second review, documents (orchestrator)

See section 8.

## 7. Baseline

Measured at `3fc18c0` in a cloud session, with a cold compilation cache:

- `uv run pytest tests -n auto -m "not slow" --hypothesis-profile=dev`: 748 passed, 12 skipped, 1 xfailed in 627 s. The 12 skips are the tests marked `auto` and the `gfortran` tests. The `xfail` is `tests/test_analytic.py::test_sinh_second_derivative_near_zero_is_finite`, strict, with its reason in the test.
- `uv run just check`: clean.
- CI on `master` at `3fc18c0`: green, including the slow tier and the AUTO tier.
- Nothing is red. `docs/changes/2026-12-05-sandbox-sync.md` § Open issues names one thing that touches this round: `eqx.filter_jit` of a module instance fails after a pytree rebuild (`docs/findings.md`, finding 2), so a smoke test jits the bound method.

## 8. The documents unit

The orchestrator, after unit 7:

1. Measure coverage again with the command of unit 3 and the output `/tmp/coverage-after.json`. List every line under `src/deep_isochron/` that the first run executed and the second did not, grouped by file. Each group is either accepted, with the reason (figure drawing code that the smoke tests no longer reach, an argument check), or gets a test that meets the rule. The list goes into the change document's *Tests*.
2. Run `test-reviewer` on every test file that units 4 to 7 changed. A verdict other than `keep` is fixed or is reported to Joon with the reason it stands.
3. Run the full tier once: `uv run just test default`, then `uv run just test ci`.
4. Write the change document: *Summary* with the counts before and after (tests, lines, time of the quick tier at `dev`), *Design* from section 10, *Tests* with the counts and the coverage list, *Open issues*, and the rows of *Review notes*.
5. `docs/roadmap.md`: part B of section 11.
6. `docs/findings.md`: nothing, unless the coverage comparison shows source code that no test reaches and that bears on a reported result.
7. The plan's `status` becomes `executed`.
8. Run `prose_check.py` of the `clear-prose` skill on the change document, fix every `fail`, and report the remaining counts.
9. Offer `retro` to Joon. Do not run it unasked.

No ADR is written (section 10).

## 9. Gates

- **After unit 3, always.** Joon reviews the verdicts of the fifteen numerical files. Unit 6 does not start before he has.
- **After unit 5.** Units 4 and 5 are presented together with their counts.
- **After unit 7.** Before the documents unit.
- Any `src/` change that a verdict asks for waits for Joon, whatever the unit.
- The session stops when a unit's evidence does not come out as written and the reason is not a typo in this document.
- `check_handoff.py` flags eight mentions of this document at `3fc18c0`. All eight are the recipe `test-index` and the two new files that units 2 and 7 create.

## 10. Decisions and where they are recorded

None of these meets the test for an ADR. Each is a rule that a later round can change by editing one section, so each is recorded in the change document's *Design* and in the place named.

| # | Decision | Reason | Recorded in |
|---|---|---|---|
| D1 | A test stays when it pins something this code could get wrong, asserts at a contract against an independent expected value, and repeats no other test (Q1) | The survey found tests of matplotlib, of `copy.replace` and of already-tested functions | `docs/coding-standards.md` § Tests; `.claude/rules/python.md`; the skill proposal |
| D2 | A raise is tested only when it protects a result (Q2) | 40 tests asserted only a raise, most of them for a caller's bad argument | the same three places |
| D3 | Plotting keeps tests of computed numbers and one smoke test per public figure function (Q3) | The figures are checked by eye, so an assertion on an artist protects nothing | the same three places |
| D4 | The numerical laws stay, and slimming there means merging repeats and cheaper strategies (Q4) | They already follow section 6 of the skill, and they are not the bloat | change document |
| D5 | A `jit` or `vmap` test exists only where the code has something of its own to get wrong, and no test checks a third party (Q5) | Such a test otherwise checks JAX or equinox | `docs/coding-standards.md` § Tests |
| D6 | Shape-only and runs-only tests give way to one end-to-end smoke test per pipeline (Q6) | The smoke test already fails when a shape is wrong | `docs/coding-standards.md` § Tests |
| D7 | The principle goes in the skill, the imperative form in `.claude/rules/python.md`, the enforcement in `docs/coding-standards.md`, the reviewer in an agent file, and `CLAUDE.md` gets no rule text (Q7) | Each place is read by a different reader: every repository, a subagent writing a test, a reviewer of this repository | the four places |
| D8 | Every test that uses `pytest.raises` carries `@pytest.mark.protects` with a reason, and a check enforces it (Q8) | A check on raise-only tests would miss a raise appended to other assertions | `scripts/checks/check_tests.py` |
| D9 | A private import from the package needs a listed exception with a reason, and a check enforces it (Q8, Q13) | A test on a private name must change when the implementation changes | `scripts/checks/check_tests.py`; `tests/helpers.py` |
| D10 | The reviewer is an agent on `opus` that returns verdicts and changes nothing (Q9) | An agent that judges and deletes would grade its own work, and each verdict is a judgment, not a pattern | `.claude/agents/test-reviewer.md` |
| D11 | The reviewer runs once over the whole suite now, and afterward at the end of each implementation round on the tests that round touched (Q10) | A run on every commit would cost more than it finds | `docs/coding-standards.md` § Tests |
| D12 | Deletions outside the numerical files proceed and are presented, and Joon reviews the numerical verdicts first (Q11) | The rule is mechanical for plots and raises, and a judgment for oracles | section 9; change document |
| D13 | Line coverage is compared before and after, and each line that lost coverage is accepted with a reason or gets a test (Q12) | Deleting a hundred tests could leave code that no test runs | change document *Tests* |
| D14 | A numerical test on a private helper of `plotting/phase_portrait/` stays as a listed exception until the held redesign (Q13) | The redesign that would make those helpers public is held | `tests/helpers.py` |
| D15 | A time budget per test is a matter for review, not a check | Joon keeps limits of this kind flexible | `docs/coding-standards.md` § Tests |

## 11. Roadmap text

**Part A, applied in unit 0.** In the table of `## The branches, in order` of `docs/roadmap.md`, the rows 1 and 2 read:

```markdown
| 1 | `sandbox-sync` | The conventions of the `sandbox` repository, this rewrite of the roadmap, the basin of `BautinNormalForm` for $-1 < b < 0$, and the `just paper` recipe | merged on 2026-12-05 |
| 2 | `test-scope` | A rule for what a test is for, settled on 2026-12-05 and planned in [`plans/2026-12-05-test-scope.md`](plans/2026-12-05-test-scope.md), and the whole suite slimmed against it. The plotting rows of theme T1 below are resolved here | current |
```

**Part B, applied in the documents unit.** Row 2 ends in `landed on <date>`, and row 3 (`plotting-shared`) becomes `next`. In the table of `## Open review themes`, the cell *Taken by* of theme T1 reads `` `test-scope`, done ``. These rows are appended to the *Done* ledger, with the date of the work and the counts that the session measured:

```markdown
| <date> | `test-scope` | The rule for what a test is for: `docs/coding-standards.md` § Tests, `.claude/rules/python.md`, and the agent `test-reviewer`. |
| <date> | `test-scope` | The suite slimmed against the rule: <n> tests in <m> lines, from 368 in 9,706, and the quick tier at `dev` in <t> s, from 627 s. |
| <date> | `test-scope` | `check_tests.py`: the `protects` marker on every test of a raise, and no private import outside `PRIVATE_IMPORTS`. |
```
