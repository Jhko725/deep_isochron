---
type: guide
status: current
updated: 2026-11-29
verified_by: "tests/test_auto_codegen.py (the slot table from internal_indices(4)) and tests/test_auto_stages.py (the per-stage table from what the stages pass, auto tier) assert the tables against the code"
sources:
  - "src/deep_isochron/analysis/ode/auto/codegen.py"
  - "src/deep_isochron/analysis/ode/auto/runner.py"
  - "src/deep_isochron/analysis/ode/auto/stages.py"
  - "src/deep_isochron/analysis/ode/auto/fortran/isochron_multiseg.f90"
  - "isochron2pbvp/fncMultiSeg/ (Andrus Giraldo's reproduction: fncMultiSegIso.f90, c.fncMultiSeg, mainIsochronMultiSegFNC.py)"
  - "AUTO-07p manual, chapter 'Description of AUTO-Constants' (doc/auto.tex of the installed tree)"
---

# Reading the pipeline's AUTO runs

This guide shows what the isochron pipeline hands to AUTO-07p, for a reader who knows
AUTO and not this package. It lists the files that the pipeline generates, the meaning
of every `PAR` slot, the constants that every run starts from, and the constants that
each stage changes.

Three other documents cover the neighboring topics. The method and the reason for each
stage are in [`design/isochrons.md`](../design/isochrons.md) §3. Installing AUTO is in
[`auto07p.md`](auto07p.md). Computing a foliation from a config is in
[`isochrons.md`](isochrons.md).

The code is in `src/deep_isochron/analysis/ode/auto/`. There, `codegen.py` writes the
files, `runner.py` runs AUTO, and `stages.py` holds the four stages.

The pipeline descends from Andrus Giraldo's reproduction of the set-up of Hannam,
Krauskopf and Osinga, which is kept in `isochron2pbvp/fncMultiSeg/`. The tables below
give his slot numbers beside the pipeline's, so that the two codes can be read against
each other.

## The generated files

`write_problem(ode, workdir)` writes four files into a work directory. The files are
named after the equation name, which is `isochron` by default.

| File | What it is | Where it comes from |
|---|---|---|
| `isochron.f90` | the equation file: `FUNC`, `BCND`, `PVLS` and `STPNT` for the multi-segment boundary value problem in its three sizes, `NDIM` 4, 8 and 10 | `fortran/isochron_multiseg.f90`, shipped as package data, copied verbatim |
| `rhs.inc` | the body of `SUBROUTINE RHS`: the system's `F(i)` and exact Jacobian `A(i,j)`, printed by SymPy | `ode.symbolic()` |
| `indices.inc` | one `INTEGER, PARAMETER :: IP_<NAME> = <slot>` per pipeline slot | `internal_indices(n_params)` |
| `c.isochron` | the base constants file that every run starts from | `constants_file` |

The equation file is the same for every system, and the two include files carry
everything that depends on the system. To see what AUTO integrates, read `rhs.inc`. To
find which slot a `PAR(k)` in the Fortran refers to, read `indices.inc`.

To read the files of a config without running AUTO, run
`scripts/diagnostics/dump_auto_problem.py isochrons/fhn <dir>`. The script writes the
four files into the directory and prints the slot table of the config's system.

Every foliation is saved with `AutoProblem.fortran_sha`, the hash of the three Fortran
files together, as a record of the code that produced it.

## The parameter slots

The `PAR` array holds the system's parameters first and the pipeline's own slots after
them. A system with $n$ parameters has them in `PAR(1)` to `PAR(n)`, in the order of its
symbolic definition (`parameter_map`). The pipeline's slots form one block that starts
after slot $b = \max(n, 10)$ (`internal_indices`). The reason for this rule is in
[ADR-0016](../decisions/0016-symbolic-systems.md) §5.

The block starts at `PAR(11)` for every system that the pipeline accepts. `PAR(11)` is
the slot in which AUTO itself keeps the period of a periodic orbit (`IPS = 2`), and the
pipeline keeps the period there too. A system with fewer than ten parameters leaves the
slots between its last parameter and `PAR(11)` unused. FitzHugh–Nagumo has four
parameters, so its `PAR(5)` to `PAR(10)` are empty. A system with more than ten
parameters would move the block, and `internal_indices` raises for such a system.

The table gives the layout for FitzHugh–Nagumo, whose parameters are `a`, `b`, `c` and
`z`.

| Slot | `Idx` attribute, Fortran constant | Meaning | Set by | Andrus's slot |
|---|---|---|---|---|
| 1–4 | — | the system's parameters `a`, `b`, `c`, `z` | `auto_pars` from the instance | 1–4 |
| 5–10 | — | unused | — | 5–10 |
| 11 | `period`, `IP_PERIOD` | the period $T$ | stage 1, from the cycle, and free in every stage | 11 |
| 12 | `seg1`, `IP_SEG1` | the integration time of segment 1, `U(1:2)` | stage 1, as $T/2$, and free in every stage | 12 |
| 13 | `seg2`, `IP_SEG2` | the integration time of segment 2, `U(3:4)` | stage 1, as $T/2$, then continued by stage 3 to $(1 - \Theta)T$ | 13 |
| 14 | `copies`, `IP_COPIES` | the integration time of the isochron segment `U(9:10)`, `n_periods` periods | stage 4's start | 14 |
| 15 | `mult`, `IP_MULT` | the multiplier of the adjoint bundle between the segments | stage 2, from 1.2 down to 1 | 34 |
| 16 | `norm`, `IP_NORM` | $\vert w(0)\vert^2$ of the bundle at the junction | stage 2, 0 to 1 | 35 |
| 17 | `eta`, `IP_ETA` | the distance $\eta$ along the stable direction at the end of the isochron segment | stage 4's continuation parameter | 36 |
| 18–19 | `section_point`, `IP_SECTION_POINT_X/Y` | the point of the cycle's section through phase 0 | stage 1 from the cycle | — (his anchor is $y = $ const in `FB(6)`) |
| 20–21 | `section_normal`, `IP_SECTION_NORMAL_X/Y` | the normal of that section | stage 1 from the cycle | — |
| 22–23 | `base`, `IP_BASE_X/Y` | the base point `U(3:4)` at $t = 0$, printed by `PVLS` | AUTO, at every stage-4 point | 72–73 |
| 24–25 | `point`, `IP_POINT_X/Y` | the traced isochron point `U(9:10)` at $t = 0$, printed by `PVLS` | AUTO, at every stage-4 point | 74–75 |

`NPAR` is 36, which is AUTO's default (`MIN_NPAR`) and is enough for the block. Andrus's
file sets `NPAR = 80`, because his slots reach 75 and he prints the arclength
`GETP('STA')` into `PAR(80)`. The pipeline does not print that arclength.

Slots 22 to 25 are output and every other slot is input. `PVLS` writes the four output
slots at every point of a stage-4 branch, and stage 4 reads the traced isochron from the
branch columns of `PAR(24)` and `PAR(25)`. The input slots are set in the `PAR` dict of
a run's start solution, and the runner passes that dict to `run` as the `PAR` keyword.

A test keeps this table equal to the code. `tests/test_auto_codegen.py` builds the first
two cells of every row from `internal_indices(4)` and asserts that this page contains
them, so a change of the layout fails the test until the table is updated.

## The base constants file

Every run starts from the constants file `c.isochron`. For a planar system and the
default tolerances, `constants_file` writes the following text.

```text
IPS  =   1, IRS =   0, ILP =   1
NDIM = 2
NTST = 300, NCOL=   5, IAD =   3, ISP =   2, ISW = 1, IPLT= 0, NBC= 0, NINT= 0
NMX  = 1000, NPR= 100, MXBF=   0, IID =   2, ITMX= 10, ITNW= 5, NWTN= 3, JAC= 0
EPSL = 1e-10, EPSU = 1e-10, EPSS = 1e-9
DS   = 1.0, DSMIN= 1e-13, DSMAX= 1e-1, IADS=   1
NPAR = 36, THL =  {11: 0.0, 12: 0.0, 13: 0.0}, THU =  {}
```

The file equals Andrus's `c.fncMultiSeg` in every value except `NDIM` and `NPAR`. Four
groups of its constants stay in force for the runs:

- the collocation mesh (`NTST`, `NCOL`, `IAD`)
- the convergence tolerances and the limits on Newton's iterations (`EPSL`, `EPSU`,
  `EPSS`, `ITMX`, `ITNW`, `NWTN`)
- the bounds on the step size (`DSMIN`, `DSMAX`, `IADS`)
- the weights `THL`, which are zero for the three time slots, so that the period and
  the two segment times do not count toward the arclength of the continuation

The remaining values (`IPS`, `NDIM`, `NBC`, `NINT`, `ICP`, `DS`, `NMX` and `NPR`) are
placeholders, because every run passes its own.

A config can set the three tolerances and nothing else in the file. They are the fields
`epsl`, `epsu` and `epss` of `IsochronSettings`, and `settings.epss=1e-12` on the
command line sets one of them. `auto_session(ode, tolerances=...)` writes them into the
file, so they apply to every run of every stage. They are also part of the hash that
names a saved foliation.

## Each run reads the constants file, then applies its keywords

A run's constants come from two places, in a fixed order. AUTO's `run` first reads the
constants file. It then applies the keywords of the call, and a keyword replaces the
file's value for the same constant. AUTO keeps no constant from one run to the next. A
stage therefore passes, on each of its runs, every constant whose value differs from the
file.

Every stage makes its runs through `Runner.__call__(start, **constants)`, which calls
AUTO's `run(start, e="isochron", c="isochron", **constants)`. The keywords have three
sources:

- `bvp(ndim, nbc)` gives the four constants that all runs share: `IPS = 4`, which
  selects a boundary value problem, then `NDIM`, `NBC` and `NINT = 0`.
- The stage adds its own constants, which the next section lists.
- The runner adds `PAR` when the start is an `AutoSolution`, and takes it from the
  solution's `PAR` dict. The slot values pass from stage to stage in this way.

`Runner.constants` holds the keywords of the most recent run, and a failure report
includes them.

`NTST` is the one constant that the stages take from two sources. Stages 1 to 3 pass no
`NTST`, so they use the 300 intervals of the file. Stage 4 passes
`NTST = IsochronSettings.mesh_intervals`. That value is `ntst` when the setting is
given and `60 * n_periods` otherwise, which is 300 for the default of five periods. The
two sources agree at the defaults and differ when a config changes `n_periods` or
`ntst`.

## The constants each stage passes

Each row of the table lists the keywords that one run passes. A constant that a row
does not list keeps the file's value, so stages 1 to 3 use the file's mesh and every
run uses the file's tolerances. The names in the `ICP` column, such as `period` and
`seg1`, are the slots of the table above.

| Stage | Run | `NDIM`, `NBC` | `ICP` | Other constants | Stops at |
|---|---|---|---|---|---|
| 1 `periodic_orbit` | store the cycle | 4, 6 | `seg2, seg1, period` | `NMX = 1` | the start, interpolated onto the mesh and not corrected |
| 2 `adjoint_bundle` | the trivial bundle in `mult` | 8, 11 | `mult, norm, seg1, period` | `DS = -0.1`, `DSMAX = 0.1`, `NMX = 100`, `SP = [BP1]` | the first branch point, checked to be at `mult` $= 1$ |
| 2 | the switch onto the bundle | 8, 11 | the same | `ISW = -1`, `UZSTOP = {norm: 1.0}`, `NMX = 200`, restarted from AUTO's own `BP` point | `norm` $= 1$ |
| 3 `rotate_phase` | `seg2` down and up, one run each | 8, 11 | `seg2, mult, seg1, period` | `DS = ∓0.01`, `DSMAX = 0.05`, `NMX = 2000`, `NPR = 0`, `SP = []`, `UZR = {seg2: [(1 − Θ)T, …]}`, `RL0 = 0`, `RL1 = 1.01T` | the ends of $[0, 1.01T]$, with one `UZ` point per requested phase |
| 4 `isochron` | correct the start at $\eta = 0$ | 10, 13 | `eta, mult, seg1, period, base_x, base_y, point_x, point_y` | `NTST = mesh_intervals`, `NMX = 1` | the corrected start |
| 4 | the two halves in $\eta$ | 10, 13 | the same | `NTST = mesh_intervals`, `DS = ∓ds` (`1e-5`), `DSMAX = 10`, `NMX = max_steps` (`8000`), `NPR = 200`, `UZSTOP = {eta: ±eta_stop, point_x: box, point_y: box}`, `SP = [LP0, BP0]` | $\vert\eta\vert =$ `eta_stop`, the traced point on the box, or `max_steps` |

Two rows need a note.

Stage 3 matches each requested phase to a `UZ` point with a tolerance. It accepts a `UZ`
point whose `seg2` lies within `1e-8 * period` of the target, so a base point can be up
to $10^{-8}$ turns away from its recorded phase. One phase gets no `UZ` point: the phase
$\Theta = \tfrac12$, whose target is the `seg2` of the bundle that stage 3 starts from.
AUTO reports a user point only where the user function changes sign between two steps,
and never at the value from which a run starts. Stage 3 returns the bundle itself for that phase.

Stage 4 lists eight parameters in `ICP`, although its problem has four free parameters.
AUTO prints every parameter that `ICP` lists. The four extra entries are the slots of
the base point and of the traced point, and listing them puts both points into the
columns of the branch (AUTO manual, § ICP, parameter overspecification).

A test keeps this table equal to the code. `tests/test_auto_stages.py` records the
keywords of the eight runs that one phase takes on the Hopf normal form. For every row
it asserts the `NDIM`, `NBC`, `ICP` and `DS` cells and the constants that the row gives
as numbers. For stage 4 it also asserts the settings fields and the defaults that the
row quotes. The test needs an AUTO installation (the `auto` tier).

## Glossary of the AUTO constants

The table says what each constant does in the pipeline and names the section that
defines it in the AUTO-07p manual. The sections belong to the manual's chapter
"Description of AUTO-Constants". The manual is `doc/auto.tex`, or `auto.pdf`, in the
installed tree.

| Constant | Meaning here | Manual |
|---|---|---|
| `IPS` | the problem type: 4, a boundary value problem with `BCND` and `ICND` | § IPS |
| `NDIM` | the number of state components: 4, 8 or 10 by stage | § NDIM |
| `NBC` | the number of boundary conditions in `BCND`: 6, 11 or 13 | § NBC |
| `NINT` | integral constraints: none | § NINT |
| `NPAR` | the number of `PAR` slots: 36 | § NPAR |
| `JAC` | 0, so AUTO computes its Jacobian by finite differences. The exact `A(i,j)` in `rhs.inc` is for the adjoint equation and AUTO does not use it | § JAC |
| `NTST`, `NCOL` | the collocation mesh: intervals and collocation points per interval | § NTST, § NCOL |
| `IAD` | mesh adaptation every 3 steps | § IAD |
| `EPSL`, `EPSU` | Newton's relative convergence criterion on the parameters and on the solution, $10^{-10}$ by default (`IsochronSettings.epsl`, `epsu`) | § EPSL, § EPSU |
| `EPSS` | the relative arclength criterion for locating special points such as user points, $10^{-9}$ by default (`IsochronSettings.epss`) | § EPSS |
| `ITMX`, `NWTN`, `ITNW` | `ITMX` is the number of iterations allowed to locate a special point. `NWTN` is the number of full Newton steps before the Jacobian is frozen. `ITNW` is the number of Newton–Chord iterations allowed to a correction before the step is halved | § ITMX, § NWTN, § ITNW |
| `DS` | the first continuation step, with its sign the direction | § DS |
| `DSMIN`, `DSMAX`, `IADS` | the step-size bounds and the adaptation period | § DSMIN, § DSMAX, § IADS |
| `THL`, `THU` | the weights of the parameters and of the state in the pseudo-arclength. The three time slots have weight 0 | § THL, § THU |
| `NMX` | the bound on continuation steps of one run | § NMX |
| `RL0`, `RL1` | the bounds on the first `ICP` parameter, used by stage 3 on `seg2` | § RL0, § RL1 |
| `ICP` | the free parameters, with the overspecified ones printed | § ICP, § Parameter overspecification |
| `ISW` | 1 for an ordinary branch, −1 to switch branches at a `BP` | § ISW |
| `ISP` | 2 in the file, which detects every kind of special point. `SP` narrows the detection for one run | § ISP |
| `SP` | which special points are detected and how many stop the run: `BP1` stops at the first branch point, `LP0` and `BP0` turn detection off | § SP |
| `NPR` | a solution is printed every `NPR` steps, and with 0 only at special points | § NPR |
| `UZR`, `UZSTOP` | user points: a parameter value AUTO locates and labels `UZ`, and the variant that ends the run there | § UZR, § UZSTOP |
| `IPLT`, `IID`, `MXBF`, `ILP`, `IRS` | plotting column, diagnostic verbosity, no automatic branch following, fold detection as in the file, no restart label (the start is passed as an array) | § IPLT, § IID, § MXBF, § ILP, § IRS |

## Inspecting a run

The runner captures what AUTO prints, and a failed session keeps its files. Four things
can be read after a run.

- **The log shows every run as AUTO prints it.** The runner logs AUTO's output at
  `DEBUG` on the logger `deep_isochron.analysis.ode.auto.runner`. Call
  `logging.getLogger("deep_isochron.analysis.ode.auto").setLevel(logging.DEBUG)` before
  a session to see it.
- **The runner holds the output of its session.** `Runner.output` is every line that
  AUTO printed, `Runner.tail()` is the last 50 lines (`LOG_TAIL`), and
  `Runner.constants` is the keywords of the most recent run.
- **A failed phase returns an `IsochronFailure`.** The failure carries the exception,
  the tail, the constants and the session's directory, so a failed run can be read
  without running it again.
- **A session that raises keeps its directory.** The directory is named
  `deep_isochron_auto_*` and lies under the system's temporary directory. It holds the
  generated files and AUTO's `fort.*`, `b.*`, `s.*` and `d.*` files. A session whose
  block returns deletes its directory. `IsochronFailure.workdir` names a kept
  directory, and both the foliation's log line and `compute_isochrons.py` print it. To
  keep the directory of a session that succeeds, for example to run AUTO on the files
  by hand, open it with `auto_session(ode, keep=True)`.
