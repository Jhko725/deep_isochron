---
type: findings
status: current
updated: 2026-12-05
---

# Findings

The append-only ledger of anything discovered that bears on a reported result or constrains a later branch. Each row names its evidence and the action taken. Cleanup goes in [`roadmap.md`](roadmap.md).

| # | Date | Finding | Evidence | Affects | Action and state |
|---|---|---|---|---|---|
| 1 | 2026-11-25 | The code imported six packages that `pyproject.toml` did not declare: `omegaconf`, `optimistix`, `pillow`, `pyyaml`, `scipy` and `absl-py`. They were installed only as dependencies of other packages, so an upgrade of one of those could have removed them. | `scripts/checks/check_dependencies.py` run on the tree of `2d24c68`: 24 undeclared import lines of five packages, after `7425646` had declared `pyyaml` | every environment built from `pyproject.toml` | closed: all six are declared (`7425646`, `f7d8507`), and the check runs in `prek` and CI |
| 2 | 2026-12-05 | In equinox 0.13.8, a module that declares a field with `init=False` and a default loses a usable `__name__` after any pytree rebuild (`jax.tree.map`, `eqx.tree_at`, a restored checkpoint). The generated `flatten` tests `len(obj.__dict__) == num_fields` to decide whether the module is a wrapper. The default of such a field lives on the class, so the instance has one entry fewer and is taken for a wrapper. `unflatten` then writes the sentinel `MISSING` into `__name__`, `__qualname__`, `__doc__`, `__module__` and `__annotations__` of the rebuilt instance, and `eqx.filter_jit(module)` raises `TypeError: __name__ must be set to a string object` in `functools.wraps`. Every bijection here declares `smoothness` that way. | **[code]** `equinox/_module/_flatten.py` of 0.13.8 (`_FLAT_CODE`, `_SET_WRAPPERS`). A six-line module with one such field reproduces it. Version 0.13.8 is the newest release on PyPI on 2026-12-05, and a web search found no upstream report | every `eqx.filter_jit` of a module instance, in `plotting/` and in notebooks | open: the code jits the bound method, `eqx.filter_jit(module.__call__)`, which is unaffected. Reporting it upstream is Joon's decision |
