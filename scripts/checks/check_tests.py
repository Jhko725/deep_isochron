"""Check the two parts of the test rule of `docs/coding-standards.md` § Tests that a
script can decide: the ``protects`` marker on a test of a raise, and the private
imports of the tests.

A raise is tested only when it protects a result, and the test says what it protects
in a marker, ``@pytest.mark.protects("<what goes wrong without the raise>")``. A test
imports no private name of the package and nothing from a private module of it; an
exception is a key of the literal dictionary ``PRIVATE_IMPORTS`` in
``tests/helpers.py``, with its reason as the value. The check parses the files with
``ast`` and flags five patterns:

1. A test function (a module-level ``def test_*`` in ``tests/test_*.py``) whose body
   uses ``pytest.raises`` and that has no ``protects`` marker.
2. A ``protects`` marker whose arguments are not one non-empty string.
3. A ``protects`` marker on a test whose body does not use ``pytest.raises``.
4. An import, in any Python file under ``tests/``, from ``deep_isochron`` or one of its
   submodules, of a name that begins with ``_`` and is not a key of
   ``PRIVATE_IMPORTS``.
5. An import, in any Python file under ``tests/``, whose module path under
   ``deep_isochron`` has a component that begins with ``_`` and is not a key of
   ``PRIVATE_IMPORTS``: ``from deep_isochron.x._private import name`` or
   ``import deep_isochron.x._private``.

A key of ``PRIVATE_IMPORTS`` that no file under ``tests/`` imports, as a name or as a
module component, is flagged too, since its reason has ended. A string that names a
private module, such as the target of ``monkeypatch.setattr``, is not an import and is
not flagged.

The check reads ``PRIVATE_IMPORTS`` by parsing ``tests/helpers.py``, never by importing
it, and it imports nothing from the package or from ``tests/``.

Usage: ``uv run python scripts/checks/check_tests.py`` (no arguments: it walks
``tests/``). Prints ``path:line: reason`` for each problem and then the count, and exits
1 when the count is not 0.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from list_tests import TEST_PREFIX, uses_pytest_raises


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "deep_isochron"
HELPERS = Path("tests") / "helpers.py"
ALLOWED_NAME = "PRIVATE_IMPORTS"
MARKER = "protects"


@dataclass(frozen=True)
class Problem:
    """One flagged line.

    **Attributes:**

    - `path`: the file, relative to the repository root.
    - `line`: the line in `path`.
    - `reason`: what is wrong.
    """

    path: str
    line: int
    reason: str

    def __str__(self) -> str:
        """The printed line, ``path:line: reason``."""
        return f"{self.path}:{self.line}: {self.reason}"


@dataclass(frozen=True)
class Marker:
    """One ``protects`` marker of a test function.

    **Attributes:**

    - `line`: the line of the decorator.
    - `reason`: its one non-empty string argument, or ``""`` when its arguments are
        anything else.
    """

    line: int
    reason: str


@dataclass(frozen=True)
class TestFunctionFacts:
    """What the check reads from one test function.

    **Attributes:**

    - `path`: the file, relative to the repository root.
    - `line`: the line of its ``def``.
    - `uses_raises`: whether its body uses ``pytest.raises``.
    - `markers`: its ``protects`` markers, in decorator order.
    """

    path: str
    line: int
    uses_raises: bool
    markers: tuple[Marker, ...]


@dataclass(frozen=True)
class PrivateImport:
    """One private name imported from the package, or one private component of the
    module path of an import from it.

    **Attributes:**

    - `path`: the importing file, relative to the repository root.
    - `line`: the line of the import.
    - `name`: the imported name or the module component, which begins with ``_``.
    - `module`: whether `name` is a component of the module path rather than an
        imported name.
    """

    path: str
    line: int
    name: str
    module: bool


def is_protects_marker(decorator: ast.expr) -> bool:
    """Whether `decorator` is ``pytest.mark.protects``, called or not."""
    node = decorator.func if isinstance(decorator, ast.Call) else decorator
    return (
        isinstance(node, ast.Attribute)
        and node.attr == MARKER
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "mark"
    )


def marker_reason(decorator: ast.expr) -> str:
    """The reason of the ``protects`` marker `decorator`: its one non-empty string
    argument, stripped, or ``""`` when it has none, several or a keyword."""
    if not isinstance(decorator, ast.Call) or decorator.keywords:
        return ""
    if len(decorator.args) != 1:
        return ""
    arg = decorator.args[0]
    if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
        return ""
    return arg.value.strip()


def test_function_facts(path: Path, root: Path) -> Iterator[TestFunctionFacts]:
    """The module-level test functions of the file `path`, in file order, named
    relative to `root`."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    file = path.relative_to(root).as_posix()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith(TEST_PREFIX):
            yield TestFunctionFacts(
                path=file,
                line=node.lineno,
                uses_raises=uses_pytest_raises(node),
                markers=tuple(
                    Marker(d.lineno, marker_reason(d))
                    for d in node.decorator_list
                    if is_protects_marker(d)
                ),
            )


def imported_modules(node: ast.AST) -> list[tuple[str, list[str]]]:
    """The absolute modules that the statement `node` imports from, each with the
    names it imports from that module: ``import a.b`` gives ``("a.b", [])`` and
    ``from a.b import c`` gives ``("a.b", ["c"])``. A relative import and any other
    statement give none."""
    if isinstance(node, ast.Import):
        return [(alias.name, []) for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return [(node.module, [alias.name for alias in node.names])]
    return []


def private_imports(path: Path, root: Path) -> Iterator[PrivateImport]:
    """Every component beginning with ``_`` of a package module that the file `path`
    imports from, and every name beginning with ``_`` that it imports from one, at any
    depth of the file, named relative to `root`."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    file = path.relative_to(root).as_posix()
    for node in ast.walk(tree):
        for module, names in imported_modules(node):
            head, *components = module.split(".")
            if head != PACKAGE:
                continue
            for c in components:
                if c.startswith("_"):
                    yield PrivateImport(file, node.lineno, c, module=True)
            for name in names:
                if name.startswith("_"):
                    yield PrivateImport(file, node.lineno, name, module=False)


def allowed_private_imports(path: Path) -> dict[str, int]:
    """The keys of the literal dictionary ``PRIVATE_IMPORTS`` in the file `path`, each
    with its line.

    **Raises:**

    `ValueError` when the file assigns no literal dictionary to ``PRIVATE_IMPORTS``
    at module level.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        value = getattr(node, "value", None)
        if (
            isinstance(target, ast.Name)
            and target.id == ALLOWED_NAME
            and isinstance(value, ast.Dict)
        ):
            names = ast.literal_eval(value)
            lines = [k.lineno for k in value.keys if k is not None]
            return dict(zip(names, lines, strict=True))
    raise ValueError(f"{path}: no literal dictionary {ALLOWED_NAME} at module level")


def function_problems(facts: TestFunctionFacts) -> Iterator[Problem]:
    """The problems of one test function: a raise without a marker, a marker without
    a reason, a marker without a raise."""
    if facts.uses_raises and not facts.markers:
        yield Problem(
            facts.path,
            facts.line,
            'uses pytest.raises without @pytest.mark.protects("<reason>")',
        )
    for marker in facts.markers:
        if not marker.reason:
            yield Problem(
                facts.path,
                marker.line,
                "a protects marker needs one non-empty string: what goes wrong "
                "without the raise",
            )
        if not facts.uses_raises:
            yield Problem(
                facts.path,
                marker.line,
                "a protects marker on a test that does not use pytest.raises",
            )


def import_problems(
    imports: list[PrivateImport], allowed: dict[str, int], helpers: str
) -> Iterator[Problem]:
    """The problems of the private imports: a name or module component that `allowed`
    does not list, and a key of `allowed`, on its line of the file `helpers`, that
    nothing imports."""
    for i in imports:
        if i.name not in allowed:
            what = "from the private module" if i.module else "the private name"
            yield Problem(
                i.path,
                i.line,
                f"imports {what} {i.name}; add it to {ALLOWED_NAME} in {helpers} "
                "with its reason, or use a public name",
            )
    imported = {i.name for i in imports}
    for name, line in allowed.items():
        if name not in imported:
            yield Problem(
                helpers,
                line,
                f"{ALLOWED_NAME} lists {name}, which no file under tests/ imports",
            )


def problems(root: Path) -> list[Problem]:
    """Every problem of the ``tests/`` tree under `root`."""
    tests = root / "tests"
    found = [
        p
        for f in sorted(tests.glob(f"{TEST_PREFIX}*.py"))
        for facts in test_function_facts(f, root)
        for p in function_problems(facts)
    ]
    imports = [i for f in sorted(tests.rglob("*.py")) for i in private_imports(f, root)]
    allowed = allowed_private_imports(root / HELPERS)
    found.extend(import_problems(imports, allowed, HELPERS.as_posix()))
    return found


def main() -> int:
    """Run the check over `ROOT`; return the exit code."""
    found = problems(ROOT)
    for p in found:
        print(p)
    print(f"{len(found)} problem(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
