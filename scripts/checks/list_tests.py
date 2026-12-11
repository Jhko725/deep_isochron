"""Print the index of the test suite: one line per test function, for the
``test-reviewer`` agent.

The agent judges a few test files at a time against the rule of
`docs/coding-standards.md` § Tests, and its third condition, that no other test pins
the same thing, needs a view of the whole suite. This script gives that view without
the agent reading every file. It parses every ``tests/test_*.py`` with ``ast`` and
prints, for each module-level ``def test_*``, four fields separated by tabs:

1. ``tests/test_x.py::name``;
2. its kinds, a comma-separated list drawn from ``given``, ``parametrize``, ``slow``
   and ``auto`` (its decorators) and ``raises`` (its body uses ``pytest.raises``);
3. its length in lines, from its first decorator to its last line;
4. the first sentence of its docstring.

Files come in sorted order and tests in file order. The suite has no test methods in
classes and no module-level ``pytestmark``, so neither is read. The script reads
syntax only and imports nothing from the package. It flags nothing and is not a hook.

Usage: ``uv run python scripts/checks/list_tests.py`` (no arguments), or
``uv run just test-index``. Exits 0.
"""

from __future__ import annotations

import ast
import os
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TEST_PREFIX = "test_"
DECORATOR_KINDS = ("given", "parametrize", "slow", "auto")
SENTENCE_END = re.compile(r"(?<=[.!?])\s")


@dataclass(frozen=True)
class IndexEntry:
    """One test function of the suite.

    **Attributes:**

    - `node_id`: ``tests/test_x.py::name``.
    - `kinds`: the kinds of the test, in the order of ``DECORATOR_KINDS`` and then
      ``raises``.
    - `length`: its length in lines, decorators included.
    - `summary`: the first sentence of its docstring, or ``""`` without one.
    """

    node_id: str
    kinds: tuple[str, ...]
    length: int
    summary: str


def _name_of(node: ast.expr) -> str:
    """The last component of a dotted name or call: ``parametrize`` for
    ``pytest.mark.parametrize(...)``, ``""`` for anything else."""
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def uses_pytest_raises(node: ast.FunctionDef) -> bool:
    """Whether the body of `node` calls ``pytest.raises``."""
    return any(
        isinstance(n, ast.Attribute)
        and n.attr == "raises"
        and isinstance(n.value, ast.Name)
        and n.value.id == "pytest"
        for n in ast.walk(node)
    )


def kinds_of(node: ast.FunctionDef) -> tuple[str, ...]:
    """The kinds of the test `node`: its decorator kinds, then ``raises``."""
    decorators = {_name_of(d) for d in node.decorator_list}
    kinds = [k for k in DECORATOR_KINDS if k in decorators]
    if uses_pytest_raises(node):
        kinds.append("raises")
    return tuple(kinds)


def first_sentence(node: ast.FunctionDef) -> str:
    """The first sentence of the docstring of `node`, on one line, or ``""``."""
    docstring = ast.get_docstring(node)
    if docstring is None:
        return ""
    text = " ".join(docstring.split())
    return SENTENCE_END.split(text, maxsplit=1)[0]


def entries(path: Path, root: Path) -> Iterator[IndexEntry]:
    """The test functions of the file `path`, in file order, named relative to
    `root`."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    file = path.relative_to(root).as_posix()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith(TEST_PREFIX):
            start = min([d.lineno for d in node.decorator_list] + [node.lineno])
            assert node.end_lineno is not None  # set by ast.parse
            yield IndexEntry(
                node_id=f"{file}::{node.name}",
                kinds=kinds_of(node),
                length=node.end_lineno - start + 1,
                summary=first_sentence(node),
            )


def index(root: Path) -> list[IndexEntry]:
    """Every test function of ``root/tests/test_*.py``, files in sorted order."""
    files = sorted((root / "tests").glob(f"{TEST_PREFIX}*.py"))
    return [e for f in files for e in entries(f, root)]


def format_entry(entry: IndexEntry) -> str:
    """The index line of `entry`: its four fields separated by tabs."""
    return "\t".join(
        [entry.node_id, ",".join(entry.kinds), str(entry.length), entry.summary]
    )


def main() -> int:
    """Print the index of the suite under `ROOT`; return the exit code."""
    try:
        for entry in index(ROOT):
            print(format_entry(entry))
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader, such as `head -1`, closed the pipe. Point stdout at the null
        # device so that the interpreter's flush at exit does not raise again.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 0


if __name__ == "__main__":
    sys.exit(main())
