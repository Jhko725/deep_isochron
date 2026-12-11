# Adapted from Jhko725/UniversalForceReconstruction tests/test_checks.py at b9e4cc3.
"""Directed tests of the pure functions of ``scripts/checks/check_handoff.py``,
``scripts/checks/list_tests.py``, ``scripts/checks/check_tests.py``,
``scripts/checks/check_docs.py`` and ``scripts/docs/generate_references.py``.

The handoff script reads a handoff document and checks it against git, ``just`` and
pytest; these tests cover only the parts that read text, so they need no repository
state. The index's test reads a test file written in the test. The generator's test
renders a BibTeX string written in the test. The tests of ``check_tests.py`` write a
small ``tests/`` tree in ``tmp_path`` and count its problems.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import check_docs
import check_handoff
import check_tests
import list_tests
import markdown
import pytest


HANDOFF = """# Plan

Edit `a/b.py:3-5`. Add `c/d.md` (new). Then `just check`.

| File | Note |
|---|---|
| `e/f.py` (new) | `g/h.py` |

```bash
uv run just test dev tests/test_x.py::test_y -k "alpha and not beta" \\
    --maxfail=1
```
"""


def test_mentions_carry_their_lines_and_new_markers() -> None:
    """Each mention keeps its document line, and `(new)` exempts its own unit."""
    mentions = check_handoff.collect_mentions(markdown.parse(HANDOFF))
    assert [(p.line, p.path, p.numbers, p.new) for p in mentions.paths] == [
        (3, "a/b.py", (3, 5), False),
        (3, "c/d.md", (), True),
        (7, "e/f.py", (), True),
        (7, "g/h.py", (), False),
    ]
    assert [(r.line, r.name) for r in mentions.recipes] == [(3, "check"), (10, "test")]
    assert [(s.file, s.name) for s in mentions.selectors] == [
        ("tests/test_x.py", "test_y")
    ]
    assert [(e.expression, e.files) for e in mentions.expressions] == [
        ("alpha and not beta", ("tests/test_x.py",))
    ]


@pytest.mark.parametrize(
    ("expression", "node_id", "expected"),
    [
        ("alpha and not beta", "tests/t.py::test_Alpha", True),
        ("alpha and not beta", "tests/t.py::test_alpha_beta", False),
        ("(alpha or beta) and t.py", "tests/t.py::test_beta[1]", True),
    ],
)
def test_keyword_matcher_follows_pytest(
    expression: str, node_id: str, expected: bool
) -> None:
    """The matcher agrees with pytest's `-k` semantics on and, or, not and groups."""
    assert check_handoff.keyword_matcher(expression)(node_id) is expected


@pytest.mark.protects(
    "an unparsable -k expression would crash the handoff check instead of becoming a "
    "finding"
)
def test_keyword_matcher_rejects_an_unparsable_expression() -> None:
    """An expression that ends in an operator raises `ValueError`."""
    with pytest.raises(ValueError, match="does not parse"):
        check_handoff.keyword_matcher("alpha and")


def test_path_findings_flag_a_missing_file_and_a_line_past_the_end() -> None:
    """A missing file and a line past the end are each one finding."""
    ref = check_handoff.PathRef(4, "a/b.py", (2, 9), False)
    assert check_handoff.path_findings(ref, None) == [
        check_handoff.Finding(4, "`a/b.py` does not exist")
    ]
    assert len(check_handoff.path_findings(ref, 5)) == 1
    assert check_handoff.path_findings(ref, 9) == []


def test_index_lists_a_test_with_its_kinds_and_first_sentence(tmp_path: Path) -> None:
    """A `@given` test whose body uses `pytest.raises` is listed with both kinds and the
    first sentence of its docstring."""
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_x.py").write_text(
        """from hypothesis import given, strategies as st
import pytest


@given(st.integers())
def test_y(n):
    \"\"\"The first sentence. The second sentence.\"\"\"
    with pytest.raises(ValueError):
        int("x")
""",
        encoding="utf-8",
    )
    assert [list_tests.format_entry(e) for e in list_tests.index(tmp_path)] == [
        "tests/test_x.py::test_y\tgiven,raises\t5\tThe first sentence."
    ]


CLEAN_HELPERS = """PRIVATE_IMPORTS = {"_kept": "a reason", "_kept_module": "a reason"}
"""

CLEAN_TEST = """import pytest
from deep_isochron.analysis import _kept, public


@pytest.mark.protects("a wrong number would go unnoticed")
def test_marked():
    with pytest.raises(ValueError):
        public()


from deep_isochron.analysis._kept_module import name
"""


def _tree(tmp_path: Path, test: str, helpers: str = CLEAN_HELPERS) -> Path:
    """A repository root in `tmp_path` whose ``tests/`` holds `helpers` as
    ``helpers.py`` and `test` as ``test_x.py``."""
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "helpers.py").write_text(helpers, encoding="utf-8")
    (tests / "test_x.py").write_text(test, encoding="utf-8")
    return tmp_path


def test_test_check_passes_a_marked_raise_and_a_listed_private_import(
    tmp_path: Path,
) -> None:
    """A raise with its marker, a private name and an import from a private module, both
    listed in `PRIVATE_IMPORTS`, give no problem."""
    assert check_tests.problems(_tree(tmp_path, CLEAN_TEST)) == []


@pytest.mark.parametrize(
    ("before", "after", "line"),
    [
        ('@pytest.mark.protects("a wrong number would go unnoticed")\n', "", 5),
        ('protects("a wrong number would go unnoticed")', "protects()", 5),
        ('protects("a wrong number would go unnoticed")', 'protects("  ")', 5),
        (
            "    with pytest.raises(ValueError):\n        public()",
            "    public()",
            5,
        ),
        ("_kept, public", "_kept, _other, public", 2),
        (
            "_kept_module import name\n",
            "_kept_module import name\nimport deep_isochron.analysis._hidden\n",
            12,
        ),
    ],
    ids=[
        "raise-without-marker",
        "marker-without-reason",
        "marker-with-blank-reason",
        "marker-without-raise",
        "unlisted-private-import",
        "unlisted-private-module",
    ],
)
def test_test_check_flags_one_problem_per_violation(
    tmp_path: Path, before: str, after: str, line: int
) -> None:
    """Each violation of a rule of the check is one problem, on its line of
    ``tests/test_x.py``."""
    assert before in CLEAN_TEST
    root = _tree(tmp_path, CLEAN_TEST.replace(before, after))
    found = check_tests.problems(root)
    assert [(p.path, p.line) for p in found] == [("tests/test_x.py", line)]


def test_test_check_flags_a_stale_private_import(tmp_path: Path) -> None:
    """A key of `PRIVATE_IMPORTS` that no file under ``tests/`` imports is one
    problem, on its line of ``tests/helpers.py``."""
    helpers = (
        "PRIVATE_IMPORTS = {\n"
        '    "_kept": "a reason",\n'
        '    "_gone": "a reason",\n'
        '    "_kept_module": "a reason",\n'
        "}\n"
    )
    found = check_tests.problems(_tree(tmp_path, CLEAN_TEST, helpers))
    assert [(p.path, p.line) for p in found] == [("tests/helpers.py", 3)]


def test_unconfirmed_marker_counts_outside_review_rows_and_code_font() -> None:
    """Rule 7 of ``check_docs.py`` counts a marker in prose, also in prose under
    *Review notes*, and leaves out a mention in code font and a row of the review
    table, which a closed round does not let anyone edit."""
    body = "\n".join(
        [
            "## Design",
            "1. A choice. **[unconfirmed]**",
            "The marker `[unconfirmed]` is a mention.",
            "| a table outside the review | [unconfirmed] |",
            "## Review notes",
            "A sentence under the heading. [unconfirmed]",
            "| `a.py` — a change [unconfirmed] | Confirmed | None |",
            "## Later",
            "| a row after the review [unconfirmed] |",
        ]
    )
    assert list(check_docs.unconfirmed_lines(body)) == [2, 4, 6, 9]


@pytest.fixture(scope="module")
def generator() -> ModuleType:
    """``scripts/docs/generate_references.py``, loaded from its file, since
    ``scripts/docs`` is not on the pytest path."""
    path = Path(__file__).parents[1] / "scripts" / "docs" / "generate_references.py"
    spec = importlib.util.spec_from_file_location("generate_references", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # A dataclass looks its module up in sys.modules while it is being defined.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_references_list_an_entry_with_a_key_field_under_that_key(
    generator: ModuleType,
) -> None:
    """An entry with a `key` field and no author is listed under the field's value,
    and its reference opens with the title."""
    text = """@misc{auto07p,
  key = {AUTO-07p},
  title = {AUTO-07p: continuation and bifurcation software},
  url = {https://github.com/auto-07p/auto-07p},
}
"""
    assert generator.references(text) == [
        generator.Reference(
            "AUTO-07p",
            "AUTO-07p: continuation and bifurcation software. "
            "<https://github.com/auto-07p/auto-07p>",
        )
    ]
