"""
The recorded example pages call only names that exist in lair.

A page with recorded output (``.. code-block:: ipython``) does not run when the
docs build, so a rename that misses one would otherwise go unseen. Only names
are checked: ``from lair... import name`` and ``module.name`` on such a module.
"""

import ast
import importlib
import re
from pathlib import Path
from types import ModuleType

import pytest

EXAMPLES = Path(__file__).parents[1] / "docs" / "examples"
INPUT_LINE = re.compile(r"^\s+(?:In \[\d+\]|\.\.\.): ?(.*)$")  # a recorded input


def _code(text: str) -> str:
    """The inputs of a page's recorded blocks, without their outputs."""
    matches = (INPUT_LINE.match(line) for line in text.splitlines())
    return "\n".join(m.group(1) for m in matches if m)


def _lookup(module_name: str, name: str):
    try:
        return getattr(importlib.import_module(module_name), name)
    except AttributeError:
        return importlib.import_module(f"{module_name}.{name}")  # a submodule


def _missing(code: str) -> list[str]:
    """The lair names that ``code`` imports, or uses on an imported module, that lair lacks."""
    modules: dict[str, object] = {}  # a name in the code -> the lair module it is
    missing = []
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.ImportFrom) and (node.module or "").startswith("lair")
        ):
            continue
        for alias in node.names:
            try:
                obj = _lookup(node.module, alias.name)
            except ModuleNotFoundError as err:
                if not (err.name or "").startswith("lair"):
                    pytest.skip(f"needs {err.name}")  # an extra the environment lacks
                missing.append(f"{node.module}.{alias.name}")
            except (AttributeError, ImportError):
                missing.append(f"{node.module}.{alias.name}")
            else:
                if isinstance(obj, ModuleType):
                    modules[alias.asname or alias.name] = obj
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in modules
            and not hasattr(modules[node.value.id], node.attr)
        ):
            missing.append(f"{modules[node.value.id].__name__}.{node.attr}")
    return missing


@pytest.mark.parametrize("page", sorted(EXAMPLES.glob("*.rst")), ids=lambda p: p.stem)
def test_recorded_code_uses_names_that_exist(page):
    assert _missing(_code(page.read_text())) == []


def test_a_missing_name_is_found():
    code = "from lair import clock, nope\nfrom lair.clock import nope2\nclock.nope3(1)"
    assert _missing(code) == ["lair.nope", "lair.clock.nope2", "lair.clock.nope3"]


def test_only_the_inputs_of_a_recorded_block_are_read():
    page = "   In [1]: x = 1\n      ...: y = 2\n   Out[1]: 3\n   prose: not code\n"
    assert _code(page) == "x = 1\ny = 2"
