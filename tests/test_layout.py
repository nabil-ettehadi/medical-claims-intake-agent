"""The agent (intake/) stands on its own: it never imports the evaluation code (evals/) or the dataset
generator (generator/), so a copy of intake/ alone, as the installed command has, runs every claim. The
installed command (pyproject.toml) carries all of intake/ and what it needs."""

import ast
import re
import sys
import tomllib

from intake import __version__
from intake.config import REPO_ROOT


def test_the_agent_never_imports_the_evaluation_code_or_the_dataset_generator():
    imports = []
    for path in sorted((REPO_ROOT / "intake").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                imports.append((path.name, node.module or "", node.level))
            elif isinstance(node, ast.Import):
                imports += [(path.name, alias.name, 0) for alias in node.names]
    assert any(module == "intake.pipeline" for _, module, _ in imports)  # the scan sees the agent's imports
    assert [i for i in imports if i[1].split(".")[0] in ("evals", "generator") or i[2] > 0] == []


# The name a package is installed under, where it differs from the name it is imported by.
DISTRIBUTIONS = {"PIL": "pillow", "dotenv": "python-dotenv"}


def test_the_installed_command_needs_exactly_the_packages_the_agent_imports_at_the_measured_versions():
    imported = set()
    for path in sorted((REPO_ROOT / "intake").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported.add(node.module.split(".")[0])
    imported -= {"intake", *sys.stdlib_module_names}
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    needed = dict(dependency.split("==") for dependency in project["dependencies"])
    pinned = dict(line.split("#")[0].strip().split("==")
                  for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
                  if "==" in line.split("#")[0])
    assert {DISTRIBUTIONS.get(name, name) for name in imported} == set(needed)
    assert {name: pinned[name] for name in needed} == needed


def test_the_installed_command_carries_every_file_of_the_agent():
    setuptools = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]
    files = [path for path in (REPO_ROOT / "intake").iterdir() if path.name != "__pycache__"]
    assert setuptools["packages"] == ["intake"] and "cli.py" in {path.name for path in files}
    assert all(path.is_file() for path in files)   # no subfolder: setuptools would leave it out
    assert sorted(path.name for path in files if path.suffix != ".py") == sorted(setuptools["package-data"]["intake"])


def test_the_package_the_installed_command_and_the_citation_have_one_version_number():
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    citation = re.search(r"^version: (\S+)$", (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.M)
    assert __version__ == project["version"] == citation.group(1)
