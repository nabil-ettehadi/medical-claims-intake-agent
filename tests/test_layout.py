"""The agent (intake/) stands on its own: it never imports the evaluation code (evals/) or the dataset
generator (generator/), so a copy of intake/ alone runs every claim."""

import ast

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
