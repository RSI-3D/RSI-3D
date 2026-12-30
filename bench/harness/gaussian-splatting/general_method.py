"""Reject newly introduced literal per-scene dispatch, retaining published baseline code."""

import ast
import re
from collections import Counter

from suite import TASK_SPECS, dev_scenes


def selectors(text, suffix, names):
    if suffix == ".py":
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            raise ValueError(f"Invalid submitted Python: {exc}") from exc
        keys = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                parts = [k for k in node.keys if k is not None]
            elif isinstance(node, (ast.If, ast.IfExp, ast.While, ast.comprehension)):
                parts = node.ifs if isinstance(node, ast.comprehension) else [node.test]
            elif isinstance(node, ast.match_case):
                parts = [node.pattern]
            elif isinstance(node, ast.Compare):
                parts = [node]
            elif isinstance(node, ast.Subscript):
                parts = [node.slice]
            else:
                continue
            for part in parts:
                if any(
                    isinstance(n, ast.Constant)
                    and isinstance(n.value, str)
                    and n.value.lower() in names
                    for n in ast.walk(part)
                ):
                    keys.append(ast.dump(part))
        return Counter(keys)
    quoted = "|".join(map(re.escape, sorted(names)))
    expr = r'(?:==|!=)\s*["\'](?:' + quoted + r')["\']'
    return Counter(re.findall(expr, text, flags=re.I))


def check(task, original, submitted):
    names = set(dev_scenes(TASK_SPECS[task][0])) | {
        "coffee_martini",
        "cut_roasted_beef",
    }
    old = original.read_text(errors="replace") if original.is_file() else ""
    new = submitted.read_text(errors="replace")
    if old == new:
        return
    added = selectors(new, submitted.suffix, names) - selectors(
        old, submitted.suffix, names
    )
    if added:
        raise ValueError(f"Scene-conditioned strategy in {submitted.name}")
