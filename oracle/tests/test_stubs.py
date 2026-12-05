"""The type stub (`caliper/__init__.pyi`) must list every public class and
member the binding exposes, so a type checker never rejects working code."""

import ast
import pathlib

import caliper

STUB = (
    pathlib.Path(__file__).resolve().parents[2]
    / "crates/caliper-py/python/caliper/__init__.pyi"
)


def _stub():
    tree = ast.parse(STUB.read_text())
    classes, aliases = {}, set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            members = set()
            for n in node.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    members.add(n.name)
                elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                    members.add(n.target.id)
            classes[node.name] = members
        elif isinstance(node, ast.Assign):
            aliases |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return classes, aliases


def test_every_runtime_class_and_member_is_in_the_stub():
    classes, aliases = _stub()
    problems = []
    runtime = {
        n for n in dir(caliper) if not n.startswith("_") and isinstance(getattr(caliper, n), type)
    }
    for name in sorted(runtime - set(classes) - aliases):
        problems.append(f"class {name} has no stub")
    for name, members in sorted(classes.items()):
        cls = getattr(caliper, name, None)
        if not isinstance(cls, type):
            problems.append(f"stub class {name} does not exist at runtime")
            continue
        public = {m for m in dir(cls) if not m.startswith("_")}
        for m in sorted(public - members):
            problems.append(f"{name}.{m} missing from the stub")
        for m in sorted({m for m in members if not m.startswith("_")} - public):
            problems.append(f"{name}.{m} is in the stub but not at runtime")
    assert not problems, "\n".join(problems)
