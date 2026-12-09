import ast
import json
import re
import subprocess
import sys
from importlib import metadata


def _normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _core_requirements(distribution):
    names = []
    for requirement in metadata.requires(distribution) or []:
        if "extra" in requirement.partition(";")[2]:
            continue
        names.append(_normalize(re.match(r"[A-Za-z0-9._-]+", requirement).group()))
    return names


def _dependency_closure(distribution):
    closure, pending = set(), [_normalize(distribution)]
    while pending:
        name = pending.pop()
        if name in closure:
            continue
        closure.add(name)
        try:
            pending.extend(_core_requirements(name))
        except metadata.PackageNotFoundError:
            continue
    return closure


def _module_level_imports(path):
    with open(path, encoding="utf-8") as source:
        tree = ast.parse(source.read())
    for statement in tree.body:
        if isinstance(statement, ast.Import):
            yield from (alias.name.partition(".")[0] for alias in statement.names)
        elif isinstance(statement, ast.ImportFrom) and statement.level == 0:
            yield statement.module.partition(".")[0]


def test_import_needs_only_core_dependencies():
    script = (
        "import json, sys, torch_world; "
        "print(json.dumps([m.__file__ for n, m in sys.modules.items() "
        "if n.partition('.')[0] == 'torch_world' and getattr(m, '__file__', None)]))"
    )
    loaded = json.loads(subprocess.run([sys.executable, "-c", script], capture_output=True, check=True).stdout)
    providers = metadata.packages_distributions()
    imported = {module for path in loaded for module in _module_level_imports(path)}
    third_party = {
        _normalize(distribution)
        for module in imported
        if module not in sys.stdlib_module_names
        for distribution in providers.get(module, [])
    }
    undeclared = third_party - _dependency_closure("torch-world")
    assert not undeclared, f"import torch_world imports packages missing from core dependencies: {sorted(undeclared)}"
