import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("compact_source", Path(__file__).resolve().parents[1] / "release/compact_source.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_future_docstrings_decorator_generator_and_async_behavior():
    source = '''# needless narrative
"""Module documentation used at runtime."""
from __future__ import annotations

def decorate(fn):
    # preserve the callable, not this comment
    fn.label = "wrapped"
    return fn

@decorate
def generate(n: Later):
    """Generator documentation."""
    yield from range(n)

async def total(n):
    return sum(generate(n))
'''
    compact = MODULE.compact_python(source)
    assert "needless narrative" not in compact
    assert "preserve the callable" not in compact
    namespaces = []
    for code in (source, compact):
        namespace = {}
        exec(compile(code, "example.py", "exec"), namespace)
        namespaces.append(namespace)
    a, b = namespaces
    assert a["__doc__"] == b["__doc__"]
    assert a["generate"].__doc__ == b["generate"].__doc__
    assert a["generate"].__annotations__ == b["generate"].__annotations__
    assert a["generate"].label == b["generate"].label == "wrapped"
    assert list(a["generate"](4)) == list(b["generate"](4)) == [0, 1, 2, 3]
    assert asyncio.run(a["total"](4)) == asyncio.run(b["total"](4)) == 6


def test_preserves_legal_header_shebang_encoding_and_type_comments():
    source = '''#!/usr/bin/env python
# -*- coding: latin-1 -*-
# Copyright Example Authors
# Licensed under the Example License.
# Permission paragraph must stay with this header.

label = "caf\xe9"  # type: str
'''
    compact = MODULE.compact_python(source)
    assert compact.startswith(source[:source.index('label =')].rstrip() + "\n")
    assert MODULE.tree_signature(source) == MODULE.tree_signature(compact)
    assert "# type: str" in compact
    assert compact.encode("latin-1").decode("latin-1") == compact


def test_type_ignore_is_preserved_verbatim():
    source = "# explanatory\n\nx = missing()  # type: ignore[name-defined]\n"
    assert MODULE.compact_python(source) == source


def test_export_preserves_originals_encoding_and_sealed_experiments(tmp_path):
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    (root / "experiments").mkdir()
    path = root / "src/demo.py"
    original = '# coding: latin-1\n# ordinary comment\nname = "caf\xe9"\n'.encode("latin-1")
    path.write_bytes(original)
    (root / "experiments/sealed.py").write_text("x=1\n")
    output = tmp_path / "compact"
    manifest = MODULE.export_tree(root, output)
    assert path.read_bytes() == original
    assert len(manifest["files"]) == 1
    assert not (output / "experiments").exists()
    namespace = {}
    exec(compile((output / "src/demo.py").read_bytes(), "demo.py", "exec"), namespace)
    assert namespace["name"] == "caf\xe9"
    saved = json.loads((output / "compact_manifest.json").read_text())
    assert saved["files"][0]["ast_equal_including_type_comments"]
    with pytest.raises(ValueError, match="new or empty"):
        MODULE.export_tree(root, output)


def test_export_preserves_ready_hash_sources_and_explicit_protection(tmp_path):
    root = tmp_path / "project"
    (root / "scripts").mkdir(parents=True)
    (root / "experiments/sealed").mkdir(parents=True)
    content = "# retain source hash\nx   =   1\n"
    for name in ("sealed", "explicit", "ordinary"):
        (root / f"scripts/{name}.py").write_text(content)
    (root / "experiments/sealed/READY.json").write_text(json.dumps({"files": {"scripts/sealed.py": "old-hash"}}))
    output = tmp_path / "compact"
    manifest = MODULE.export_tree(root, output, protected_paths=["scripts/explicit.py"])
    for name in ("sealed", "explicit"):
        assert (output / f"scripts/{name}.py").read_text() == content
    assert (output / "scripts/ordinary.py").read_text() != content
    assert sum(r["hash_protected"] for r in manifest["files"]) == 2


@pytest.mark.parametrize("relative", [".", "src", "src/nested", "scripts/nested", "release/proj2rep/nested"])
def test_refuses_overlapping_destination(tmp_path, relative):
    (tmp_path / "src").mkdir()
    with pytest.raises(ValueError):
        MODULE.export_tree(tmp_path, tmp_path / relative)


def test_invalid_source_fails_before_creating_export(tmp_path):
    (tmp_path / "project/src").mkdir(parents=True)
    (tmp_path / "project/src/broken.py").write_text("def broken(:\n")
    destination = tmp_path / "export"
    with pytest.raises(SyntaxError):
        MODULE.export_tree(tmp_path / "project", destination)
    assert not destination.exists()
