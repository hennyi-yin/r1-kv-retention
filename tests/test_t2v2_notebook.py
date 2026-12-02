"""Verify that the delivered single notebook contains the actual unpublished code."""
import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zlib

import nbformat
import pytest


def test_embedded_source_is_exact_and_rejects_corruption(tmp_path):
    import ast
    root=Path(__file__).resolve().parents[1]
    notebook=nbformat.read(root/"notebooks/T2_T3_PrefixV2.ipynb",as_version=4)
    nbformat.validate(notebook)
    code=[c.source for c in notebook.cells if c.cell_type=="code"]
    for cell in code:ast.parse(cell)
    bootstrap=code[1]
    target=tmp_path/"source";target.mkdir()
    namespace={"json":json,"base64":base64,"zlib":zlib,"hashlib":hashlib,"Path":Path,
        "tempfile":SimpleNamespace(mkdtemp=lambda **kwargs:str(target)),
        "os":SimpleNamespace(environ={})}
    exec(bootstrap,namespace)
    for name,text in namespace["sources"].items():
        assert (target/name).read_text(encoding="utf-8")==(root/name).read_text(encoding="utf-8")==text
    corrupt=bootstrap.replace(namespace["PAYLOAD"],base64.b64encode(zlib.compress(b'{}')).decode())
    with pytest.raises(AssertionError):exec(corrupt,namespace)
    assert "files.download(" not in "\n".join(code)
