import importlib.util
import re
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "convert_pdf_with_docling",
    Path(__file__).parent.parent / "scripts" / "convert_pdf_with_docling.py",
)
convert = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(convert)


def test_render_output_header():
    out = convert.render_output("x", "2.1.0", "ab" * 32)

    first, rest = out.split("\n", 1)
    assert re.fullmatch(r"<!-- docling version=2\.1\.0 source_sha256=[0-9a-f]{64} -->", first)
    assert first == f"<!-- docling version=2.1.0 source_sha256={'ab' * 32} -->"
    assert rest == "x"
