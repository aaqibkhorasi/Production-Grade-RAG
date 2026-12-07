"""One-off tool: convert the fee-notice PDF to Markdown with Docling.

Docling is heavy, so it is NOT a project dependency. Run `pip install docling`
in a separate environment, run this script there, and commit the resulting
`.docling.md` next to the PDF. It is never added to requirements.txt.

    python scripts/convert_pdf_with_docling.py

The first line of the output records the Docling version and the SHA-256 of the
PDF, so the loader can ignore the Markdown once the PDF changes.
"""

import hashlib
from pathlib import Path


def render_output(markdown: str, docling_version: str, source_sha256: str) -> str:
    return f"<!-- docling version={docling_version} source_sha256={source_sha256} -->\n{markdown}"


def main(pdf: Path = Path("data/raw/notice_7a_fees_fy2026.pdf")) -> None:
    # Imported here so the module (and its test) load without Docling installed.
    from importlib.metadata import version

    from docling.document_converter import DocumentConverter

    markdown = DocumentConverter().convert(pdf).document.export_to_markdown()
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    out = pdf.with_suffix(".docling.md")
    out.write_text(render_output(markdown, version("docling"), sha), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
