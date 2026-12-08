from pathlib import Path

import pytest

from ingestion.manifest import ManifestEntry
from scripts import check_sources
from scripts.check_sources import apply_changes, check_entry, summary_markdown

ENTRY = ManifestEntry(
    filename="rule.html", url="https://example.invalid/rule", file_type="html",
    effective_date="2026-01-01", program="core", title="Rule", min_chars=20,
)
PAGE = "<html><body><h1>Part 1</h1><p>{body}</p><footer>{footer}</footer></body></html>"


def _page(body: str, footer: str = "") -> bytes:
    return PAGE.format(body=body, footer=footer).encode()


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    (tmp_path / "rule.html").write_bytes(_page("The guaranty fee is two percent of the loan."))
    return tmp_path


def test_same_text_is_unchanged(raw_dir):
    result = check_entry(ENTRY, raw_dir, fetch=lambda e: _page("The guaranty fee is two percent of the loan."))
    assert result.status == "unchanged"


def test_byte_change_that_keeps_the_text_is_unchanged(raw_dir):
    # Same words, different markup: the index would not change, so no PR.
    fetched = _page("The guaranty fee is two percent of the loan.").replace(b"<p>", b'<p class="x">')
    assert check_entry(ENTRY, raw_dir, fetch=lambda e: fetched).status == "unchanged"


def test_changed_text_is_reported(raw_dir):
    result = check_entry(ENTRY, raw_dir, fetch=lambda e: _page("The guaranty fee is three percent of the loan."))
    assert result.status == "changed"
    assert result.old_chars and result.new_chars


def test_unreachable_source_is_failed_not_raised(raw_dir):
    def boom(entry):
        raise RuntimeError("Could not download rule.html after 3 attempts")

    result = check_entry(ENTRY, raw_dir, fetch=boom)
    assert result.status == "failed"
    assert "Could not download" in result.detail


def test_bot_challenge_page_is_failed_not_a_new_revision(raw_dir):
    result = check_entry(ENTRY, raw_dir, fetch=lambda e: _page("Checking"))
    assert result.status == "failed"
    assert str(raw_dir) not in result.detail and "/tmp" not in result.detail


def test_apply_writes_only_changed_files_and_refreshes_the_sources_table(raw_dir):
    old_prefix = check_sources._sha256((raw_dir / "rule.html").read_bytes())[:16]
    (raw_dir / "SOURCES.md").write_text(f"| `rule.html` | Rule | `{old_prefix}…` |\n")
    new_bytes = _page("The guaranty fee is three percent of the loan.")
    changed = check_entry(ENTRY, raw_dir, fetch=lambda e: new_bytes)
    other = ManifestEntry("other.pdf", "u", "pdf", "2026-01-01", "core", "Other")
    unchanged = check_sources.SourceCheck(other, "unchanged")

    assert apply_changes([changed, unchanged], raw_dir) == ["rule.html"]
    assert (raw_dir / "rule.html").read_bytes() == new_bytes
    assert not (raw_dir / "other.pdf").exists()
    table = (raw_dir / "SOURCES.md").read_text()
    assert f"`{check_sources._sha256(new_bytes)[:16]}…`" in table
    assert old_prefix not in table


def test_summary_and_github_outputs(raw_dir, tmp_path, monkeypatch):
    out = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    changed = check_entry(ENTRY, raw_dir, fetch=lambda e: _page("The guaranty fee is three percent of the loan."))
    failed = check_sources.SourceCheck(
        ManifestEntry("x.pdf", "u", "pdf", "d", "core", "X"), "failed", detail="a | b"
    )
    check_sources._write_github_outputs([changed, failed])
    assert out.read_text() == "changed=rule.html\nfailed=x.pdf\n"
    md = summary_markdown([changed, failed])
    assert "| `rule.html` | changed |" in md
    assert "a \\| b" in md
