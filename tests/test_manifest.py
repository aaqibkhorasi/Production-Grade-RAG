from ingestion.manifest import CORPUS_MANIFEST, entry_for


def test_every_manifest_entry_has_a_title():
    assert all(e.title for e in CORPUS_MANIFEST)


def test_entry_for_returns_the_matching_entry():
    assert entry_for("sop_50_10_8_1.docx").title == "SBA SOP 50 10 8.1"


def test_entry_for_unknown_source_returns_none():
    assert entry_for("nope.pdf") is None
