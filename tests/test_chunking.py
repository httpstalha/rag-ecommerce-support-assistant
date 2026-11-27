from src.rag.chunking import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("", source="a.md") == []
    assert chunk_text("   \n  ", source="a.md") == []


def test_short_text_is_one_chunk():
    chunks = chunk_text("NovaMart offers free returns.", source="returns-policy.md")
    assert len(chunks) == 1
    assert chunks[0].source == "returns-policy.md"
    assert chunks[0].chunk_id == "returns-policy.md#0"


def test_long_text_is_split_and_each_chunk_within_size():
    text = " ".join(f"Sentence number {i} about returns and shipping." for i in range(60))
    chunks = chunk_text(text, source="a.md", chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(len(c.text) <= 220 for c in chunks)  # overlap tail may add a little
    assert all(c.text.strip() for c in chunks)


def test_overlap_preserves_context():
    text = "Alpha. " + "word " * 100 + "Omega returns policy."
    chunks = chunk_text(text, source="a.md", chunk_size=200, chunk_overlap=50)
    assert len(chunks) >= 2
    # The last chunk still contains the ending sentence.
    assert "Omega" in chunks[-1].text


def test_chunk_ids_are_unique():
    text = " ".join(f"Paragraph {i} about warranty and COD." for i in range(40))
    chunks = chunk_text(text, source="warranty.md", chunk_size=150, chunk_overlap=20)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
