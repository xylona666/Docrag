import pytest

from app.chunking import chunk_text


def test_short_text_is_one_chunk():
    assert [c.text for c in chunk_text("Hello world.", size=100, overlap=10)] == ["Hello world."]


def test_chunks_respect_size_and_cover_all_text():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(20))
    chunks = chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    for i in range(20):
        assert any(f"Paragraph {i} " in c.text for c in chunks)


def test_long_sentence_is_hard_split():
    chunks = chunk_text("x" * 1000, size=200, overlap=20)
    assert all(len(c.text) <= 200 for c in chunks)


def test_indexes_are_sequential():
    chunks = chunk_text("\n\n".join(["a " * 100] * 5), size=150, overlap=0)
    assert [c.index for c in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_rejects_bad_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", size, overlap)
