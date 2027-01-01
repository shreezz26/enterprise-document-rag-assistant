
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_text_splitter():
    return RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )


def test_text_is_split_into_chunks():
    text = "This is a document sentence. " * 200

    splitter = create_text_splitter()
    chunks = splitter.split_text(text)

    assert len(chunks) > 1


def test_chunks_do_not_exceed_configured_size():
    text = "Technical document content. " * 200

    splitter = create_text_splitter()
    chunks = splitter.split_text(text)

    assert all(len(chunk) <= 1000 for chunk in chunks)


def test_empty_text_returns_no_chunks():
    splitter = create_text_splitter()

    chunks = splitter.split_text("")

    assert chunks == []


def test_chunk_content_is_preserved():
    text = "Enterprise Document AI uses semantic retrieval."

    splitter = create_text_splitter()
    chunks = splitter.split_text(text)

    assert len(chunks) > 0
    assert "Enterprise Document AI" in chunks[0]

