from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def load_news_articles(folder: str = "news_articles") -> list[Document]:
    docs: list[Document] = []
    root = Path(folder)

    for file_path in sorted(root.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        for i, chunk in enumerate(chunk_text(text), start=1):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={"source": str(file_path), "chunk": i},
                )
            )

    return docs


def list_documents(folder: str = "news_articles") -> None:
    root = Path(folder)
    files = sorted(root.glob("*.txt"))
    print(f"Documents in '{folder}': {len(files)}")
    for i, f in enumerate(files, start=1):
        print(f"  {i}. {f.name}")


def main() -> None:
    embedding_model = "mxbai-embed-large"
    persist_dir = "chroma_persistent_storage"
    collection_name = "news_articles"

    chunked_docs = load_news_articles("news_articles")
    if not chunked_docs:
        raise RuntimeError("No .txt files found in news_articles.")

    embeddings = OllamaEmbeddings(model=embedding_model)
    vectorstore = Chroma(
        collection_name=collection_name,
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )

    vectorstore.delete_collection()
    vectorstore = Chroma(
        collection_name=collection_name,
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    vectorstore.add_documents(chunked_docs)

    print(f"Indexed {len(chunked_docs)} chunks.")
    print(f"Collection: {collection_name}")
    print(f"Persisted at: {persist_dir}")


if __name__ == "__main__":
    main()
