from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings


def main() -> None:
    llm_model = "llama3.2"
    embedding_model = "mxbai-embed-large"
    persist_dir = "chroma_persistent_storage"
    collection_name = "news_articles"

    query = input("Question: ").strip()
    if not query:
        print("Please enter a question.")
        return

    embeddings = OllamaEmbeddings(model=embedding_model)
    vectorstore = Chroma(
        collection_name=collection_name,
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )

    results = vectorstore.similarity_search(query, k=5)
    if not results:
        print("\nNo relevant information found in the news articles.")
        return

    context = "\n\n---\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in results
    )

    prompt = f"""You are a helpful assistant. Answer the question using ONLY the information from the provided context.
If the context does not contain the answer, say "I don't have enough information to answer this question."

Context:
{context}

Question: {query}
Answer:"""

    llm = ChatOllama(model=llm_model, temperature=0)
    answer = llm.invoke(prompt).content

    print("\nAnswer:\n")
    print(answer)

    print("\nSources:")
    sources = {doc.metadata.get("source", "unknown") for doc in results}
    for src in sorted(sources):
        print(f"  - {src}")


if __name__ == "__main__":
    main()
