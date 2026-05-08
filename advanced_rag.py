from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings


def connect():
    llm = ChatOllama(model="llama3.2", temperature=0)
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    vectorstore = Chroma(
        collection_name="news_articles",
        persist_directory="chroma_persistent_storage",
        embedding_function=embeddings,
    )
    print("Connected to Ollama and ChromaDB!")
    return llm, embeddings, vectorstore


def ask_question():
    query = input("Question: ")
    return query


def search(vectorstore, queries):
    all_results = []
    seen = set()

    for query in queries:
        results = vectorstore.similarity_search(query, k=3)
        for result in results:
            if result.page_content not in seen:
                seen.add(result.page_content)
                all_results.append(result)

    print("\nTotal unique chunks found:", len(all_results))
    return all_results


def generate_answer(llm, query, results):
    context = ""
    for result in results:
        context = context + result.page_content + "\n\n"
        
    prompt = f"""
    Use the context below to answer the question.
    
    Context: {context}
    
    Question: {query}
    
    Answer: """
    
    
    answer = llm.invoke(prompt)
    return answer.content


def expand_query(llm, query):
    prompt = f"""You are a search expert.
Rewrite this question to be more detailed and rich with keywords.
Return ONLY the rewritten question, nothing else.

Original question: {query}
Rewritten question:"""
    
    expanded = llm.invoke(prompt).content
    print("\nExpanded query:", expanded)
    return expanded



def generate_multiple_queries(llm, query):
    prompt = f"""Generate 3 different versions of this question.
Use different words but keep the same meaning.
Return ONLY the 3 questions, one per line, nothing else.

Original question: {query}
3 versions:"""
    
    response = llm.invoke(prompt).content
    queries = [q for q in response.strip().split("\n") if q.strip()]
    for q in queries:
        print(" -", q)
    return queries
    

def main():
    llm, embeddings, vectorstore = connect()
    query = ask_question()
    expanded = expand_query(llm, query)     
    queries = generate_multiple_queries(llm, expanded)
    results = search(vectorstore, queries)
    answer = generate_answer(llm, query, results)
    print("\nAnswer:", answer)
    
    
    # print("Results:")
    # print("Chunks found", len(results)) 
    
 
    
    # peek inside ChromaDB
    # data = vectorstore.get(include=["embeddings", "documents"])
    # print("Total chunks saved:", len(data["documents"]))
    # print("\nFirst chunk text:", data["documents"][0])
    # print("\nFirst chunk vector:", data["embeddings"][0][:5], "...")

    # for result in results :
    #     print("\n---")
    #     print(result.page_content)
        
        
        




main()










# print("Advanced RAG starting...")