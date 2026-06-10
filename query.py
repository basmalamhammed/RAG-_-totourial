from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---
Question: {question}
Answer the question based on the above context. If you don't have enough information, just say "I don't know".
"""

def main():
    query_text = input("Enter your question: ")
    
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    
    results = db.similarity_search_with_relevance_scores(query_text, k=4)
    
    print(f"\nFound {len(results)} results:")
    for doc, score in results:
        print(f"Score: {score:.4f} | {doc.page_content[:150]}...\n")
    
    context_text = "\n\n----\n\n".join([doc.page_content for doc, _ in results])
    
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    
    print("\n--- PROMPT ---\n")
    print(prompt)
    
    model = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.7
    )
    
    response = model.invoke(prompt)
    response_text = response.content
    
    sources = [doc.metadata.get("source", "Unknown") for doc, _ in results]
    
    print("\n--- RESPONSE ---\n")
    print(response_text)
    print("\nSources:", sources)

if __name__ == "__main__":
    main()