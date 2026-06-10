from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np

def main():
   
    embedding_function = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    vector = embedding_function.embed_query("apple")
   
    print(f"Vector for 'apple' : {vector[:5]}...")
    print(f"Vector length: {len(vector)}")
    
    vector1 = embedding_function.embed_query("apple")
    vector2 = embedding_function.embed_query("iphone")
    
    similarity = np.dot(vector1, vector2) / (np.linalg.norm(vector1) * np.linalg.norm(vector2))
    print(f"Similarity between apple and iphone: {similarity:.4f}")

if __name__ == "__main__":
    main()
    