# RAG Tutorial - Alice in Wonderland

A simple educational project demonstrating **Retrieval-Augmented Generation (RAG)** using the book *Alice's Adventures in Wonderland*.

## Purpose
This project is designed for **learning and teaching** purposes. It helps beginners understand how to build a basic RAG system using:

- LangChain
- Chroma Vector Database
- Hugging Face Embeddings (Local)
- Google Gemini (for chat generation)

---

## Project Structure
RAG totourial/
├── data/
│   └── books/
│       └── alice_in_wonderland.md
├── chroma/                  # Created automatically
├── src/
│   ├── data_creating.py     # Load documents, split & store
│   ├── query.py             # Ask questions
│   └── embedding_test.py    # Test embeddings
├── .env                     # Your API keys
├── requirements.txt
├── .gitignore
└── README.md



---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt

2. Add Your API Key
Create a .env file in the root folder:
envGOOGLE_API_KEY=your_google_api_key_here
3. Build the Vector Database
Bashpython src/data_creating.py
4. Run the Query Interface
Bashpython src/query.py

Features

Uses local embeddings (no rate limits after first download)
Simple and clean code for educational purposes
Easy to modify (you can change embedding models or LLM)


Notes

This project is open for modification and improvement.
You are free to change the embedding model, LLM, or add more documents.
First run of data_creating.py may take time to download the embedding model.


Technologies Used

LangChain — Framework
Hugging Face — Embeddings (all-MiniLM-L6-v2)
Chroma — Vector Store
Google Gemini — Chat Model