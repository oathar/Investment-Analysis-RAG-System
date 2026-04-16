"""
Investment Analysis RAG System - Data Ingestion Script
This script handles the extraction of text from PDF documents, chunking the text into 
manageable pieces, and generating vector embeddings using Google Gemini. 
The final chunks and embeddings are stored in a MongoDB collection for later retrieval.
"""

import os
import time
import fitz  # PyMuPDF
from google import genai
from pymongo import MongoClient
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not MONGO_URI or MONGO_URI == "your_mongodb_connection_string_here":
    print("Error: Please set your MONGO_URI in the .env file.")
    exit()

if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here":
    print("Error: Please set your GEMINI_API_KEY in the .env file.")
    exit()

os.environ.setdefault("GOOGLE_API_KEY", GEMINI_API_KEY)
client_genai = genai.Client(api_key=GEMINI_API_KEY)

# MongoDB Connection
try:
    client = MongoClient(MONGO_URI)
    client.admin.command('ping')
    print("Connected to MongoDB successfully.")
except Exception as e:
    print(f"Error connecting to MongoDB: {e}")
    exit()

db = client['investment_rag']
collection = db['book_chunks']

def extract_text_from_pdf(pdf_path):
    print(f"Extracting text from {pdf_path}...")
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    print(f"Extracted {len(text)} characters.")
    return text

def chunk_text(text, chunk_size=5000, chunk_overlap=500):
    print(f"Chunking text (size={chunk_size}, overlap={chunk_overlap})...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = text_splitter.split_text(text)
    print(f"Created {len(chunks)} chunks.")
    return chunks

def retry_api_call(fn, *args, max_attempts=10, initial_delay=2, backoff=2, **kwargs):
    attempt = 1
    delay = initial_delay
    while True:
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt >= max_attempts:
                raise
            err_msg = str(e)
            if '429' in err_msg or 'RESOURCE_EXHAUSTED' in err_msg or 'TooManyRequests' in err_msg:
                print(f"Rate limit hit. Waiting 65s for quota to reset...")
                time.sleep(65)
            else:
                print(f"Retrying API call after error: {e}")
                time.sleep(delay)
                delay *= backoff
            attempt += 1


def get_embeddings_batch(texts):
    embeddings = []
    for text in texts:
        response = retry_api_call(
            client_genai.models.embed_content,
            model="gemini-embedding-001",
            contents=text,
        )
        embeddings.append(response.embeddings[0].values)
    return embeddings

def process_and_store(pdf_path):
    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        print("No text found in PDF.")
        return
    
    chunks = chunk_text(text)
    
    print("Generating embeddings and storing to MongoDB...")
    
    # Reset collection
    collection.delete_many({})
    
    batch_size = 20
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i:i + batch_size]
        
        try:
            response = retry_api_call(
                client_genai.models.embed_content,
                model="gemini-embedding-001",
                contents=batch_chunks,
            )
            embeddings = [emb.values for emb in response.embeddings]
            
            docs = []
            for j, chunk_text_str in enumerate(batch_chunks):
                docs.append({
                    "chunk_id": i + j,
                    "text": chunk_text_str,
                    "embedding": embeddings[j],
                    "source": os.path.basename(pdf_path)
                })
                
            collection.insert_many(docs)
            print(f"Stored chunks {i+1} to {min(i+batch_size, len(chunks))} in MongoDB.")
            
            # Rate limit mitigation for Gemini Free Tier
            time.sleep(5)
        except Exception as e:
            print(f"Error processing batch: {e}")
            time.sleep(10)
            
    print("Ingestion complete!")

if __name__ == "__main__":
    pdf_filename = "rag-assignment-pdf.pdf"
    if not os.path.exists(pdf_filename):
        print(f"Error: PDF file '{pdf_filename}' not found.")
    else:
        process_and_store(pdf_filename)
