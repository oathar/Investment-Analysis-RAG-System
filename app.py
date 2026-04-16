"""
Investment Analysis RAG System
Author: [Athar Ramzan]
Description: A Streamlit app that allows users to upload an investment book PDF, processes it into vector embeddings using Google Gemini, stores them in Firebase Firestore, and provides a live query interface for retrieval-augmented generation (RAG) based on the ingested content. The system is optimized for performance and cost-efficiency, with robust error handling and retry logic for API calls.
"""

import os
import time
import tempfile
import streamlit as st
from google import genai
import firebase_admin
from firebase_admin import credentials, firestore
from dotenv import load_dotenv
import numpy as np
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load env
load_dotenv(override=True)


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(page_title="Investment RAG System", page_icon="📈", layout="wide")

# CSS
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        max-width: 1000px;
    }
    div.stButton > button {
        border-radius: 8px;
        transition: all 0.3s ease 0s;
        border: 1px solid #e0e0e0;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        border-color: #3282b8;
    }
    div[data-testid="stSidebar"] {
        background-color: #f8f9fa;
        border-right: 1px solid #e0e0e0;
    }
</style>
""", unsafe_allow_html=True)

st.title("📈 Investment Analysis Engine")
st.markdown("**This is a live query interface for retrieval-augmented generation (RAG) based on the ingested content.**")

@st.cache_resource(hash_funcs={str: lambda x: x})
def init_connections(api_key):
    if not api_key:
        st.error("Missing Gemini API Key in .env file.")
        st.stop()

    os.environ.setdefault("GOOGLE_API_KEY", api_key)
    client_genai = genai.Client(api_key=api_key)
    
    try:
        if not firebase_admin._apps:
            cred = credentials.Certificate('serviceAccountKey.json')
            firebase_admin.initialize_app(cred)
        db = firestore.client()
        collection = db.collection('book_chunks')
        return collection, client_genai
    except Exception as e:
        st.error(f"Error connecting to Firebase: {e}. Ensure you have 'serviceAccountKey.json' in the same folder.")
        st.stop()

collection, client_genai = init_connections(GEMINI_API_KEY)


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
            print(f"[RETRY_API_CALL] Attempt {attempt} failed with error: {err_msg}")
            if '404' in err_msg or 'NotFound' in err_msg or 'valid model' in err_msg:
                raise e # Fail instantly if the model name is incorrect
            if '429' in err_msg or 'RESOURCE_EXHAUSTED' in err_msg or 'TooManyRequests' in err_msg:
                print("[RETRY_API_CALL] Rate limit hit. Waiting 60s...")
                time.sleep(60)  # Wait for quota to reset
            else:
                print(f"[RETRY_API_CALL] Unknown error. Waiting {delay}s...")
                time.sleep(delay)
                delay *= backoff
            attempt += 1

# --- DOCUMENT INGESTION SIDEBAR ---
with st.sidebar:
    st.header("📄 Knowledge Base")
    st.info("Upload the investment book PDF below for vector ingestion and chunking.")
    
    uploaded_file = st.file_uploader("Upload your document (PDF)", type=["pdf"])
    force_reingest = st.checkbox("Force Re-Ingestion (Clear existing db)")
    start_ingest = False
    if uploaded_file is not None:
        start_ingest = st.button("Start Ingestion Process", type="primary")

if start_ingest:
    with st.sidebar.status("Ingesting PDF...", expanded=True) as status:
            try:
                st.write("Extracting text from PDF...")
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                
                doc = fitz.open(tmp_path)
                text = ""
                for page_num in range(len(doc)):
                    text += doc.load_page(page_num).get_text()
                
                if not text.strip():
                    status.update(label="No text found in PDF.", state="error")
                    st.stop()
                
                # Chunking parameters (increased size to reduce API calls)
                st.write(f"Chunking {len(text)} characters of text...")
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=5000,  # Increased to effectively reduce API calls while fitting in context
                    chunk_overlap=500,  # Increased to maintain context
                    length_function=len,
                )
                chunks = text_splitter.split_text(text)
                st.write(f"Generated {len(chunks)} text chunks.")
                
                # Embedding and storage
                st.write("Generating Vector Embeddings (models/gemini-embedding-001) & storing to Firebase...")
                st.write("*(Optimized: Larger chunks = fewer API calls. Should complete faster)*")
                
                # Check for existing progress to allow resuming
                all_existing_docs = list(collection.stream())
                existing_count = len(all_existing_docs)
                if existing_count == 0 or force_reingest:
                    for doc in all_existing_docs:
                        doc.reference.delete() # Clear if starting fresh or securely forced
                    existing_count = 0
                start_index = existing_count
                
                if start_index > 0:
                    st.write(f"🔄 Resuming ingestion from chunk {start_index} out of {len(chunks)}...")
                    
                progress_bar = st.progress(min(1.0, start_index/len(chunks)) if len(chunks) > 0 else 0, text="Starting API embeddings...")
                batch_size = 1
                
                for i in range(start_index, len(chunks), batch_size):
                    batch_chunks = chunks[i:i + batch_size]
                    
                    # Embedding generation in batch requests to reduce quota usage
                    resp = retry_api_call(
                        client_genai.models.embed_content,
                        model="gemini-embedding-001",
                        contents=batch_chunks,
                    )
                    embeddings = [emb.values for emb in resp.embeddings]
                    
                    # Build document structures
                    docs = []
                    for j, chunk_txt in enumerate(batch_chunks):
                        docs.append({
                            "chunk_id": i + j,
                            "text": chunk_txt,
                            "embedding": embeddings[j],
                            "source": uploaded_file.name
                        })
                        
                    # Storing in Firebase Firestore
                    for d in docs:
                        collection.add(d)
                    
                    pct = min(1.0, (i + batch_size) / len(chunks))
                    progress_bar.progress(pct, text=f"Processed: {min(i+batch_size, len(chunks))} / {len(chunks)} chunks")
                    
                    # Maximum safety against rate limits - 1 per 5 seconds is incredibly secure
                    time.sleep(5)
                
                status.update(label="System Initialization Complete! Text chunks and embeddings have been stored in Firebase.", state="complete")
            except Exception as e:
                status.update(label=f"Ingestion Interrupted: {str(e)}", state="error")

st.markdown("---")
# --- RETRIEVAL AND GENERATION ---
st.header("💬 Live Query Interface")

def get_embedding(query_text):
    response = retry_api_call(
        client_genai.models.embed_content,
        model="gemini-embedding-001",
        contents=query_text,
    )
    return response.embeddings[0].values

def cosine_similarity(v1, v2):
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10))

def retrieve_top_chunks(query, top_k=10):
    with st.spinner("Embedding query..."):
        query_embedding = get_embedding(query)
    
    with st.spinner("Calculating cosine-similarity..."):
        all_chunks = [doc.to_dict() for doc in collection.stream()]
        
        if not all_chunks:
            st.warning("No data found in Firebase. Please upload a PDF for ingestion first.")
            return []
            
        for chunk in all_chunks:
            chunk['similarity'] = cosine_similarity(query_embedding, chunk['embedding'])
            
        all_chunks.sort(key=lambda x: x['similarity'], reverse=True)
        return all_chunks[:top_k]

def generate_answer(query, context_chunks):
    if not context_chunks:
        return "No context available.", []
        
    context_text = "\n\n".join([f"--- Snippet {i+1} ---\n{chunk['text']}" for i, chunk in enumerate(context_chunks)])
    
    prompt = f"""You are a helpful and knowledgeable investment analysis assistant.
Answer the user's question strictly using information from the provided textbook context below.
IMPORTANT: Please start your answer with phrases like "According to the provided textbook..." to make it explicitly clear that the information is sourced directly from the uploaded document context.
If the context does not contain relevant information to form an answer, say "I cannot find the answer in the provided textbook." Do not hallucinate external information.

Context:
{context_text}

Question:
{query}

Answer strictly using information from the context above:"""

    with st.spinner("Generating answer..."):
        response = retry_api_call(
            client_genai.models.generate_content,
            model='gemini-2.5-flash',
            contents=prompt,
        )
        
    return response.text, context_chunks

# Academic Assignment Queries
st.subheader("🔍 Recommended Queries")
st.markdown("Select an academic question below to instantly query the RAG engine:")

queries = [
    "how to deal with brokerage houses?",
    "what is theory of diversification?",
    "how to become intelligent investor?",
    "how to do business valuation?",
    "what is putting all eggs in one basket analogy?"
]

selected_query = None

col1, col2 = st.columns(2)
with col1:
    if st.button("Query 1: " + queries[0]): selected_query = queries[0]
    if st.button("Query 2: " + queries[1]): selected_query = queries[1]
    if st.button("Query 3: " + queries[2]): selected_query = queries[2]

with col2:
    if st.button("Query 4: " + queries[3]): selected_query = queries[3]
    if st.button("Query 5: " + queries[4]): selected_query = queries[4]

st.markdown("---")

user_query = st.chat_input("Enter your custom investment question here...")
if user_query:
    selected_query = user_query

if selected_query:
    st.markdown(f"#### Question: *{selected_query}*")
    
    top_chunks = retrieve_top_chunks(selected_query)
    answer, used_chunks = generate_answer(selected_query, top_chunks)
    
    with st.chat_message("assistant"):
        st.markdown(answer)
        
        with st.expander("📚 View Retrieved Context Chunks (Backend Verification)"):
            for i, chunk in enumerate(used_chunks):
                st.markdown(f"**Chunk {i+1} (Similarity: {chunk['similarity']:.4f})**")
                st.info(chunk['text'])
                st.markdown("---")
