
# Investment Analysis RAG System 📈

A local investment analysis Retrieval-Augmented Generation (RAG) project with a Streamlit frontend and Google Gemini embeddings.

## 🚀 What this repo contains

- `app.py`: Streamlit app for uploading PDFs, ingesting content, and querying the knowledge base.
- `requirements.txt`: Python dependencies.
- `serviceAccountKey.json`: Firebase service account key used by `app.py`.
- `.env`: Environment variables for Gemini configuration.

## 🛠️ Tech Stack

- Python 3.9+
- Streamlit
- Google GenAI / Gemini
- Firebase Firestore (used by `app.py`)
- PyMuPDF (`fitz`)
- LangChain text splitter
- python-dotenv

## 📋 Prerequisites

- Python 3.9 or newer
- Google Gemini API key
- `serviceAccountKey.json` in the project root for `app.py`

## ⚙️ Setup Instructions (Windows)

1. Open PowerShell in the project root.
2. Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Create or update the `.env` file in the project root with:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   ```

## ▶️ Run the Streamlit App

From the project root:
```powershell
streamlit run app.py
```

Then open the Streamlit URL shown in the terminal.

### What `app.py` does

- Loads `GEMINI_API_KEY` from `.env`
- Connects to Firebase Firestore using `serviceAccountKey.json`
- Lets you upload a PDF from the sidebar
- Chunks the PDF text, generates Gemini embeddings, and stores chunk data in Firestore
- Provides a live query interface for retrieval-style Q&A

