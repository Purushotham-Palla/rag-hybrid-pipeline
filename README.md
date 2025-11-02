# 🌐 Web RAG Hybrid Chatbot (Gemini + Hugging Face + FAISS)

Chat with any webpage content using **Google Gemini API** + **local Hugging Face embeddings (SentenceTransformer)**.  
It automatically scrapes a webpage, splits it into text chunks, builds local vector embeddings, and uses Gemini LLM to answer your questions contextually — all inside a simple Streamlit interface.

---

## 🚀 Features

✅ **Gemini LLM (via API)** — Generates intelligent, context-based answers.  
✅ **Local Embeddings** — Uses `all-MiniLM-L6-v2` from Hugging Face for fast semantic search.  
✅ **Web Scraping** — Automatically extracts clean text from any public webpage.  
✅ **FAISS Index** — Enables quick and efficient similarity search for retrieval.  
✅ **Streamlit Interface** — Chat easily through a modern, browser-based UI.  
✅ **Caching System (NEW)** — Avoids re-scraping and re-indexing for repeated queries.

---

## 🧩 Caching & Optimization

💡 **Why caching?**  
Streamlit re-runs the script top-to-bottom every time you interact (e.g., type a question).  
Without caching, this caused **the app to re-scrape and re-index the website every time** you ask a question — wasting time and API calls.

### 🛠️ Fix Implemented

Now, the scraper runs **only once per unique URL**.  
If you ask multiple questions for the same site, it reuses the stored FAISS index and chunk embeddings.

An interactive **Retrieval-Augmented Generation (RAG)** chatbot that:

- Scrapes any webpage 🕸️
- Embeds the content locally using **Hugging Face SentenceTransformer**
- Stores embeddings in a **FAISS vector database**
- Answers questions contextually using **Google Gemini API**

---

## 🧠 Tech Stack

- Python 3.9+
- Streamlit
- Google Gemini API
- Hugging Face (MiniLM)
- FAISS
- BeautifulSoup4

---

## ⚙️ Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/Purushotham-Palla/rag-hybrid-pipeline.git
cd rag-hybrid-pipeline
```
