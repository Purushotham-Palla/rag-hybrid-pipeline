import streamlit as st
from google import genai
import requests
from bs4 import BeautifulSoup
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


# Initialize Gemini client

GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
client = genai.Client(api_key=GEMINI_API_KEY)


# CONFIGURATION VARIABLES

MAX_CHUNK_WORDS = 200
MAX_EMBED_CHUNKS = 50

# LOAD LOCAL EMBEDDING MODEL

@st.cache_resource
def load_embedding_model():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model

hf_model = load_embedding_model()

 
# STEP 1: SCRAPE WEB CONTENT
 
def scrape_website(url):
    response = requests.get(url, timeout=10)
    soup = BeautifulSoup(response.text, "html.parser")

    # Remove scripts and styles
    for s in soup(["script", "style"]):
        s.extract()

    text = soup.get_text(separator=" ")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = " ".join(lines)
    return text

 
# STEP 2: SPLIT TEXT INTO CHUNKS
 
def split_text(text, max_len=MAX_CHUNK_WORDS):
    words = text.split()
    chunks = [" ".join(words[i:i + max_len]) for i in range(0, len(words), max_len)]
    return chunks[:MAX_EMBED_CHUNKS]

 
# STEP 3: EMBEDDING + INDEXING
 
def create_embeddings_and_index(chunks):
    embeddings = hf_model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index, embeddings

 
# STEP 4: RETRIEVE MATCHING CHUNKS
 
def retrieve(query, index, chunks, top_k=3):
    query_vector = hf_model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vector, top_k)
    results = [chunks[i] for i in indices[0]]
    return results

 
# STEP 5: ASK GEMINI FOR ANSWER
 
def get_gemini_answer(context, query):
    prompt = f"""
You are a helpful AI assistant. Use the context below to answer the user's question.

Context:
{context}

Question:
{query}

Answer clearly and briefly:
"""
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )
    return response.text.strip()

 
# STREAMLIT UI
 
st.set_page_config(page_title="Web RAG Chatbot", page_icon="🤖", layout="centered")

st.title("🌐 Web RAG Chatbot")
st.caption("Gemini + Hugging Face")
#st.caption("Enter any webpage URL and chat with its content in real-time!")

# Step 1: Input URL
url = st.text_input("Enter any webpage URL and chat with its content in real-time!", placeholder="https://en.wikipedia.org/wiki/Artificial_intelligence")

if url:
    # Only scrape if URL is new
    if "last_url" not in st.session_state or st.session_state["last_url"] != url:
        with st.spinner("🕸️ Scraping and processing website..."):
            try:
                text = scrape_website(url)
                st.success(f"✅ Scraped {len(text)} characters.")
                chunks = split_text(text)
                index, embeddings = create_embeddings_and_index(chunks)
                st.success(f"✅ Created {len(chunks)} chunks and built FAISS index.")
                st.session_state["index"] = index
                st.session_state["chunks"] = chunks
                st.session_state["last_url"] = url  # ✅ Save current URL
            except Exception as e:
                st.error(f"❌ Failed to scrape or process: {e}")
    else:
        st.info("✅ Using cached data for this URL.")

# Step 2: Ask Questions
if "index" in st.session_state:
    query = st.text_input("💬 Ask a question about the webpage:")
    if query:
        with st.spinner("🤖 Thinking..."):
            chunks = st.session_state["chunks"]
            index = st.session_state["index"]
            retrieved_chunks = retrieve(query, index, chunks)
            context = "\n".join(retrieved_chunks)
            try:
                answer = get_gemini_answer(context, query)
                st.markdown("### 🤖 Answer:")
                st.write(answer)
            except Exception as e:
                st.error(f"❌ Gemini API Error: {e}")
