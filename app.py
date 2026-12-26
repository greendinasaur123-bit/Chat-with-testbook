import streamlit as st
import re
from io import BytesIO
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Chat with Your Textbook",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background: #0b1020; color: #eef2ff; }
    section[data-testid="stSidebar"] { background: #111a30; }
    .hero {
        padding: 1.5rem 1.7rem; border-radius: 18px;
        background: linear-gradient(120deg, #18294b, #253b67);
        border: 1px solid #344b75; margin-bottom: 1.2rem;
    }
    .hero h1 { color: white; margin: 0; font-size: 2rem; }
    .hero p { color: #c7d5f2; margin: .45rem 0 0 0; }
    .answer {
        background: #131f36; border: 1px solid #2b4165;
        padding: 1rem 1.2rem; border-radius: 14px; margin: .7rem 0;
    }
    .source {
        color: #9eb8e8; font-size: .9rem; font-weight: 600;
        margin-bottom: .45rem;
    }
    div.stButton > button {
        border-radius: 10px; font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

def clean_text(text):
    text = re.sub(r"\s+", " ", text or "")
    return text.strip()

def split_into_chunks(text, max_words=180, overlap=35):
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks

@st.cache_data(show_spinner=False)
def extract_pdf(pdf_bytes):
    reader = PdfReader(BytesIO(pdf_bytes))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            content = clean_text(page.extract_text() or "")
        except Exception:
            content = ""
        if content:
            pages.append({"page": page_number, "text": content})
    return pages, len(reader.pages)

def build_index(pages):
    chunks = []
    for page in pages:
        for chunk in split_into_chunks(page["text"]):
            chunks.append({"page": page["page"], "text": chunk})
    if not chunks:
        return None, chunks
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([item["text"] for item in chunks])
    return (vectorizer, matrix), chunks

def find_answers(question, index, chunks, top_k=4):
    vectorizer, matrix = index
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix).flatten()
    best = scores.argsort()[::-1][:top_k]
    results = []
    for idx in best:
        if scores[idx] > 0:
            item = dict(chunks[idx])
            item["score"] = float(scores[idx])
            results.append(item)
    return results

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None
if "pages" not in st.session_state:
    st.session_state.pages = None
if "index" not in st.session_state:
    st.session_state.index = None
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "page_count" not in st.session_state:
    st.session_state.page_count = 0

with st.sidebar:
    st.markdown("## 📚 Your textbook")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded_file is not None:
        if uploaded_file.name != st.session_state.pdf_name:
            with st.spinner("Reading your textbook..."):
                try:
                    pages, page_count = extract_pdf(uploaded_file.getvalue())
                    index, chunks = build_index(pages)
                    st.session_state.pages = pages
                    st.session_state.page_count = page_count
                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.session_state.pdf_name = uploaded_file.name
                    st.session_state.messages = []
                except Exception as exc:
                    st.error(f"Could not read this PDF: {exc}")
                    st.stop()

    if st.session_state.pdf_name:
        st.success(f"Loaded: {st.session_state.pdf_name}")
        st.caption(f"{st.session_state.page_count} PDF pages")
        if st.button("🗑️ Remove textbook", use_container_width=True):
            for key in ["pdf_name", "pages", "index", "chunks"]:
                st.session_state[key] = None
            st.session_state.page_count = 0
            st.session_state.messages = []
            st.rerun()
    else:
        st.info("Upload a PDF to start asking questions.")
    st.markdown("---")
    st.caption("Private session • No API key • PDF text is processed by this app.")

st.markdown("""
<div class="hero">
  <h1>📖 Chat with Your Textbook</h1>
  <p>Upload a chapter, ask a question, and find the most relevant passages with page references.</p>
</div>
""", unsafe_allow_html=True)

if not st.session_state.pdf_name:
    st.markdown("### Get started")
    st.write("Upload a PDF in the sidebar. The app will extract its text and make it searchable.")
    st.info("Tip: Text-based PDFs work best. Scanned PDFs that contain only images need OCR, which this basic version does not include.")
elif not st.session_state.pages:
    st.warning("No selectable text was found in this PDF. Try a text-based PDF rather than a scanned image.")
elif st.session_state.index is None:
    st.warning("There isn't enough readable text to search in this PDF.")
else:
    st.caption(f"Currently reading **{st.session_state.pdf_name}**")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                for source in message["sources"]:
                    st.markdown(
                        f'<div class="answer"><div class="source">📄 Page {source["page"]}</div>{source["text"]}</div>',
                        unsafe_allow_html=True
                    )

    question = st.chat_input("Ask something from your textbook...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        results = find_answers(
            question, st.session_state.index, st.session_state.chunks
        )
        with st.chat_message("assistant"):
            if results:
                st.markdown("### 🔎 Relevant passages from your textbook")
                st.caption("These are matching textbook excerpts, not AI-generated explanations.")
                for result in results:
                    st.markdown(
                        f'<div class="answer"><div class="source">📄 Page {result["page"]}</div>{result["text"]}</div>',
                        unsafe_allow_html=True
                    )
                st.markdown("**Tip:** Read the cited page in your PDF for the full explanation and context.")
                assistant_text = "I found relevant passages in your textbook. Check the page references below."
                st.session_state.messages.append({
                    "role": "assistant", "content": assistant_text, "sources": results
                })
            else:
                assistant_text = "I couldn't find a close text match. Try using important words from the textbook or asking the question differently."
                st.markdown(assistant_text)
                st.session_state.messages.append({
                    "role": "assistant", "content": assistant_text
                })

    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.rerun()
