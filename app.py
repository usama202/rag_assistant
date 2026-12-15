
"""
PDF Question Answering System
-----------------------------
A Retrieval-Augmented Generation (RAG) application using:
- Streamlit: User interface
- pypdf: PDF text extraction
- Sentence Transformers: Text embeddings
- FAISS: Vector similarity search
- Groq: LLM-powered answer generation

Features:
1. Upload PDF documents.
2. Extract text page by page.
3. Split text into overlapping chunks.
4. Generate embeddings and build a FAISS index.
5. Retrieve the four most relevant chunks.
6. Generate answers strictly from retrieved content.
7. Display retrieved chunks with page references.
"""

import hashlib
import streamlit as st
import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq


# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF Question Answering Assistant")

st.markdown(
    """
    Upload a PDF document and ask questions about its content.

    Answers are generated using the uploaded document,
    with page references for verification.
    """
)


# ---------------------------------------------------------
# 2. CONFIGURATION
# ---------------------------------------------------------

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

TOP_K = 4

GROQ_MODEL = "llama-3.1-8b-instant"


# ---------------------------------------------------------
# 3. SECURE API KEY MANAGEMENT
# ---------------------------------------------------------

def get_groq_api_key():
    """
    Retrieve the Groq API key.

    Priority:
    1. Streamlit secrets
    2. User-provided sidebar input
    """

    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")

        if secret_key:
            return secret_key

    except Exception:
        pass

    return st.session_state.get("groq_api_key", "")


# ---------------------------------------------------------
# 4. LOAD EMBEDDING MODEL
# ---------------------------------------------------------

@st.cache_resource
def load_embedding_model():
    """
    Load and cache the Sentence Transformer model.

    The model is loaded only once per Streamlit process.
    """

    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )


# ---------------------------------------------------------
# 5. PDF TEXT EXTRACTION
# ---------------------------------------------------------

def extract_pdf_pages(pdf_bytes):
    """
    Extract text from each PDF page.

    Scanned pages and pages without extractable text
    are skipped safely.

    Returns:
        List of dictionaries containing page numbers
        and extracted text.
    """

    import io

    pages = []

    reader = PdfReader(io.BytesIO(pdf_bytes))

    for page_number, page in enumerate(reader.pages, start=1):

        try:
            page_text = page.extract_text()

            if not page_text or not page_text.strip():
                continue

            pages.append({
                "page": page_number,
                "text": page_text.strip()
            })

        except Exception:
            # Skip problematic pages without stopping processing.
            continue

    return pages


# ---------------------------------------------------------
# 6. TEXT CHUNKING
# ---------------------------------------------------------

def split_into_chunks(pages):
    """
    Split extracted PDF text into overlapping chunks.

    Each chunk starts with its PDF page reference.

    Chunk size: 800 characters
    Overlap: 100 characters

    Returns:
        List of text chunks.
    """

    chunks = []

    step = CHUNK_SIZE - CHUNK_OVERLAP

    for page in pages:

        page_number = page["page"]
        text = page["text"]

        # Split the text into overlapping sections.
        for start in range(0, len(text), step):

            chunk_text = text[start:start + CHUNK_SIZE]

            if not chunk_text.strip():
                continue

            chunk = f"[Page {page_number}]\n{chunk_text}"

            chunks.append(chunk)

            # Avoid creating a redundant final chunk.
            if start + CHUNK_SIZE >= len(text):
                break

    return chunks


# ---------------------------------------------------------
# 7. BUILD FAISS VECTOR INDEX
# ---------------------------------------------------------

@st.cache_resource(show_spinner=False)
def create_faiss_index(pdf_bytes, file_name):
    """
    Create and cache the FAISS index.

    The cache is keyed by PDF bytes and filename.

    Uploading another PDF creates a separate index.
    Repeated questions reuse the existing index.

    Returns:
        FAISS index
        Text chunks
        Embedding model
    """

    # Load cached embedding model.
    model = load_embedding_model()

    # Extract PDF content.
    pages = extract_pdf_pages(pdf_bytes)

    if not pages:
        raise ValueError(
            "No extractable text found in this PDF. "
            "The document may contain scanned images."
        )

    # Split text into chunks.
    chunks = split_into_chunks(pages)

    if not chunks:
        raise ValueError("No valid text chunks could be generated.")

    # Generate embeddings.
    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    # Create FAISS index using cosine similarity.
    # Normalized vectors + inner product = cosine similarity.
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index, chunks, model


# ---------------------------------------------------------
# 8. RETRIEVE RELEVANT DOCUMENT CHUNKS
# ---------------------------------------------------------

def retrieve_relevant_chunks(question, index, chunks, model):
    """
    Retrieve the four most relevant document chunks.

    Returns:
        List of retrieved text chunks.
    """

    # Convert user question into an embedding.
    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype=np.float32
    )

    # Search FAISS index.
    scores, indices = index.search(
        question_embedding,
        min(TOP_K, len(chunks))
    )

    retrieved_chunks = []

    for idx in indices[0]:

        if idx < 0:
            continue

        retrieved_chunks.append(chunks[idx])

    return retrieved_chunks


# ---------------------------------------------------------
# 9. GENERATE ANSWER USING GROQ
# ---------------------------------------------------------

def generate_answer(question, retrieved_chunks, chat_history, api_key):
    """
    Generate an answer using Groq.

    The system prompt restricts answers to retrieved
    document content.

    Chat history is provided for conversational context,
    but document facts must come from retrieved chunks.
    """

    client = Groq(api_key=api_key)

    context = "\n\n".join(retrieved_chunks)

    system_prompt = """
You are a document question-answering assistant.

STRICT RULES:

1. Answer using ONLY the information provided
   in the retrieved document context.

2. Do not use your external knowledge, assumptions,
   or information from previous conversations
   to introduce factual claims.

3. Cite the relevant page number using the exact
   format [Page X].

4. If the answer cannot be found in the retrieved
   context, respond exactly:

   "I could not find this information in the
   uploaded document."

5. If only part of the answer is available,
   clearly distinguish the available information
   from the missing information.

6. Never invent page references, figures, dates,
   names, or technical specifications.

7. Keep answers clear, structured, and concise.

8. Conversation history may help interpret
   follow-up questions, but it is NOT a factual
   source. Always verify answers against the
   retrieved document context.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Include previous conversation turns.
    for message in chat_history[-10:]:

        messages.append({
            "role": message["role"],
            "content": message["content"]
        })

    # Add current question and retrieved context.
    user_prompt = f"""
Retrieved document context:

{context}

User question:

{question}

Answer strictly according to the retrieved context.
Include page citations.
"""

    messages.append({
        "role": "user",
        "content": user_prompt
    })

    # Call Groq API.
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.1,
        max_tokens=1500
    )

    return response.choices[0].message.content


# ---------------------------------------------------------
# 10. SESSION STATE INITIALIZATION
# ---------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "groq_api_key" not in st.session_state:
    st.session_state.groq_api_key = ""


# ---------------------------------------------------------
# 11. SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.header("⚙️ Configuration")

    uploaded_file = st.file_uploader(
        "Upload your PDF document",
        type=["pdf"],
        help="Upload a PDF containing extractable text."
    )

    st.divider()

    st.subheader("Groq API Configuration")

    api_key = get_groq_api_key()

    if not api_key:

        entered_key = st.text_input(
            "Enter Groq API Key",
            type="password",
            help="Your API key is used to generate answers."
        )

        if entered_key:
            st.session_state.groq_api_key = entered_key
            api_key = entered_key

    else:
        st.success("Groq API key configured.")

    st.divider()

    if st.button("🗑️ Clear Chat History", use_container_width=True):

        st.session_state.messages = []

        st.rerun()

    st.caption(
        "Embedding Model: all-MiniLM-L6-v2"
    )

    st.caption(
        "Vector Database: FAISS"
    )

    st.caption(
        "LLM: Groq Llama 3.1 8B Instant"
    )


# ---------------------------------------------------------
# 12. DOCUMENT PROCESSING
# ---------------------------------------------------------

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    # Calculate a unique fingerprint for the uploaded file.
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Reset chat when a different document is uploaded.
    if st.session_state.get("current_pdf_hash") != file_hash:

        st.session_state.messages = []

        st.session_state.current_pdf_hash = file_hash

    try:

        with st.spinner("Processing PDF and building vector index..."):

            index, chunks, model = create_faiss_index(
                pdf_bytes,
                uploaded_file.name
            )

        st.success(
            f"Document ready! Indexed {len(chunks)} text chunks."
        )

        st.info(
            f"Currently loaded document: {uploaded_file.name}"
        )

        # -------------------------------------------------
        # 13. DISPLAY PREVIOUS CHAT MESSAGES
        # -------------------------------------------------

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                # Show retrieved chunks below assistant answers.
                if message["role"] == "assistant":

                    with st.expander(
                        "🔍 View Retrieved RAG Chunks"
                    ):

                        for i, chunk in enumerate(
                            message.get("retrieved_chunks", []),
                            start=1
                        ):

                            st.markdown(f"**Chunk {i}**")

                            st.code(
                                chunk,
                                language="text"
                            )

        # -------------------------------------------------
        # 14. CHAT INPUT
        # -------------------------------------------------

        question = st.chat_input(
            "Ask a question about your PDF..."
        )

        if question:

            # Check API key.
            if not api_key:

                st.error(
                    "Please configure your Groq API key in the sidebar."
                )

            else:

                # Display user question.
                with st.chat_message("user"):

                    st.markdown(question)

                st.session_state.messages.append({
                    "role": "user",
                    "content": question
                })

                # Retrieve relevant chunks.
                with st.spinner("Searching document..."):

                    retrieved_chunks = retrieve_relevant_chunks(
                        question,
                        index,
                        chunks,
                        model
                    )

                # Generate answer.
                try:

                    with st.spinner("Generating answer..."):

                        # Use previous conversation history.
                        chat_history = st.session_state.messages[:-1]

                        answer = generate_answer(
                            question,
                            retrieved_chunks,
                            chat_history,
                            api_key
                        )

                    # Display assistant response.
                    with st.chat_message("assistant"):

                        st.markdown(answer)

                        # Classroom teaching feature.
                        with st.expander(
                            "🔍 View Retrieved RAG Chunks"
                        ):

                            for i, chunk in enumerate(
                                retrieved_chunks,
                                start=1
                            ):

                                st.markdown(f"**Chunk {i}**")

                                st.code(
                                    chunk,
                                    language="text"
                                )

                    # Save assistant response and retrieved context.
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "retrieved_chunks": retrieved_chunks
                    })

                except Exception as e:

                    st.error(
                        f"An error occurred while generating the answer: {e}"
                    )

    except Exception as e:

        st.error(
            f"Unable to process the PDF: {e}"
        )

else:

    st.info(
        "👈 Upload a PDF document from the sidebar to get started."
    )

    st.markdown(
        """
        ### How it works

        1. Upload a PDF document.
        2. Extract text page by page.
        3. Generate overlapping text chunks.
        4. Convert chunks into vector embeddings.
        5. Retrieve the four most relevant chunks.
        6. Generate an answer using Groq.
        7. Inspect the retrieved chunks and verify citations.
        """
    )
