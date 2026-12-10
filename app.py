
import streamlit as st
import time
import fitz
from google import genai
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Fast PDF RAG Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("Fast PDF RAG Assistant")

api_key = st.sidebar.text_input(
    "Enter Gemini API Key",
    type="password"
)

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data
def extract_text(pdf_bytes):
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc)


@st.cache_data
def create_embeddings(chunks):
    model = load_model()
    return model.encode(chunks)


uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    text = extract_text(uploaded_file.getvalue())

    if not text.strip():
        st.warning("No readable text found in the PDF.")
        st.stop()

    st.success("PDF uploaded successfully!")

    chunks = [
        text[i:i + 1000]
        for i in range(0, len(text), 800)
    ]

    with st.spinner("Processing PDF..."):
        model = load_model()
        embeddings = create_embeddings(chunks)

    st.success("PDF processing completed!")

    question = st.text_input(
        "Ask a question about the PDF"
    )

    if st.button("Generate Answer"):

        if not api_key:
            st.warning("Please enter your Gemini API key.")

        elif not question.strip():
            st.warning("Please enter a question.")

        else:
            try:
                start_time = time.time()

                with st.spinner("Generating answer..."):

                    question_embedding = model.encode(question)

                    scores = model.similarity(
                        question_embedding,
                        embeddings
                    )[0]

                    indices = scores.argsort(
                        descending=True
                    )[:3]

                    context = "\n\n".join(
                        chunks[int(i)] for i in indices
                    )

                    client = genai.Client(api_key=api_key)

                    prompt = f"""
                    Answer the question using only the
                    provided PDF context.

                    If the answer is not available in
                    the context, say so clearly.

                    Context:
                    {context}

                    Question:
                    {question}
                    """

                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt
                    )

                    st.subheader("Answer")
                    st.write(response.text)

                    end_time = time.time()

                    st.caption(
                        f"Response time: "
                        f"{end_time - start_time:.2f} seconds"
                    )

                    with st.expander("Retrieved Context"):
                        st.write(context)

            except Exception as e:
                st.error(f"Error: {e}")
