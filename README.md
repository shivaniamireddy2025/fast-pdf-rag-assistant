# Fast PDF RAG Assistant

An AI-powered PDF question-answering application based on Retrieval-Augmented Generation (RAG).

## Features

- PDF uploading and text extraction
- Automatic text chunking
- Vector embedding generation
- Semantic similarity search
- AI-powered contextual answers
- Response time measurement
- Retrieved context visualization

## Technologies Used

- Python
- Streamlit
- PyMuPDF
- Sentence Transformers
- Google Gemini AI

## Installation

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

## How to Use

1. Launch the application.
2. Enter a valid Gemini API key.
3. Upload a PDF document.
4. Enter a question related to the document.
5. Click Generate Answer.
6. View the generated answer and retrieved context.

## Architecture

PDF Upload → Text Extraction → Text Chunking → Vector Embeddings → Similarity Search → Gemini AI → Answer Generation

## Author

Shivani Amireddy
