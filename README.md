# Medical Diagnosis Chatbot | Graduation Project

An educational LLM chatbot prototype that retrieves information from medical PDF documents and presents answers through a Streamlit interface.

## Watch the demonstration

[Watch the 46-second graduation project demo](https://github.com/MostafaxSherif/chatbot_for_medical_diagnosis/blob/master/Video%20Project.mp4). The recording shows the local Streamlit interface accepting questions, displaying generated responses and showing PDF source excerpts. This is a recorded prototype demonstration, rather than a hosted application.

## How it works

1. `Index_VDB.py` loads PDFs from `Docs/` and splits them into text chunks.
2. Hugging Face `all-mpnet-base-v2` embeddings are persisted to Chroma under `VDB/medicalDocs/`.
3. `app.py` loads a local LLaMA 2 7B Chat model with CTransformers.
4. A LangChain RetrievalQA chain retrieves document context, generates an answer and displays retrieved source material.

## Stack

Python, Streamlit, LangChain, Chroma, Hugging Face embeddings, CTransformers and a local LLaMA model.

## Local setup prerequisites

- A Python virtual environment compatible with the repository's legacy LangChain imports.
- The dependencies in `requirements.txt`, plus compatible `chromadb`, `sentence-transformers` and `ctransformers` packages imported by the source but absent from that file.
- A lawfully obtained model file matching the configured `llama-2-7b-chat.ggmlv3.q2_K.bin` path, or an intentional source change to a compatible model.
- PDFs for indexing and a compatible vector-store directory.

The manifest is unpinned and incomplete, so a fresh install of current package versions is not a verified working environment. Establish a compatible environment before running these entry points:

```bash
python Index_VDB.py
streamlit run app.py
```

Indexing writes a local vector store. Running the UI loads the local model and embedding model; the required model binary is not present in the repository root.

## Source map

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit interface, model loading and retrieval chain |
| `Index_VDB.py` | PDF ingestion and vector-store creation |
| `Docs/` | Source document directory |
| `VDB/` | Existing vector-store assets |
| `requirements.txt` | Original dependency list |

## Project scope

This is a graduation prototype, not a clinically validated diagnostic system. Generated answers and retrieved documents require independent review. Model and document licenses remain applicable. No automated test suite is configured in the root.
