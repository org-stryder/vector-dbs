# Chroma DB Vector Store App

This is a small Streamlit application for storing text embeddings in ChromaDB and running semantic search over them.

## Files

- `app.py` - Streamlit user interface
- `config.py` - application constants
- `embeddings.py` - embedding generation helpers
- `chroma_store.py` - ChromaDB persistence and query logic
- `requirements.txt` - Python dependencies

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Run

Start the Streamlit application:

```bash
./.venv/bin/streamlit run app.py
```

If Streamlit does not open automatically, use the local URL printed in the terminal.

This project also includes a Streamlit config file that disables the file watcher to avoid optional dependency issues during startup.
