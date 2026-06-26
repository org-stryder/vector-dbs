import streamlit as st

from chroma_store import ChromaVectorStore
from config import (
    APP_SUBTITLE,
    APP_TITLE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_TOP_K,
)
from file_parser import extract_text_from_file
from viz import (
    render_document_type_dashboard,
    render_enhanced_content_dashboard,
    render_search_analytics_dashboard,
    render_store_visualization,
)


st.set_page_config(page_title=APP_TITLE, page_icon="🧠", layout="wide")


@st.cache_resource
def get_store() -> ChromaVectorStore:
    return ChromaVectorStore()


def parse_text_block(text_block: str):
    items = [item.strip() for item in text_block.splitlines()]
    return [item for item in items if item]


st.title(APP_TITLE)
st.caption(APP_SUBTITLE)

store = get_store()

with st.sidebar:
    st.header("Settings")
    embedding_model = st.text_input("Embedding model", value=DEFAULT_EMBEDDING_MODEL)
    top_k = st.slider("Top K results", min_value=1, max_value=20, value=DEFAULT_TOP_K)
    st.write(f"Stored vectors: {store.count()}")
    if st.button("Reset collection", type="secondary"):
        store.reset()
        st.success("Collection cleared.")
        st.rerun()

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["Main", "Enhanced Content", "Search Analytics", "Document Types"])

with tab1:
    left, right = st.columns(2)

    with left:
        st.subheader("Add documents")
        
        # File upload section
        st.write("Upload files (PDF, DOCX, TXT) to extract and store text.")
        uploaded_files = st.file_uploader(
            "Upload files",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )
        
        if st.button("Process uploaded files", type="primary"):
            if uploaded_files:
                documents = []
                metadatas = []
                for uploaded_file in uploaded_files:
                    text = extract_text_from_file(uploaded_file.getvalue(), uploaded_file.name)
                    if text:
                        documents.append(text)
                        metadatas.append({"source": uploaded_file.name, "type": "file"})
                
                if documents:
                    ids = store.add_texts(documents, metadatas=metadatas, model_name=embedding_model)
                    st.success(f"Stored {len(ids)} document(s) from {len(uploaded_files)} file(s).")
                else:
                    st.warning("No text could be extracted from the uploaded files.")
            else:
                st.warning("Please upload at least one file.")
        
        st.divider()
        
        # Manual text entry section
        st.write("Or enter one document per line. Each line is embedded and stored in Chroma.")
        document_block = st.text_area(
            "Documents",
            height=150,
            placeholder="Example:\nMachine learning improves search relevance.\nVector databases store embeddings efficiently.",
        )
        if st.button("Store documents", type="primary"):
            documents = parse_text_block(document_block)
            if not documents:
                st.warning("Add at least one non-empty line.")
            else:
                ids = store.add_texts(documents, model_name=embedding_model)
                st.success(f"Stored {len(ids)} document(s).")

    with right:
        st.subheader("Semantic search")
        query_text = st.text_area(
            "Query",
            height=120,
            placeholder="Example: How do I store embeddings for search?",
        )
        if st.button("Search", type="primary"):
            if not query_text.strip():
                st.warning("Enter a query first.")
            else:
                results = store.query(query_text, top_k=top_k, model_name=embedding_model)
                documents = results.get("documents", [[]])[0]
                metadatas = results.get("metadatas", [[]])[0]
                distances = results.get("distances", [[]])[0]

                if not documents:
                    st.info("No matches found yet.")
                else:
                    for index, document in enumerate(documents, start=1):
                        metadata = metadatas[index - 1] if index - 1 < len(metadatas) else {}
                        distance = distances[index - 1] if index - 1 < len(distances) else None
                        with st.expander(f"Result {index}", expanded=index == 1):
                            st.write(document)
                            st.json(metadata)
                            if distance is not None:
                                st.write(f"Distance: {distance:.4f}")

    st.divider()
    st.subheader("Stored collection status")
    st.write(f"Collection name: {store.collection.name}")
    st.write(f"Document count: {store.count()}")
    render_store_visualization(store)

with tab2:
    render_enhanced_content_dashboard(store)

with tab3:
    render_search_analytics_dashboard(store)

with tab4:
    render_document_type_dashboard(store)
