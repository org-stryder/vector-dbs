from collections import Counter
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from chroma_store import ChromaVectorStore


def _build_dataframe(records: Dict[str, Any]) -> pd.DataFrame:
    ids = records.get("ids", [])
    documents = records.get("documents", [])
    metadatas = records.get("metadatas", [])

    rows: List[Dict[str, Any]] = []
    for index, document_id in enumerate(ids):
        document = documents[index] if index < len(documents) else ""
        metadata = metadatas[index] if index < len(metadatas) else {}
        rows.append(
            {
                "id": document_id,
                "document": document,
                "length": len(document),
                "word_count": len(document.split()),
                "metadata": metadata,
            }
        )

    return pd.DataFrame(rows)


def render_store_visualization(store: ChromaVectorStore) -> None:
    st.subheader("Collection visualization")

    records = store.list_documents()
    data_frame = _build_dataframe(records)

    if data_frame.empty:
        st.info("No stored documents yet. Add a few documents to see the visualization.")
        return

    left_column, right_column, third_column = st.columns(3)
    left_column.metric("Documents", len(data_frame))
    right_column.metric("Average length", f"{data_frame['length'].mean():.1f} chars")
    third_column.metric("Average words", f"{data_frame['word_count'].mean():.1f}")

    st.write("Document length distribution")
    length_buckets = pd.cut(
        data_frame["length"],
        bins=min(6, max(2, len(data_frame))),
        include_lowest=True,
    )
    bucket_counts = (
        length_buckets.astype(str)
        .value_counts()
        .sort_index()
        .reset_index()
    )
    bucket_counts.columns = ["length_bucket", "count"]
    st.bar_chart(bucket_counts.set_index("length_bucket")["count"])

    st.write("Stored documents")
    preview_frame = data_frame.copy()
    preview_frame["document"] = preview_frame["document"].apply(lambda value: value[:120] + ("..." if len(value) > 120 else ""))
    st.dataframe(preview_frame, use_container_width=True, hide_index=True)

    st.write("Document preview")
    for _, row in data_frame.head(5).iterrows():
        with st.expander(f"{row['id']} • {row['word_count']} words", expanded=False):
            st.write(row["document"])
            st.json(row["metadata"] if isinstance(row["metadata"], dict) else {})


def render_enhanced_content_dashboard(store: ChromaVectorStore) -> None:
    st.subheader("Enhanced Content Dashboard")
    
    records = store.list_documents()
    data_frame = _build_dataframe(records)
    
    if data_frame.empty:
        st.info("No stored documents yet. Add documents to see the enhanced dashboard.")
        return
    
    # Word count distribution
    col1, col2 = st.columns(2)
    with col1:
        st.write("Word count distribution")
        word_count_buckets = pd.cut(
            data_frame["word_count"],
            bins=min(6, max(2, len(data_frame))),
            include_lowest=True,
        )
        word_bucket_counts = (
            word_count_buckets.astype(str)
            .value_counts()
            .sort_index()
            .reset_index()
        )
        word_bucket_counts.columns = ["word_bucket", "count"]
        st.bar_chart(word_bucket_counts.set_index("word_bucket")["count"])
    
    with col2:
        st.write("Document length vs word count")
        st.scatter_chart(data_frame[["length", "word_count"]].rename(columns={"length": "Length (chars)", "word_count": "Word count"}))
    
    # Metadata breakdown
    st.write("Metadata breakdown")
    metadata_flat = []
    for _, row in data_frame.iterrows():
        if isinstance(row["metadata"], dict):
            for key, value in row["metadata"].items():
                metadata_flat.append({"key": key, "value": str(value)})
    
    if metadata_flat:
        metadata_df = pd.DataFrame(metadata_flat)
        for key in metadata_df["key"].unique():
            key_data = metadata_df[metadata_df["key"] == key]["value"].value_counts()
            st.write(f"**{key}**")
            st.bar_chart(key_data)


def render_search_analytics_dashboard(store: ChromaVectorStore) -> None:
    st.subheader("Search Analytics Dashboard")
    
    if not store.query_log:
        st.info("No searches performed yet. Run some queries to see analytics.")
        return
    
    query_df = pd.DataFrame(store.query_log)
    
    # Query metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Total searches", len(query_df))
    col2.metric("Avg results per query", f"{query_df['results_count'].mean():.1f}")
    col3.metric("Top K setting", query_df['top_k'].mode()[0] if not query_df['top_k'].empty else 0)
    
    # Distance score distribution
    st.write("Distance score distribution")
    all_distances = []
    for distances in query_df["distances"]:
        all_distances.extend(distances)
    
    if all_distances:
        distance_df = pd.DataFrame({"distance": all_distances})
        distance_buckets = pd.cut(distance_df["distance"], bins=10, include_lowest=True)
        distance_counts = distance_buckets.astype(str).value_counts().sort_index()
        st.bar_chart(distance_counts)
    
    # Query history
    st.write("Recent queries")
    recent_queries = query_df.tail(10)[["timestamp", "query", "results_count"]]
    recent_queries["timestamp"] = pd.to_datetime(recent_queries["timestamp"]).dt.strftime("%H:%M:%S")
    st.dataframe(recent_queries, use_container_width=True, hide_index=True)


def render_document_type_dashboard(store: ChromaVectorStore) -> None:
    st.subheader("Document Type Dashboard")
    
    records = store.list_documents()
    data_frame = _build_dataframe(records)
    
    if data_frame.empty:
        st.info("No stored documents yet. Add documents to see type breakdown.")
        return
    
    # Extract metadata types
    sources = []
    doc_types = []
    
    for _, row in data_frame.iterrows():
        metadata = row["metadata"] if isinstance(row["metadata"], dict) else {}
        sources.append(metadata.get("source", "unknown"))
        doc_types.append(metadata.get("type", "unknown"))
    
    # Source breakdown
    col1, col2 = st.columns(2)
    with col1:
        st.write("Document sources")
        source_counts = pd.Series(sources).value_counts()
        if not source_counts.empty:
            st.bar_chart(source_counts)
        else:
            st.write("No source metadata available")
    
    with col2:
        st.write("Document types")
        type_counts = pd.Series(doc_types).value_counts()
        if not type_counts.empty:
            st.bar_chart(type_counts)
        else:
            st.write("No type metadata available")
    
    # Combined view
    st.write("Source vs Type breakdown")
    if sources and doc_types:
        combined_df = pd.DataFrame({"source": sources, "type": doc_types})
        crosstab = pd.crosstab(combined_df["source"], combined_df["type"])
        st.dataframe(crosstab, use_container_width=True)