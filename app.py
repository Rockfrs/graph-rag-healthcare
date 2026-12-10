"""
GraphRAG Healthcare — Interactive Web Application
==================================================

A Streamlit-based web interface for Graph RAG (Retrieval-Augmented Generation)
in the healthcare and clinical trials domain.

Features:
- Multi-format file upload (PDF, TXT, images)
- Toggle between Vector-Only RAG and Graph RAG for comparison
- Two-column layout: Answer/Reasoning + Subgraph/Triples
- Interactive knowledge graph visualization
- Export graph statistics and Q&A comparison reports

Usage:
    streamlit run app.py
"""

import os
import sys
import streamlit as st
import tempfile
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from config import UI_CONFIG, CHUNK_CONFIG
from backend.document_processor import DocumentProcessor
from backend.llm_backend import LLMBackend, get_llm_backend, RuleBasedBackend
from backend.entity_extractor import EntityExtractor
from backend.vector_store import VectorStore
from backend.graph_store import GraphStore
from backend.hybrid_retriever import HybridRetriever
from backend.analytics import AnalyticsExporter

# ─────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title=UI_CONFIG["app_title"],
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────
# Session State Initialization
# ─────────────────────────────────────────────────────────
if "graph_store" not in st.session_state:
    st.session_state.graph_store = GraphStore()
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()
if "entity_extractor" not in st.session_state:
    st.session_state.entity_extractor = None
if "llm_backend" not in st.session_state:
    st.session_state.llm_backend = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "analytics" not in st.session_state:
    st.session_state.analytics = None
if "processed_docs" not in st.session_state:
    st.session_state.processed_docs = []
if "ingestion_complete" not in st.session_state:
    st.session_state.ingestion_complete = False
if "query_history" not in st.session_state:
    st.session_state.query_history = []

# ─────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stApp { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    h1 { color: #1a3c5e; border-bottom: 3px solid #007bff; padding-bottom: 10px; }
    h2 { color: #1a3c5e; margin-top: 20px; }
    h3 { color: #2c5282; }
    .sidebar .sidebar-content { background-color: #f0f4f8; }
    .metric-box {
        background: white; border-radius: 10px; padding: 15px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin: 10px 0;
    }
    .chunk-card {
        background: #f8f9fa; border-left: 4px solid #007bff;
        padding: 10px 15px; margin: 8px 0; border-radius: 4px;
        font-size: 13px; line-height: 1.5;
    }
    .triple-item {
        background: #e8f4fd; border-radius: 6px; padding: 8px 12px;
        margin: 5px 0; font-family: monospace; font-size: 13px;
    }
    .answer-box {
        background: white; border-radius: 10px; padding: 20px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        border: 1px solid #e0e0e0;
    }
    .reasoning-box {
        background: #f5f5f5; border-radius: 8px; padding: 15px;
        font-family: monospace; font-size: 12px; line-height: 1.6;
        max-height: 400px; overflow-y: auto;
    }
    .entity-tag {
        display: inline-block; background: #007bff; color: white;
        padding: 2px 8px; border-radius: 12px; font-size: 12px;
        margin: 2px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        padding: 0 20px;
        background: #e9ecef;
        border-radius: 5px 5px 0 0;
    }
    .stTabs [data-baseweb="tab"][data-selected="true"] {
        background: #007bff;
        color: white;
    }
    .config-badge {
        position: fixed; bottom: 10px; right: 10px;
        background: #28a745; color: white; padding: 5px 10px;
        border-radius: 15px; font-size: 12px; z-index: 999;
    }
    .sidebar-info {
        background: #e7f3ff; border-radius: 8px; padding: 10px; margin: 10px 0;
        font-size: 13px;
    }
    .highlight-box {
        background: #fff3cd; border-left: 4px solid #ffc107;
        padding: 10px 15px; border-radius: 4px; margin: 10px 0;
    }
    .success-box {
        background: #d4edda; border-left: 4px solid #28a745;
        padding: 10px 15px; border-radius: 4px; margin: 10px 0;
    }
    .error-box {
        background: #f8d7da; border-left: 4px solid #dc3545;
        padding: 10px 15px; border-radius: 4px; margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────

@st.cache_resource
def get_initialized_system():
    """Initialize and cache the system components."""
    llm_backend = get_llm_backend()
    entity_extractor = EntityExtractor(llm_backend=llm_backend)
    return llm_backend, entity_extractor


def display_triples(triples: list, max_count: int = 20):
    """Display a list of triples in a styled format."""
    if not triples:
        st.info("No triples retrieved.")
        return

    for i, t in enumerate(triples[:max_count], 1):
        st.markdown(
            f'<div class="triple-item">'
            f'<strong>{i}</strong>. '
            f'({t.get("subject_label", t.get("subject", ""))}) '
            f'<span class="entity-tag">{t.get("predicate", "")}</span> '
            f'({t.get("object_label", t.get("object", ""))}) '
            f'— confidence: {t.get("weight", 0):.2f}'
            f'</div>',
            unsafe_allow_html=True,
        )


def display_chunks(chunks: list, max_count: int = 10):
    """Display retrieved chunks in styled cards."""
    if not chunks:
        st.info("No chunks retrieved.")
        return

    for i, c in enumerate(chunks[:max_count], 1):
        score = c.get("score", 0)
        score_str = f" — similarity: {score:.4f}" if isinstance(score, float) else ""
        source = c.get("source_file", "unknown")
        st.markdown(
            f'<div class="chunk-card">'
            f'<strong>[{i}]</strong> {source}{score_str}<br/>'
            f'{c.get("text", "")}'
            f'</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────────────────

def main():
    # Header
    st.markdown(f"<h1>🏥 {UI_CONFIG['app_title']}</h1>")
    st.markdown(f"<p style='color: #666; font-size: 16px;'>{UI_CONFIG['app_subtitle']}</p>")

    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")

        # Backend status
        llm_backend, entity_extractor = get_initialized_system()

        backend = st.session_state.get("llm_backend") or llm_backend
        ext = st.session_state.get("entity_extractor") or entity_extractor

        if isinstance(backend, RuleBasedBackend):
            st.markdown(
                '<div class="sidebar-info">✅ Using <strong>Rule-Based Backend</strong> (local, no API needed)<br/>'
                'Entity extraction via medical dictionaries + NLTK patterns.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="sidebar-info">✅ Using <strong>{backend.name}</strong></div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # File upload
        st.markdown("## 📁 Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or image files",
            type=["pdf", "txt", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
            help="Supports long PDFs, short PDFs, plain text, and images (OCR via Tesseract)",
        )

        if uploaded_files:
            if st.button("🚀 Process & Index Documents", type="primary", use_container_width=True):
                process_uploaded_files(uploaded_files)

        st.markdown("---")

        # Quick actions
        st.markdown("## 🔧 Quick Actions")

        if st.session_state.processed_docs:
            if st.button("📥 Load Sample Dataset", use_container_width=True):
                load_sample_dataset()

            if st.button("📊 Export Graph Statistics", use_container_width=True):
                export_statistics()

            if st.button("📝 Export Q&A Report", use_container_width=True):
                export_qa_report()

            if st.button("🗑️ Clear All Data", use_container_width=True):
                clear_all_data()

        st.markdown("---")

        # Info
        st.markdown("## ℹ️ About")
        st.markdown(
            "This GraphRAG system extracts entities and relationships from healthcare "
            "documents to build a Knowledge Graph alongside a Vector Database, "
            "enabling multi-hop reasoning across disconnected documents."
        )

        if st.session_state.processed_docs:
            stats = st.session_state.graph_store.get_statistics()
            st.markdown(f"**Graph Stats:** {stats['node_count']} nodes, {stats['edge_count']} edges")

    # Main content
    if not st.session_state.processed_docs:
        show_welcome()
    else:
        show_query_interface()

    # Initialize system components after any file processing
    if st.session_state.llm_backend is None:
        st.session_state.llm_backend = backend
    if st.session_state.entity_extractor is None:
        st.session_state.entity_extractor = ext
        st.session_state.retriever = HybridRetriever(
            vector_store=st.session_state.vector_store,
            graph_store=st.session_state.graph_store,
            entity_extractor=ext,
            llm_backend=backend,
        )
        st.session_state.analytics = AnalyticsExporter(
            graph_store=st.session_state.graph_store,
            vector_store=st.session_state.vector_store,
        )


# ─────────────────────────────────────────────────────────
# UI Components
# ─────────────────────────────────────────────────────────

def show_welcome():
    """Show the welcome screen when no documents are loaded."""
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        <div class="success-box">
        <h2 style="margin-top: 0;">Welcome to GraphRAG Healthcare</h2>
        <p>This system enables multi-hop reasoning over healthcare and clinical trial documents.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🎯 What can you do?")
        st.markdown("""
        1. **Upload documents** (PDF, TXT, images) using the sidebar
        2. **Toggle between Vector-Only RAG and Graph RAG** to compare results
        3. **Ask multi-hop questions** that require connecting facts across documents
        4. **Visualize the knowledge graph** with interactive traversal paths
        5. **Export analytics** and Q&A comparison reports
        """)

        st.markdown("### 📂 Supported Document Types")
        st.markdown("""
        - **Long PDFs**: Clinical trial reports, full research papers
        - **Short PDFs**: Fact sheets, executive briefs
        - **Text files**: News snippets, transcripts
        - **Images**: Scanned documents, diagrams, charts (via OCR)
        """)

        st.markdown("### 💡 Example Questions")
        examples = [
            "What drugs interact with warfarin?",
            "What are the side effects of aspirin?",
            "Which genes are associated with breast cancer?",
            "What is the relationship between BRCA1 and breast cancer?",
            "What diseases does metformin treat?",
            "How does aspirin metabolism interact with other drugs?",
        ]
        for ex in examples:
            st.markdown(f"- *{ex}*")

    with col2:
        st.markdown("""
        <div class="metric-box">
        <h3>🔧 Current Configuration</h3>
        <p><strong>LLM Backend:</strong> Rule-Based (local)</p>
        <p><strong>Vector DB:</strong> FAISS + TF-IDF</p>
        <p><strong>Graph DB:</strong> NetworkX (DiGraph)</p>
        <p><strong>Chunk Size:</strong> 512 tokens (PDF) / 350 tokens (TXT)</p>
        <p><strong>Entity Types:</strong> DRUG, DISEASE, GENE, PROTEIN, SYMPTOM, ...</p>
        <p><strong>Relation Types:</strong> TREATS, CAUSES, INTERACTS_WITH, ASSOCIATED_WITH, ...</p>
        </div>
        """, unsafe_allow_html=True)

        st.image("https://www.freepnglogos.com/uploads/medical-logo-design-png/healthcare-logo-design-png-16.png",
                 caption="GraphRAG Architecture", use_container_width=True)


def show_query_interface():
    """Show the main query interface with two-column layout."""
    st.markdown("<h2>🔍 Query the Knowledge Graph</h2>", unsafe_allow_html=True)

    # Retrieval mode toggle
    col1, col2 = st.columns([3, 1])
    with col1:
        mode = st.radio(
            "Retrieval Mode",
            options=["graph_rag", "vector_only", "compare"],
            format_func={"graph_rag": "📊 Graph RAG (Multi-hop)", "vector_only": "📄 Vector-Only RAG", "compare": "⚖️ Compare Both"},
            horizontal=True,
        )
    with col2:
        top_k = st.slider("Results", 5, 20, 10)

    # Query input
    query = st.text_input(
        "Enter your question:",
        placeholder="E.g., What are the side effects of drugs that interact with aspirin?",
        help="Ask a question about drugs, diseases, genes, or clinical relationships",
    )

    # Query examples
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("💊 Drug Interaction", use_container_width=True):
            query = "What drugs interact with warfarin?"
    with col2:
        if st.button("🧬 Gene-Disease", use_container_width=True):
            query = "What genes are associated with breast cancer?"
    with col3:
        if st.button("⚠️ Side Effects", use_container_width=True):
            query = "What are the side effects of aspirin?"

    if st.button("🔍 Search", type="primary"):
        if query.strip():
            execute_query(query, mode, top_k)
        else:
            st.warning("Please enter a question.")

    # Show graph visualization tab
    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["📊 Knowledge Graph", "📋 Entity List", "📈 Analytics"])

    with tab1:
        show_graph_visualization()

    with tab2:
        show_entity_list()

    with tab3:
        show_analytics()


def execute_query(query: str, mode: str, top_k: int):
    """Execute a query and display results."""
    retriever = st.session_state.retriever

    # Save to history
    st.session_state.query_history.append({
        "query": query,
        "timestamp": datetime.now().isoformat(),
        "mode": mode,
    })

    if mode == "vector_only":
        st.markdown("### 📄 Vector-Only RAG Results")
        with st.spinner("Searching vector database..."):
            result = retriever.retrieve(query, mode="vector", top_k=top_k)
        display_vector_result(result)

    elif mode == "graph_rag":
        st.markdown("### 📊 Graph RAG Results (Multi-hop)")
        with st.spinner("Traversing knowledge graph..."):
            result = retriever.retrieve(query, mode="graph", top_k=top_k)
        display_graph_result(result)

    elif mode == "compare":
        st.markdown("### ⚖️ Side-by-Side Comparison")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 📄 Vector-Only RAG")
            with st.spinner("Searching vector database..."):
                vector_result = retriever.retrieve(query, mode="vector", top_k=top_k)
            display_vector_result(vector_result, compact=True)

        with col2:
            st.markdown("#### 📊 Graph RAG")
            with st.spinner("Traversing knowledge graph..."):
                graph_result = retriever.retrieve(query, mode="graph", top_k=top_k)
            display_graph_result(graph_result, compact=True)


def display_vector_result(result, compact=False):
    """Display vector-only RAG results."""
    if compact:
        st.markdown(f"**Confidence:** {result.confidence:.4f}")
        st.markdown(f"**Chunks:** {len(result.retrieved_chunks)}")
    else:
        st.markdown("#### Synthesized Answer")
        st.markdown(f'<div class="answer-box">{result.answer}</div>', unsafe_allow_html=True)

    st.markdown("#### Reasoning Path")
    st.markdown(f'<div class="reasoning-box">{result.reasoning_path}</div>', unsafe_allow_html=True)

    st.markdown("#### Retrieved Chunks")
    display_chunks(result.retrieved_chunks, max_count=5)


def display_graph_result(result, compact=False):
    """Display graph RAG results."""
    if compact:
        st.markdown(f"**Confidence:** {result.confidence:.4f}")
        st.markdown(f"**Triples:** {len(result.retrieved_triples)}")
        st.markdown(f"**Paths:** {result.metadata.get('num_paths', 0)}")
    else:
        st.markdown("#### Synthesized Answer")
        st.markdown(f'<div class="answer-box">{result.answer}</div>', unsafe_allow_html=True)

    st.markdown("#### Reasoning Path")
    st.markdown(f'<div class="reasoning-box">{result.reasoning_path}</div>', unsafe_allow_html=True)

    st.markdown("#### Retrieved Triples")
    display_triples(result.retrieved_triples, max_count=10)

    # Highlight path in graph
    if result.retrieved_triples:
        highlight_nodes = []
        for t in result.retrieved_triples:
            highlight_nodes.append(t.get("subject", ""))
            highlight_nodes.append(t.get("object", ""))
        st.session_state["graph_highlight"] = list(set(highlight_nodes))


def show_graph_visualization():
    """Display interactive graph visualization."""
    graph_store = st.session_state.graph_store

    if graph_store.graph.number_of_nodes() == 0:
        st.info("No graph data available. Upload documents to build the knowledge graph.")
        return

    highlight_nodes = st.session_state.get("graph_highlight", [])

    try:
        html_content = graph_store.to_html(highlight_nodes=highlight_nodes, max_nodes=200)
        st.components.v1.html(html_content, height=500, scrolling=True)
    except Exception as e:
        st.error(f"Error rendering graph: {e}")
        # Fallback: show as text
        st.markdown("### Graph Summary")
        stats = graph_store.get_statistics()
        st.json(stats)


def show_entity_list():
    """Display the list of extracted entities."""
    graph_store = st.session_state.graph_store

    if graph_store.graph.number_of_nodes() == 0:
        st.info("No entities available. Upload and process documents first.")
        return

    stats = graph_store.get_statistics()

    # Entity type colors
    entity_colors = {
        "DRUG": "#FF6B6B", "DISEASE": "#4ECDC4", "GENE": "#45B7D1",
        "PROTEIN": "#96CEB4", "SYMPTOM": "#FFEAA7", "SIDE_EFFECT": "#FF9AA2",
        "CLINICAL_TRIAL": "#C7CEEA", "PATHWAY": "#B5EAD7", "ORGAN": "#C7B2EB",
        "TEST": "#A0C4FF", "MECHANISM": "#FFADB0", "UNKNOWN": "#999",
    }

    # Show entity type distribution
    st.markdown("### Entity Type Distribution")
    type_counts = stats.get("node_type_distribution", {})
    if type_counts:
        col1, col2 = st.columns([1, 2])
        with col1:
            for etype, count in sorted(type_counts.items(), key=lambda x: -x[1]):
                color = entity_colors.get(etype, "#6c757d")
                st.markdown(f'<span class="entity-tag" style="background: {color}">{etype}: {count}</span>',
                           unsafe_allow_html=True)

    # Top central entities
    st.markdown("### Top Central Entities")
    top_entities = graph_store.get_top_entities(20, by="betweenness")
    for e in top_entities:
        st.markdown(
            f'<div class="triple-item">'
            f'[{e["type"]}] <strong>{e["label"]}</strong> '
            f'(id: {e["id"]}, score: {e["score"]:.4f})'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Show relation distribution
    st.markdown("### Relation Type Distribution")
    rel_counts = stats.get("relation_type_distribution", {})
    if rel_counts:
        for rel, count in sorted(rel_counts.items(), key=lambda x: -x[1]):
            st.markdown(f"- **{rel}**: {count}")


def show_analytics():
    """Display analytics and statistics."""
    graph_store = st.session_state.graph_store
    vector_store = st.session_state.vector_store

    stats = graph_store.get_statistics()
    vstats = vector_store.get_stats()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Nodes", stats["node_count"])
    with col2:
        st.metric("Edges", stats["edge_count"])
    with col3:
        st.metric("Density", f"{stats['density']:.4f}")
    with col4:
        st.metric("Vectors", vstats["total_vectors"])

    st.markdown("---")

    # Entity importance
    st.markdown("### Entity Importance (By Betweenness Centrality)")
    top_entities = graph_store.get_top_entities(15, by="betweenness")
    if top_entities:
        for e in top_entities:
            bar_length = int(e["score"] * 100)
            st.markdown(
                f'<div class="triple-item">'
                f'<strong>{e["label"]}</strong> [{e["type"]}] '
                f'<div style="background: #e9ecef; height: 6px; border-radius: 3px; margin-top: 4px;">'
                f'<div style="background: #007bff; height: 100%; width: {bar_length}%; border-radius: 3px;"></div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Query history
    if st.session_state.query_history:
        st.markdown("### Query History")
        for q in reversed(st.session_state.query_history[-10:]):
            st.markdown(
                f'<small>{q["timestamp"][:19]} — {q["mode"]} — {q["query"]}</small>',
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────
# Data Processing Functions
# ─────────────────────────────────────────────────────────

def process_uploaded_files(uploaded_files):
    """Process uploaded files and build the knowledge graph."""
    st.sidebar.info(f"Processing {len(uploaded_files)} file(s)...")

    with st.spinner("Building Knowledge Graph..."):
        # Ensure system is initialized
        if st.session_state.llm_backend is None:
            backend, ext = get_initialized_system()
            st.session_state.llm_backend = backend
            st.session_state.entity_extractor = ext

        llm_backend = st.session_state.llm_backend
        entity_extractor = st.session_state.entity_extractor

        # Save files to temp directory and process
        temp_dir = Path(tempfile.mkdtemp())
        doc_processor = DocumentProcessor()

        processed_docs = []
        all_entities = []
        all_triples = []

        for i, uploaded_file in enumerate(uploaded_files):
            st.sidebar.caption(f"Processing {i+1}/{len(uploaded_files)}: {uploaded_file.name[:30]}...")

            # Save uploaded file
            file_path = temp_dir / uploaded_file.name
            file_path.write_bytes(uploaded_file.read())

            # Process document
            try:
                doc = doc_processor.process_file(str(file_path), uploaded_file.name)
                processed_docs.append(doc)

                # Extract entities and triples
                for chunk in doc.chunks:
                    entities = entity_extractor.extract_entities(chunk.text, chunk.chunk_id)
                    all_entities.extend(entities)

                    triples = entity_extractor.extract_triples(chunk.text, entities, chunk.chunk_id)
                    all_triples.extend(triples)

                    # Add to vector store
                    st.session_state.vector_store.add_chunks([chunk])

                    # Add to graph store
                    for entity in entities:
                        st.session_state.graph_store.add_entity(
                            entity_id=entity.id,
                            label=entity.label,
                            entity_type=entity.type,
                            metadata={
                                "source_chunks": chunk.chunk_id,
                                "confidence": float(entity.confidence),
                            }
                        )

                    for triple in triples:
                        st.session_state.graph_store.add_triple(
                            subject=triple.subject,
                            predicate=triple.predicate,
                            object_entity=triple.object,
                            source_chunk=triple.source_chunk,
                            confidence=triple.confidence,
                            evidence=triple.evidence,
                        )

            except Exception as e:
                st.sidebar.error(f"Error processing {uploaded_file.name}: {e}")

        # Update session state
        st.session_state.processed_docs.extend(processed_docs)
        st.session_state.ingestion_complete = True

        # Re-initialize retriever and analytics
        st.session_state.retriever = HybridRetriever(
            vector_store=st.session_state.vector_store,
            graph_store=st.session_state.graph_store,
            entity_extractor=entity_extractor,
            llm_backend=llm_backend,
        )
        st.session_state.analytics = AnalyticsExporter(
            graph_store=st.session_state.graph_store,
            vector_store=st.session_state.vector_store,
        )

        # Show success
        n_stats = st.session_state.graph_store.get_statistics()
        st.sidebar.success(
            f"✅ Done! {n_stats['node_count']} nodes, {n_stats['edge_count']} edges"
        )


def load_sample_dataset():
    """Load the pre-curated sample dataset."""
    curator_dir = PROJECT_ROOT / "scripts"
    curator_script = curator_dir / "curate_dataset.py"

    with st.spinner("Loading sample healthcare dataset..."):
        # Import and run the dataset curator
        sys.path.insert(0, str(curator_dir))
        try:
            import curate_dataset
            docs = curate_dataset.create_and_process_dataset(
                output_dir=str(PROJECT_ROOT / "data" / "curated"),
                process=True,
            )

            # Process the generated documents
            for doc in docs:
                st.session_state.processed_docs.append(doc)

                for chunk in doc.chunks:
                    entities = st.session_state.entity_extractor.extract_entities(
                        chunk.text, chunk.chunk_id
                    )
                    triples = st.session_state.entity_extractor.extract_triples(
                        chunk.text, entities, chunk.chunk_id
                    )

                    st.session_state.vector_store.add_chunks([chunk])

                    for entity in entities:
                        st.session_state.graph_store.add_entity(
                            entity_id=entity.id,
                            label=entity.label,
                            entity_type=entity.type,
                            metadata={"source_chunks": chunk.chunk_id},
                        )

                    for triple in triples:
                        st.session_state.graph_store.add_triple(
                            subject=triple.subject,
                            predicate=triple.predicate,
                            object_entity=triple.object,
                            source_chunk=triple.source_chunk,
                            confidence=triple.confidence,
                            evidence=triple.evidence,
                        )

            # Re-init retriever
            st.session_state.retriever = HybridRetriever(
                vector_store=st.session_state.vector_store,
                graph_store=st.session_state.graph_store,
                entity_extractor=st.session_state.entity_extractor,
                llm_backend=st.session_state.llm_backend,
            )
            st.session_state.analytics = AnalyticsExporter(
                graph_store=st.session_state.graph_store,
                vector_store=st.session_state.vector_store,
            )

            n_stats = st.session_state.graph_store.get_statistics()
            st.success(f"✅ Sample dataset loaded: {n_stats['node_count']} nodes, {n_stats['edge_count']} edges")

        except Exception as e:
            st.error(f"Error loading sample dataset: {e}")
            import traceback
            st.exception(traceback.format_exc())


def export_statistics():
    """Export graph statistics."""
    if st.session_state.analytics is None:
        st.warning("No analytics available. Process some documents first.")
        return

    # Generate stats in all formats
    json_stats = st.session_state.analytics.export_graph_statistics(format="json")
    txt_stats = st.session_state.analytics.export_graph_statistics(format="txt")
    csv_stats = st.session_state.analytics.export_graph_statistics(format="csv")

    # Provide as download links
    st.download_button(
        label="📥 Download Graph Statistics (JSON)",
        data=json_stats,
        file_name=f"graph_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
        use_container_width=True,
    )
    st.download_button(
        label="📥 Download Graph Statistics (CSV)",
        data=csv_stats,
        file_name=f"graph_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.download_button(
        label="📥 Download Graph Statistics (TXT)",
        data=txt_stats,
        file_name=f"graph_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        mime="text/plain",
        use_container_width=True,
    )


def export_qa_report():
    """Export Q&A comparison report (if there are query results)."""
    if not st.session_state.query_history:
        st.warning("No queries have been executed yet.")
        return

    if st.session_state.analytics is None:
        st.warning("No analytics available.")
        return

    # Create a summary report from query history
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("Q&A HISTORY REPORT")
    report_lines.append(f"Generated: {datetime.now().isoformat()}")
    report_lines.append("=" * 70)
    report_lines.append("")

    for q in st.session_state.query_history:
        report_lines.append(f"Query: {q['query']}")
        report_lines.append(f"Mode: {q['mode']}")
        report_lines.append(f"Timestamp: {q['timestamp']}")
        report_lines.append("")

    report = "\n".join(report_lines)

    st.download_button(
        label="📥 Download Q&A Report",
        data=report,
        file_name=f"qa_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        mime="text/plain",
        use_container_width=True,
    )


def clear_all_data():
    """Clear all stored data."""
    st.session_state.graph_store.clear()
    st.session_state.vector_store.clear()
    st.session_state.processed_docs = []
    st.session_state.ingestion_complete = False
    st.session_state.query_history = []
    st.session_state.graph_highlight = []
    st.success("All data cleared.")


def st_sidebar_progress(total):
    """Create a progress bar in the sidebar."""
    return st.sidebar.progress(0)


# ─────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
