# GraphRAG Healthcare
**Graph-Augmented Retrieval for Healthcare & Clinical Trials**

A domain-specific Graph RAG (Retrieval-Augmented Generation) system that combines
a Knowledge Graph with a Vector Database to enable accurate multi-hop reasoning
across disconnected healthcare documents.

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Tesseract OCR (for image processing): `choco install tesseract` or download from https://github.com/UB-Mannheim/tesseract/wiki

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd graph_rag_system

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (if not already available)
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('stopwords'); nltk.download('wordnet')"

# Curate the sample dataset
python scripts/curate_dataset.py

# Run the application
streamlit run app.py
```

### Optional: LLM Backend Configuration

The system uses a rule-based backend by default (no API key needed). For enhanced
performance, configure one of the following:

**OpenAI API:**
```bash
set OPENAI_API_KEY=your_api_key_here
```

**Ollama (local):**
```bash
ollama serve
ollama pull llama3.2
```

## 📂 Project Structure

```
graph_rag_system/
├── app.py                          # Main Streamlit application
├── config.py                       # Configuration parameters
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── backend/
│   ├── __init__.py
│   ├── document_processor.py       # PDF, OCR, text processing
│   ├── llm_backend.py             # OpenAI/Ollama/Rule-based backends
│   ├── entity_extractor.py         # Healthcare entity & triple extraction
│   ├── vector_store.py             # FAISS + TF-IDF vector database
│   ├── graph_store.py              # NetworkX knowledge graph
│   ├── hybrid_retriever.py         # Combined retrieval & multi-hop reasoning
│   └── analytics.py                # Export statistics & reports
├── frontend/
│   └── assets/                    # CSS and static assets
├── data/
│   ├── raw/                       # Source documents
│   ├── curated/                   # Curated dataset
│   │   ├── long_pdf/             # Long PDF files
│   │   ├── short_pdf/            # Short PDF files
│   │   ├── text/                 # Plain text files
│   │   └── images/               # Image files
│   └── processed/                 # Processed chunks and triples
├── scripts/
│   └── curate_dataset.py          # Dataset curation script
├── tests/                         # Unit tests
└── reports/                       # Generated reports
```

## 🎯 Features

### Document Ingestion
- **Multi-format support**: PDF (long and short), TXT, PNG, JPG
- **OCR processing**: Tesseract OCR for image documents
- **Intelligent chunking**: Adaptive chunk sizes per document type

### Knowledge Graph Construction
- **Entity extraction**: Healthcare-specific entity recognition (drugs, diseases, genes, proteins, symptoms)
- **Relation extraction**: Pattern-based triple extraction (Subject-Predicate-Object)
- **Graph database**: NetworkX directed graph with weighted edges

### Hybrid Retrieval
- **Vector-only RAG**: TF-IDF + FAISS similarity search
- **Graph RAG**: Multi-hop reasoning via graph traversal
- **Side-by-side comparison**: Toggle between modes

### Analytics & Export
- **Graph statistics**: Node/edge counts, centrality metrics
- **Q&A comparison reports**: Vector vs. Graph RAG results
- **Export formats**: JSON, CSV, TXT

## 📊 Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit Web UI                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │ File Upload  │  │ Query Input  │  │ Results View │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
└─────────────────┬───────────────────────┬───────────────┘
                  │                       │
┌─────────────────▼──────┐  ┌────────────▼────────────────┐
│   Document Processor    │  │   Hybrid Retriever          │
│  • PDF (PyMuPDF)        │  │  • Vector Search (FAISS)    │
│  • OCR (Tesseract)      │  │  • Graph Traversal (Nx)    │
│  • Text chunking        │  │  • Multi-hop Reasoning      │
│  • Chunking strategy    │  │  • Answer synthesis         │
└────────────────────────┘  └──────────────┬──────────────┘
                                           │
┌──────────────────────────────────────────┴──────────────┐
│                  Backend Components                      │
│                                                          │
│  ┌─────────────┐  ┌─────────────┐  ┌──────────────────┐ │
│  │ VectorStore │  │ GraphStore  │  │ EntityExtractor  │ │
│  │ (FAISS+TFIDF)│  │ (NetworkX)  │  │ (NLTK + Medical │ │
│  │              │  │ DiGraph     │  │  Dictionaries)   │ │
│  └─────────────┘  └─────────────┘  └──────────────────┘ │
│                                                          │
│  ┌──────────────────────────────────────────────────┐   │
│  │ LLM Backend (modular)                           │   │
│  │  • OpenAI GPT (if API key)                      │   │
│  │  • Ollama (local)                               │   │
│  │  • Rule-based (default, no API required)        │   │
│  └──────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────┘
```

## 🔧 Configuration

### Chunking Strategy

| Document Type | Chunk Size (tokens) | Overlap (tokens) | Separator Priority |
|---------------|-------------------|------------------|-------------------|
| Long PDF      | 512               | 128 (25%)        | `\n\n`, `\n`, `. ` |
| Short PDF     | 256               | 64 (25%)         | `\n\n`, `\n`, `. ` |
| Text (.txt)   | 350               | 80 (23%)         | `\n\n`, `\n`, `. ` |
| Image (OCR)   | 512               | 128 (25%)        | `\n\n`, `\n`, `. ` |

### Graph Schema

**Node Types**: DRUG, DISEASE, GENE, PROTEIN, SYMPTOM, CLINICAL_TRIAL,
SIDE_EFFECT, MECHANISM, ORGAN, TEST, PATHWAY

**Relation Types**: TREATS, CAUSES, CAUSES_SIDE_EFFECT, INTERACTS_WITH,
TARGETS, INHIBITS, ACTIVATES, STUDIED_IN, ASSOCIATED_WITH, HAS_SYMPTOM,
METABOLIZED_BY, BELONGS_TO_PATHWAY, PART_OF, REGULATES, EXPRESSED_IN

## 📝 Usage Examples

### Question: Drug Interactions
```
"What drugs interact with warfarin?"
```
Graph RAG will:
1. Extract "warfarin" as a DRUG entity
2. Find warfarin node in the knowledge graph
3. Traverse INTERACTS_WITH edges
4. Return connected drugs with evidence

### Question: Multi-hop Reasoning
```
"What are the side effects of drugs that interact with aspirin?"
```
Graph RAG will:
1. Extract "aspirin" as a DRUG entity
2. Find INTERACTS_WITH edges from aspirin → connected drugs
3. From each connected drug, find CAUSES_SIDE_EFFECT edges
4. Aggregate all side effects

## 🧪 Running Tests

```bash
pytest tests/
```

## 📄 License

This project is for educational purposes (BITS Pilani, SEM3 NLP Applications Assignment).

## Acknowledgements

- NLTK for natural language processing tools
- NetworkX for graph algorithms
- FAISS for vector similarity search
- Tesseract OCR for image processing
- PyMuPDF (fitz) for PDF processing
- Streamlit for the web interface
