"""
Backend package for the Graph RAG Healthcare system.

Modules:
- document_processor: Parse PDFs, OCR images, chunk text
- llm_backend: Abstract LLM interface with OpenAI/Ollama/Rule-based backends
- entity_extractor: Extract (Subject, Predicate, Object) triples from text
- vector_store: FAISS-based vector database with TF-IDF / semantic embeddings
- graph_store: NetworkX-based knowledge graph with traversal and analytics
- hybrid_retriever: Combined vector + graph retrieval with multi-hop reasoning
- analytics: Export graph statistics and Q&A comparison reports
"""

from .document_processor import DocumentProcessor
from .llm_backend import LLMBackend, OpenAIBackend, OllamaBackend, RuleBasedBackend
from .entity_extractor import EntityExtractor
from .vector_store import VectorStore
from .graph_store import GraphStore
from .hybrid_retriever import HybridRetriever
from .analytics import AnalyticsExporter

__all__ = [
    "DocumentProcessor",
    "LLMBackend",
    "OpenAIBackend",
    "OllamaBackend",
    "RuleBasedBackend",
    "EntityExtractor",
    "VectorStore",
    "GraphStore",
    "HybridRetriever",
    "AnalyticsExporter",
]

__version__ = "1.0.0"
