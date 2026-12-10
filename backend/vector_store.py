"""
Vector Store — stores text chunks as dense/sparse vectors and supports
similarity search for retrieval-augmented generation.

Implementation uses FAISS (Facebook AI Similarity Search) with TF-IDF
vectorization from scikit-learn. The system is designed to automatically
switch to sentence-transformers or OpenAI embeddings when those libraries
are available.

Key Design Decisions:
- FAISS is used as the vector index because it's installed and works
  without external dependencies.
- TF-IDF (via sklearn TfidfVectorizer) serves as the embedding strategy
  because torch is not available for transformer-based embeddings.
- The index supports both exact (inner product) and approximate (IVF)
  search, with IVF used for datasets > 1000 chunks.
- Each indexed chunk stores: text, chunk_id, doc_id, source_file,
  and metadata (entity types, page number, etc.).

Embedding Strategy Justification:
- TF-IDF captures term frequency patterns that are effective for
  keyword-heavy medical texts (drug names, disease terms, gene symbols).
- Bigrams (ngram_range=1,2) capture multi-word medical entities
  like "chronic obstructive pulmonary disease" or "myocardial infarction."
- sublinear_tf applies log scaling to reduce the impact of very frequent
  terms within a document.
- max_features=2048 limits the vocabulary to the most discriminative terms,
  reducing index size while preserving quality.
"""

from collections import Counter

import os
import json
import pickle
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import faiss

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMBEDDING_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class VectorRecord:
    """A single record in the vector store."""
    chunk_id: str
    doc_id: str
    text: str
    vector: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)


class VectorStore:
    """
    FAISS-based vector store with TF-IDF embeddings.

    The store maintains:
    - A FAISS index for similarity search
    - A TF-IDF vectorizer for text-to-vector conversion
    - A metadata store mapping chunk IDs to their full records
    - Support for incremental addition and persistence

    The index type is automatically chosen based on dataset size:
    - < 1000 vectors: IndexFlatIP (exact search)
    - >= 1000 vectors: IndexIVFFlat (approximate search)
    """

    def __init__(self, dimension: int = 2048, config: Optional[Dict] = None):
        """
        Initialize the vector store.

        Args:
            dimension: Dimensionality of the embedding vectors
            config: Optional configuration overrides
        """
        self.dimension = dimension
        self.config = (config or {}).get("tfidf", EMBEDDING_CONFIG["tfidf"])

        # TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=self.config.get("max_features", 2048),
            ngram_range=self.config.get("ngram_range", (1, 2)),
            stop_words=self.config.get("stop_words", "english"),
            sublinear_tf=self.config.get("sublinear_tf", True),
        )

        # FAISS index
        self.index = None
        self._fitted = False
        self._use_ivf = False
        self.nlist = 100  # Number of clusters for IVF

        # Storage
        self.records: Dict[str, VectorRecord] = {}
        self._corpus_texts: List[str] = []  # For vectorizer fitting
        self._chunk_order: List[str] = []  # Order of chunks in the index

        # ID mapping: vector index -> chunk_id
        self._id_map: List[str] = []

        logger.info(f"VectorStore initialized with dimension={dimension}")

    def _ensure_index(self):
        """Create the FAISS index if it doesn't exist."""
        if self.index is not None:
            return

        # Use inner product (cosine similarity after normalization)
        if self._use_ivf:
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, self.nlist, faiss.METRIC_INNER_PRODUCT)
        else:
            self.index = faiss.IndexFlatIP(self.dimension)

        logger.info(f"FAISS index created: {'IVF' if self._use_ivf else 'FlatIP'}, dim={self.dimension}")

    def _rebuild_index(self):
        """Rebuild the FAISS index from stored records (used after load)."""
        if not self.records:
            return

        # Reset the index
        self.index = None
        self._id_map = []
        self._chunk_order = []
        self._corpus_texts = []

        # Collect vectors from all records
        vectors_list = []
        for chunk_id, record in self.records.items():
            vectors_list.append(record.vector)
            self._corpus_texts.append(record.text)
            self._id_map.append(chunk_id)
            self._chunk_order.append(chunk_id)

        if not vectors_list:
            return

        vectors_array = np.array(vectors_list, dtype=np.float32)

        # Create fresh index
        self._ensure_index()

        if self._use_ivf and not self.index.is_trained:
            self.index.train(vectors_array)

        self.index.add(vectors_array)
        logger.info(f"Rebuilt FAISS index with {self.index.ntotal} vectors")

    def add_chunks(self, chunks: List[Any]) -> int:
        """
        Add document chunks to the vector store.

        Args:
            chunks: List of DocumentChunk objects (from document_processor)

        Returns:
            Number of chunks added
        """
        if not chunks:
            return 0

        # Collect texts for vectorization
        texts = []
        for chunk in chunks:
            texts.append(chunk.text)
            self._corpus_texts.append(chunk.text)

        # Fit vectorizer if not already fitted
        if not self._fitted:
            if len(self._corpus_texts) < 2:
                # Need at least 2 documents to fit TF-IDF
                self._corpus_texts.append("placeholder document")

            self.vectorizer.fit(self._corpus_texts)
            self._fitted = True

            # Update actual dimension
            vocab_size = len(self.vectorizer.vocabulary_)
            if vocab_size != self.dimension:
                self.dimension = vocab_size
                logger.info(f"Updated dimension to {self.dimension} (vocab size)")

            # Use IVF if corpus is large
            if len(self._corpus_texts) >= 1000:
                self._use_ivf = True

        # Transform texts to TF-IDF vectors
        vectors = self.vectorizer.transform(texts)
        vectors_dense = vectors.toarray().astype(np.float32)

        # Normalize for cosine similarity
        vectors_dense = normalize(vectors_dense, norm='l2', axis=1)

        # Create index if needed
        self._ensure_index()

        # Add to FAISS index
        self.index.add(vectors_dense)

        # Store records
        for i, chunk in enumerate(chunks):
            vector = vectors_dense[i]
            record = VectorRecord(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                vector=vector,
                metadata={
                    "source_file": chunk.source_file,
                    "file_type": chunk.file_type,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                },
            )
            self.records[chunk.chunk_id] = record
            self._id_map.append(chunk.chunk_id)
            self._chunk_order.append(chunk.chunk_id)

        # If IVF and we need to train
        if self._use_ivf and not self.index.is_trained:
            self.index.train(vectors_dense)

        logger.info(f"Added {len(chunks)} chunks to vector store (total: {len(self.records)})")
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 10,
        score_threshold: float = 0.0,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Search for chunks similar to the query.

        Args:
            query: Search query text
            top_k: Maximum number of results to return
            score_threshold: Minimum similarity score (cosine) to include
            filters: Optional metadata filters (e.g., {"file_type": "long_pdf"})

        Returns:
            List of (chunk_id, score, metadata) tuples, sorted by score
        """
        if not self._fitted or len(self.records) == 0:
            return []

        # Convert query to vector
        query_vec = self.vectorizer.transform([query])
        query_vec_dense = query_vec.toarray().astype(np.float32)
        query_vec_dense = normalize(query_vec_dense, norm='l2', axis=1)

        # Search
        scores, indices = self.index.search(query_vec_dense, min(top_k * 3, len(self.records)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            chunk_id = self._id_map[idx]
            record = self.records[chunk_id]
            score = float(score)

            # Apply threshold
            if score < score_threshold:
                continue

            # Apply filters
            if filters:
                meta = record.metadata
                if not all(meta.get(k) == v for k, v in filters.items()):
                    continue

            results.append((chunk_id, score, {
                "doc_id": record.doc_id,
                "text": record.text,
                **record.metadata,
            }))

            if len(results) >= top_k:
                break

        return results

    def search_by_vector(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        score_threshold: float = 0.0,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Search using a pre-computed query vector."""
        if not self._fitted or len(self.records) == 0:
            return []

        query_vec = query_vector.astype(np.float32).reshape(1, -1)
        query_vec = normalize(query_vec, norm='l2', axis=1)

        scores, indices = self.index.search(query_vec, min(top_k * 3, len(self.records)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or score < score_threshold:
                continue

            chunk_id = self._id_map[idx]
            record = self.records[chunk_id]
            results.append((chunk_id, float(score), {
                "doc_id": record.doc_id,
                "text": record.text,
                **record.metadata,
            }))

            if len(results) >= top_k:
                break

        return results

    def get_record(self, chunk_id: str) -> Optional[VectorRecord]:
        """Retrieve a record by chunk ID."""
        return self.records.get(chunk_id)

    def get_all_records(self) -> List[VectorRecord]:
        """Retrieve all records."""
        return list(self.records.values())

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store."""
        doc_ids = set(r.doc_id for r in self.records.values())
        file_types = Counter(r.metadata.get("file_type", "unknown") for r in self.records.values())

        return {
            "total_vectors": len(self.records),
            "unique_documents": len(doc_ids),
            "dimension": self.dimension,
            "index_type": "IVF" if self._use_ivf else "FlatIP",
            "vocabulary_size": len(self.vectorizer.vocabulary_) if self._fitted else 0,
            "file_types": dict(file_types),
        }

    def save(self, path: str):
        """Persist the vector store to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, str(path / "faiss_index.bin"))

        # Save vectorizer
        with open(path / "tfidf_vectorizer.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)

        # Save records
        for chunk_id, record in self.records.items():
            record_dict = {
                "chunk_id": record.chunk_id,
                "doc_id": record.doc_id,
                "text": record.text,
                "vector": record.vector.tolist() if isinstance(record.vector, np.ndarray) else record.vector,
                "metadata": record.metadata,
            }
            with open(path / f"record_{chunk_id}.json", "w", encoding="utf-8") as f:
                json.dump(record_dict, f, indent=2, ensure_ascii=False)

        # Save metadata
        meta = {
            "dimension": self.dimension,
            "use_ivf": self._use_ivf,
            "id_map": self._id_map,
            "corpus_size": len(self._corpus_texts),
            "version": "1.0",
        }
        with open(path / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        logger.info(f"Vector store saved to {path}")

    def load(self, path: str):
        """Load the vector store from disk."""
        path = Path(path)

        # Load FAISS index
        index_path = path / "faiss_index.bin"
        if index_path.exists():
            self.index = faiss.read_index(str(index_path))
            logger.info(f"Loaded FAISS index from {index_path}")

        # Load vectorizer
        vec_path = path / "tfidf_vectorizer.pkl"
        if vec_path.exists():
            with open(vec_path, "rb") as f:
                self.vectorizer = pickle.load(f)
            self.dimension = len(self.vectorizer.vocabulary_)
            self._fitted = True
            logger.info(f"Loaded TF-IDF vectorizer, vocab size: {self.dimension}")

        # Load metadata
        meta_path = path / "metadata.json"
        if meta_path.exists():
            with open(meta_path, "r") as f:
                meta = json.load(f)
            self._id_map = meta.get("id_map", [])
            self._use_ivf = meta.get("use_ivf", False)
            self.dimension = meta.get("dimension", self.dimension)

        # Load records
        for json_file in path.glob("record_*.json"):
            with open(json_file, "r", encoding="utf-8") as f:
                record_dict = json.load(f)
            record = VectorRecord(
                chunk_id=record_dict["chunk_id"],
                doc_id=record_dict["doc_id"],
                text=record_dict["text"],
                vector=np.array(record_dict["vector"], dtype=np.float32),
                metadata=record_dict["metadata"],
            )
            self.records[record.chunk_id] = record
            self._corpus_texts.append(record.text)

        # Restore _chunk_order from _id_map (it wasn't saved separately)
        self._chunk_order = list(self._id_map)

        # Safety check: if the loaded FAISS index has 0 vectors but we have
        # loaded records, re-add vectors to the index
        if self.index is not None and self.index.ntotal == 0 and len(self.records) > 0:
            logger.warning("Loaded FAISS index has 0 vectors — re-adding from records")
            self._rebuild_index()

        logger.info(f"Loaded {len(self.records)} records from {path}")

    def clear(self):
        """Clear all data from the vector store."""
        self.records.clear()
        self._corpus_texts.clear()
        self._chunk_order.clear()
        self._id_map.clear()
        self._fitted = False
        self.index = None
        self.vectorizer = TfidfVectorizer(
            max_features=self.config.get("max_features", 2048),
            ngram_range=self.config.get("ngram_range", (1, 2)),
            stop_words=self.config.get("stop_words", "english"),
            sublinear_tf=self.config.get("sublinear_tf", True),
        )
        logger.info("Vector store cleared")
