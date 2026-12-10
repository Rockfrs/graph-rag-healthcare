"""
Hybrid Retriever — combines Vector DB (FAISS) and Knowledge Graph (NetworkX)
for multi-hop reasoning across disconnected documents.

The retriever implements two retrieval modes:

1. **Vector-Only RAG**: Uses TF-IDF vectors in FAISS to find the most
   semantically similar text chunks to the query. This approach is
   good for direct factual questions but cannot perform multi-hop reasoning.

2. **Graph RAG**: Extracts entities from the query, traverses the Knowledge
   Graph to find connecting paths, and synthesizes answers from connected
   triples. This enables reasoning across disconnected documents:
   - Doc A mentions "Aspirin interacts with Warfarin"
   - Doc B mentions "Warfarin causes bleeding risk"
   - Graph RAG connects Aspirin → Warfarin → Bleeding through the graph

The retriever also provides a **side-by-side comparison** of both modes,
showing users the difference in retrieved context and generated answers.

Multi-hop Reasoning Algorithm
=============================
1. Extract entities from the query using the entity extractor
2. Find matching entities in the knowledge graph
3. For each query entity, perform BFS traversal up to max_hops
4. Collect all paths connecting query entities to answer entities
5. Score paths by edge weights (confidence) and path length
6. Synthesize an answer using the top-scoring paths and evidence
7. Format the answer with the reasoning path for the UI
"""

import os
import re
import logging
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict, Counter
from datetime import datetime

import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import REASONING_CONFIG
from backend.vector_store import VectorStore
from backend.graph_store import GraphStore
from backend.entity_extractor import EntityExtractor
from backend.llm_backend import LLMBackend, RuleBasedBackend, get_llm_backend

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Result of a retrieval operation."""
    mode: str  # "vector" or "graph"
    answer: str
    reasoning_path: str
    retrieved_chunks: List[Dict[str, Any]]
    retrieved_triples: List[Dict[str, Any]]
    confidence: float
    execution_time: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class HybridRetriever:
    """
    Combines Vector DB and Knowledge Graph for multi-hop reasoning.

    The retriever supports two modes:
    - Vector-only RAG (TF-IDF + FAISS similarity search)
    - Graph RAG (entity extraction + graph traversal + path synthesis)
    """

    def __init__(
        self,
        vector_store: VectorStore,
        graph_store: GraphStore,
        entity_extractor: EntityExtractor,
        llm_backend: Optional[LLMBackend] = None,
        config: Optional[Dict] = None,
    ):
        """
        Initialize the hybrid retriever.

        Args:
            vector_store: FAISS-based vector store
            graph_store: NetworkX-based graph store
            entity_extractor: Entity extractor for query processing
            llm_backend: Optional LLM for answer synthesis
            config: Configuration overrides
        """
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.entity_extractor = entity_extractor
        self.llm_backend = llm_backend or get_llm_backend()
        self.config = config or REASONING_CONFIG

    # ─────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        mode: str = "graph",
        top_k: int = 10,
    ) -> RetrievalResult:
        """
        Retrieve information based on the query using the specified mode.

        Args:
            query: User's question
            mode: "vector" for Vector-Only RAG, "graph" for Graph RAG
            top_k: Number of results to retrieve

        Returns:
            RetrievalResult with answer, reasoning path, and supporting data
        """
        start_time = datetime.now()

        if mode == "vector":
            result = self._retrieve_vector(query, top_k)
        elif mode == "graph":
            result = self._retrieve_graph(query, top_k)
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")

        result.execution_time = (datetime.now() - start_time).total_seconds()
        return result

    def compare(
        self,
        query: str,
        top_k: int = 10,
    ) -> Tuple[RetrievalResult, RetrievalResult]:
        """
        Run both retrieval modes and return results for comparison.

        Args:
            query: User's question
            top_k: Number of results per mode

        Returns:
            Tuple of (vector_result, graph_result)
        """
        start_time = datetime.now()
        vector_result = self._retrieve_vector(query, top_k)
        vector_result.execution_time = (datetime.now() - start_time).total_seconds()

        start_time = datetime.now()
        graph_result = self._retrieve_graph(query, top_k)
        graph_result.execution_time = (datetime.now() - start_time).total_seconds()

        return vector_result, graph_result

    # ─────────────────────────────────────────────────────────
    # Vector-Only RAG
    # ─────────────────────────────────────────────────────────

    def _retrieve_vector(self, query: str, top_k: int) -> RetrievalResult:
        """
        Vector-Only RAG: Use TF-IDF/FAISS for similarity search.

        Retrieves top-k chunks most similar to the query, then
        synthesizes an answer using the LLM or rule-based backend.
        """
        # Step 1: Vector search
        vector_top_k = self.config.get("vector_top_k", 15)
        search_results = self.vector_store.search(query, top_k=vector_top_k, score_threshold=0.0)

        # Step 2: Assemble context from retrieved chunks
        context_chunks = []
        chunk_texts = []
        for chunk_id, score, metadata in search_results:
            chunk_text = metadata.get("text", "")
            chunk_texts.append(chunk_text)
            context_chunks.append({
                "chunk_id": chunk_id,
                "score": round(score, 4),
                "text": chunk_text,
                "source_file": metadata.get("source_file", ""),
                "file_type": metadata.get("file_type", ""),
                "page_number": metadata.get("page_number"),
            })

        context = "\n\n".join(chunk_texts[:top_k])

        # Step 3: Synthesize answer
        answer, confidence = self._synthesize_answer_vector(query, context, chunk_texts[:top_k])

        # Step 4: Format reasoning path
        reasoning_parts = []
        reasoning_parts.append(f"Vector Search (TF-IDF + FAISS)")
        reasoning_parts.append(f"Query: {query}")
        reasoning_parts.append(f"Chunks retrieved: {len(search_results)}")
        reasoning_parts.append(f"")
        for i, chunk in enumerate(chunk_texts[:top_k], 1):
            reasoning_parts.append(f"  [{i}] (score: {search_results[i-1][1]:.4f}) {chunk[:200]}...")
        reasoning_parts.append(f"")

        return RetrievalResult(
            mode="vector",
            answer=answer,
            reasoning_path="\n".join(reasoning_parts),
            retrieved_chunks=context_chunks[:top_k],
            retrieved_triples=[],
            confidence=confidence,
            execution_time=0.0,
            metadata={
                "num_results": len(search_results),
                "search_method": "tfidf_faiss",
            },
        )

    def _synthesize_answer_vector(self, query: str, context: str, chunks: List[str]) -> Tuple[str, float]:
        """
        Synthesize an answer from vector-retrieved context.

        Uses the LLM backend if available, otherwise uses
        a rule-based approach that finds the most relevant chunk.
        """
        # If using rule-based backend, skip LLM path — rule-based synthesis
        # is designed for triples, not free-form vector context.
        if isinstance(self.llm_backend, RuleBasedBackend):
            return self._synthesize_answer_rule_based_vector(query, context, chunks)

        if hasattr(self.llm_backend, 'generate') and not isinstance(self.llm_backend, type):
            # Try using LLM backend
            try:
                prompt = self._build_answer_prompt(query, context, mode="vector")
                response = self.llm_backend.generate(prompt, max_tokens=512, temperature=0.3)
                # Parse the response
                answer_text = response.text.strip()
                confidence = 0.7

                # Extract answer from response
                if "ANSWER:" in answer_text:
                    answer = answer_text.split("ANSWER:")[-1].strip()
                else:
                    answer = answer_text

                return answer, confidence
            except Exception as e:
                logger.warning(f"LLM answer synthesis failed: {e}")

        # Rule-based fallback: find the most relevant chunk
        best_chunk = ""
        best_score = 0.0

        # Simple keyword overlap scoring
        query_terms = set(query.lower().split())
        for chunk in chunks:
            chunk_terms = set(chunk.lower().split())
            overlap = len(query_terms & chunk_terms) / max(len(query_terms), 1)
            if overlap > best_score:
                best_score = overlap
                best_chunk = chunk

        if best_chunk:
            answer = f"Based on vector similarity search, the most relevant information is:\n\n{best_chunk[:500]}..."
            confidence = best_score
        else:
            answer = "I could not find sufficient information to answer this question."
            confidence = 0.0

        return answer, confidence

    def _synthesize_answer_rule_based_vector(self, query: str, context: str, chunks: List[str]) -> Tuple[str, float]:
        """
        Synthesize an answer from vector-retrieved context using rule-based
        template synthesis (used when RuleBasedBackend is active).

        Finds the most relevant chunk via keyword overlap and extracts
        medical entity-relation triples from it for a structured answer.
        """
        # Find the most relevant chunk via keyword overlap
        best_chunk = ""
        best_score = 0.0
        query_terms = set(query.lower().split())

        for chunk in chunks:
            chunk_terms = set(chunk.lower().split())
            overlap = len(query_terms & chunk_terms) / max(len(query_terms), 1)
            if overlap > best_score:
                best_score = overlap
                best_chunk = chunk

        if not best_chunk:
            return "I could not find sufficient information to answer this question.", 0.0

        # Extract medical entities and triples from the best chunk
        try:
            from backend.entity_extractor import EntityExtractor
            extractor = EntityExtractor(llm_backend=self.llm_backend)
            entities = extractor.extract_entities(best_chunk, "vector_result")
            triples = extractor.extract_triples(best_chunk, entities, "vector_result")

            # Classify question type and build answer
            question_type = self._classify_question(query)
            relevant = self._filter_relevant_triples(
                [{"subject": t.subject, "subject_label": t.subject,
                  "predicate": t.predicate, "object": t.object,
                  "object_label": t.object, "weight": t.confidence,
                  "evidence": t.evidence} for t in triples],
                query, question_type
            )

            answer_parts = [f"Based on vector similarity search (TF-IDF + FAISS):\n"]

            if relevant:
                if question_type == "treatment":
                    treatments = [t for t in relevant if t["predicate"] == "TREATS"]
                    if treatments:
                        for t in treatments[:5]:
                            answer_parts.append(f"- {t['subject_label']} is used to treat {t['object_label']}.")
                    else:
                        answer_parts.append(f"- Found {len(relevant)} relevant facts:")
                        for t in relevant[:5]:
                            answer_parts.append(f"  • {t['subject_label']} —[{t['predicate']}]→ {t['object_label']}")
                elif question_type == "interaction":
                    interactions = [t for t in relevant if t["predicate"] == "INTERACTS_WITH"]
                    if interactions:
                        for t in interactions[:5]:
                            answer_parts.append(f"- {t['subject_label']} interacts with {t['object_label']}.")
                    else:
                        for t in relevant[:5]:
                            answer_parts.append(f"  • {t['subject_label']} —[{t['predicate']}]→ {t['object_label']}")
                elif question_type == "side_effect":
                    side_effects = [t for t in relevant if t["predicate"] == "CAUSES_SIDE_EFFECT"]
                    if side_effects:
                        for t in side_effects[:5]:
                            answer_parts.append(f"- {t['subject_label']} can cause {t['object_label']} as a side effect.")
                    else:
                        for t in relevant[:5]:
                            answer_parts.append(f"  • {t['subject_label']} —[{t['predicate']}]→ {t['object_label']}")
                elif question_type == "association":
                    associations = [t for t in relevant if t["predicate"] == "ASSOCIATED_WITH"]
                    if associations:
                        for t in associations[:5]:
                            answer_parts.append(f"- {t['subject_label']} is associated with {t['object_label']}.")
                    else:
                        for t in relevant[:5]:
                            answer_parts.append(f"  • {t['subject_label']} —[{t['predicate']}]→ {t['object_label']}")
                elif question_type == "metabolism":
                    metabolisms = [t for t in relevant if t["predicate"] in ("METABOLIZED_BY", "TARGETS", "INHIBITS", "ACTIVATES")]
                    if metabolisms:
                        pred_labels = {"METABOLIZED_BY": "is metabolized by", "TARGETS": "targets",
                                      "INHIBITS": "inhibits", "ACTIVATES": "activates"}
                        for t in metabolisms[:5]:
                            pred_label = pred_labels.get(t["predicate"], t["predicate"].lower().replace("_", " "))
                            answer_parts.append(f"- {t['subject_label']} {pred_label} {t['object_label']}.")
                    else:
                        for t in relevant[:5]:
                            answer_parts.append(f"  • {t['subject_label']} —[{t['predicate']}]→ {t['object_label']}")
                else:
                    for t in relevant[:5]:
                        answer_parts.append(f"- {t['subject_label']} —[{t['predicate'].lower().replace('_', ' ')}]→ {t['object_label']}")
            else:
                answer_parts.append(f"\nMost relevant document context:\n{best_chunk[:500]}")

            confidence = min(0.9, max(0.3, best_score + 0.2)) if best_score > 0 else 0.3
            return "\n".join(answer_parts), confidence

        except Exception as e:
            logger.warning(f"Rule-based vector synthesis error: {e}")
            # Fallback: simple keyword-based answer
            answer = f"Based on vector similarity search, the most relevant information is:\n\n{best_chunk[:500]}..."
            return answer, best_score

    # ─────────────────────────────────────────────────────────
    # Graph RAG
    # ─────────────────────────────────────────────────────────

    def _retrieve_graph(self, query: str, top_k: int) -> RetrievalResult:
        """
        Graph RAG: Use entity extraction and graph traversal.

        1. Extract entities from the query
        2. Find matching nodes in the knowledge graph
        3. Traverse the graph to find connecting paths
        4. Synthesize answer from path evidence
        """
        # Step 1: Extract entities from query
        query_entities = self.entity_extractor.extract_entities(query, "query")
        query_entity_ids = [e.id for e in query_entities]

        logger.info(f"Query entities: {query_entity_ids}")

        # Step 2: Find matching entities in the graph
        matched_graph_entities = []
        for entity_id in query_entity_ids:
            if entity_id in self.graph_store.graph:
                matched_graph_entities.append(entity_id)

        # Also try matching by keywords in the query
        query_keywords = self._extract_keywords(query)
        for kw in query_keywords:
            # Try to find entity by matching labels
            for node_id, data in self.graph_store.graph.nodes(data=True):
                label = data.get("label", "")
                if kw.lower() in label.lower() and node_id not in matched_graph_entities:
                    matched_graph_entities.append(node_id)

        # Deduplicate
        matched_graph_entities = list(set(matched_graph_entities))
        logger.info(f"Matched graph entities: {matched_graph_entities}")

        # Step 3: Traverse the graph for multi-hop reasoning
        all_paths = []
        all_triples = []
        all_relevant_chunks = set()

        max_hops = self.config.get("max_hops", 3)
        max_paths = self.config.get("max_paths", 10)

        # For each pair of matched entities, find connecting paths
        for entity in matched_graph_entities:
            # Find neighbors within max_hops
            neighbors = self.graph_store.get_neighbors(entity, max_hops=max_hops)

            for neighbor in neighbors:
                # Find specific paths
                paths = self.graph_store.find_paths(
                    entity, neighbor["entity_id"],
                    max_hops=max(1, neighbor["hop"]),
                    max_paths=max_paths
                )

                for path in paths:
                    all_paths.append(path)
                    for edge in path:
                        all_triples.append({
                            "subject": edge.get("from", ""),
                            "subject_label": edge.get("label_from", edge.get("from", "")),
                            "subject_type": self.graph_store._node_types.get(edge.get("from", ""), "UNKNOWN"),
                            "predicate": edge.get("relation", "RELATED"),
                            "object": edge.get("to", ""),
                            "object_label": edge.get("label_to", edge.get("to", "")),
                            "object_type": self.graph_store._node_types.get(edge.get("to", ""), "UNKNOWN"),
                            "weight": edge.get("weight", 0.0),
                            "evidence": edge.get("evidence", ""),
                            "source_chunk": edge.get("source_chunk", ""),
                        })
                        if edge.get("source_chunk"):
                            all_relevant_chunks.add(edge["source_chunk"])

        # Also search for triples directly related to query entities
        for entity in matched_graph_entities:
            direct_triples = self.graph_store.query_graph(
                subject_filter=entity
            )
            for t in direct_triples:
                triple_dict = {
                    "subject": t["subject"],
                    "subject_label": t["subject_label"],
                    "subject_type": t["subject_type"],
                    "predicate": t["predicate"],
                    "object": t["object"],
                    "object_label": t["object_label"],
                    "object_type": t["object_type"],
                    "weight": t["weight"],
                    "evidence": t["evidence"],
                    "source_chunk": t["source_chunk"],
                }
                all_triples.append(triple_dict)

        # Deduplicate triples
        seen_triples = set()
        unique_triples = []
        for t in all_triples:
            key = (t["subject"], t["predicate"], t["object"])
            if key not in seen_triples:
                seen_triples.add(key)
                unique_triples.append(t)

        # Sort triples by confidence
        unique_triples.sort(key=lambda x: x["weight"], reverse=True)

        # Step 4: Retrieve text chunks for context
        retrieved_chunks = []
        for chunk_id in all_relevant_chunks:
            record = self.vector_store.get_record(chunk_id)
            if record:
                retrieved_chunks.append({
                    "chunk_id": chunk_id,
                    "text": record.text[:500],
                    "source_file": record.metadata.get("source_file", ""),
                    "score": 0.8,  # Graph-derived relevance
                })

        # Also do a vector search for additional context
        if matched_graph_entities:
            graph_query = " ".join(matched_graph_entities)
            vector_results = self.vector_store.search(graph_query, top_k=self.config.get("graph_top_k", 10))
            for chunk_id, score, meta in vector_results:
                if chunk_id not in all_relevant_chunks:
                    retrieved_chunks.append({
                        "chunk_id": chunk_id,
                        "text": meta.get("text", "")[:500],
                        "source_file": meta.get("source_file", ""),
                        "score": round(score, 4),
                    })

        # Step 5: Synthesize answer
        answer, confidence = self._synthesize_answer_graph(query, unique_triples, matched_graph_entities, all_paths)

        # Step 6: Format reasoning path
        reasoning_parts = []
        reasoning_parts.append("Graph RAG Multi-Hop Reasoning")
        reasoning_parts.append(f"Query: {query}")
        reasoning_parts.append(f"Query entities found: {', '.join(query_entity_ids)}")
        reasoning_parts.append(f"Matched graph entities: {', '.join(matched_graph_entities)}")
        reasoning_parts.append(f"Paths found: {len(all_paths)}")
        reasoning_parts.append(f"Triples retrieved: {len(unique_triples)}")
        reasoning_parts.append("")

        for i, path in enumerate(all_paths[:5], 1):
            reasoning_parts.append(f"Reasoning Path {i}:")
            for edge in path:
                reasoning_parts.append(
                    f"  {edge.get('label_from', edge.get('from', ''))} "
                    f"--[{edge.get('relation', '')}]--> "
                    f"{edge.get('label_to', edge.get('to', ''))} "
                    f"(confidence: {edge.get('weight', 0):.2f})"
                )
            reasoning_parts.append("")

        return RetrievalResult(
            mode="graph",
            answer=answer,
            reasoning_path="\n".join(reasoning_parts),
            retrieved_chunks=retrieved_chunks[:top_k],
            retrieved_triples=unique_triples[:top_k * 3],
            confidence=confidence,
            execution_time=0.0,
            metadata={
                "num_paths": len(all_paths),
                "num_triples": len(unique_triples),
                "matched_entities": matched_graph_entities,
                "query_entities": query_entity_ids,
                "max_hops": max_hops,
            },
        )

    def _synthesize_answer_graph(
        self,
        query: str,
        triples: List[Dict[str, Any]],
        matched_entities: List[str],
        paths: List[List[Dict[str, Any]]],
    ) -> Tuple[str, float]:
        """
        Synthesize an answer from graph traversal results.

        Uses the LLM backend if available, otherwise uses rule-based
        template synthesis based on the retrieved triples.
        """
        if not triples:
            return (
                "I could not find sufficient connected information in the knowledge graph to answer this question.",
                0.0,
            )

        # If using rule-based backend, skip LLM path and use template synthesis directly
        if isinstance(self.llm_backend, RuleBasedBackend):
            return self._synthesize_answer_rule_based(query, triples, paths)

        # Try LLM-based synthesis
        if not isinstance(self.llm_backend, type):
            try:
                # Build triple strings for the prompt
                triple_strings = []
                for t in triples[:20]:
                    triple_strings.append(
                        f"({t['subject_label']}, {t['predicate']}, {t['object_label']})"
                    )

                # Build path descriptions
                path_descriptions = []
                for i, path in enumerate(paths[:3], 1):
                    path_desc = " → ".join([
                        f"{e.get('label_from', e.get('from', ''))}"
                        f"--[{e.get('relation', '')}]-->"
                        f"{e.get('label_to', e.get('to', ''))}"
                        for e in path
                    ])
                    path_descriptions.append(f"Path {i}: {path_desc}")

                prompt = f"""
You are a healthcare knowledge graph expert. Answer the following question
based on the extracted knowledge graph triples and reasoning paths.

Question: {query}

Retrieved Triples:
{chr(10).join(triple_strings)}

Reasoning Paths:
{chr(10).join(path_descriptions)}

Provide a clear, concise answer that explains:
1. The direct answer to the question
2. The reasoning path (which entities and relationships connect the facts)
3. Citations to the source facts

ANSWER:
""".strip()

                response = self.llm_backend.generate(prompt, max_tokens=1024, temperature=0.3)
                answer_text = response.text.strip()

                # Parse answer
                if "ANSWER:" in answer_text:
                    answer = answer_text.split("ANSWER:")[-1].strip()
                else:
                    answer = answer_text

                # Calculate confidence based on triple scores
                avg_conf = np.mean([t["weight"] for t in triples[:20]]) if triples else 0
                confidence = min(0.95, max(0.3, float(avg_conf)))

                return answer, confidence

            except Exception as e:
                logger.warning(f"LLM synthesis failed: {e}")

        # Rule-based fallback synthesis
        return self._synthesize_answer_rule_based(query, triples, paths)

    def _synthesize_answer_rule_based(
        self,
        query: str,
        triples: List[Dict[str, Any]],
        paths: List[List[Dict[str, Any]]],
    ) -> Tuple[str, float]:
        """
        Synthesize an answer using rule-based templates.

        This approach:
        1. Identifies the question type (treatment, interaction, side effect, etc.)
        2. Filters triples relevant to the question
        3. Constructs an answer using predefined templates
        4. Formats the reasoning path for display
        """
        # Identify question type
        question_type = self._classify_question(query)

        # Build reasoning path text
        path_lines = []
        for i, path in enumerate(paths[:5], 1):
            path_desc = []
            for edge in path:
                subj = edge.get("label_from", edge.get("from", ""))
                pred = edge.get("relation", "")
                obj = edge.get("label_to", edge.get("to", ""))
                path_desc.append(f"{subj} →[{pred}]→ {obj}")
            path_lines.append(f"  Path {i}: {' | '.join(path_desc)}")

        # Build answer based on question type
        relevant_triples = self._filter_relevant_triples(triples, query, question_type)

        answer_parts = []

        # Answer section
        if question_type == "treatment":
            treatments = [t for t in relevant_triples if t["predicate"] == "TREATS"]
            if treatments:
                answer_parts.append("**Answer:**")
                for t in treatments[:5]:
                    answer_parts.append(
                        f"- {t['subject_label']} is used to treat {t['object_label']}."
                    )
            else:
                answer_parts.append("**Answer:** No direct treatment information found in the knowledge graph.")

        elif question_type == "interaction":
            interactions = [t for t in relevant_triples if t["predicate"] == "INTERACTS_WITH"]
            if interactions:
                answer_parts.append("**Answer:**")
                for t in interactions[:5]:
                    answer_parts.append(
                        f"- {t['subject_label']} interacts with {t['object_label']}, "
                        f"which may affect efficacy or increase risk of adverse events."
                    )
            else:
                answer_parts.append("**Answer:** No drug-drug interaction information found.")

        elif question_type == "side_effect":
            side_effects = [t for t in relevant_triples if t["predicate"] == "CAUSES_SIDE_EFFECT"]
            if side_effects:
                answer_parts.append("**Answer:**")
                for t in side_effects[:5]:
                    answer_parts.append(
                        f"- {t['subject_label']} can cause {t['object_label']} as a side effect."
                    )
            else:
                answer_parts.append("**Answer:** No side effect information found.")

        elif question_type == "association":
            associations = [t for t in relevant_triples if t["predicate"] == "ASSOCIATED_WITH"]
            if associations:
                answer_parts.append("**Answer:**")
                for t in associations[:5]:
                    answer_parts.append(
                        f"- {t['subject_label']} is associated with {t['object_label']}."
                    )
            else:
                # Include all triples
                answer_parts.append("**Answer:**")
                for t in relevant_triples[:5]:
                    answer_parts.append(
                        f"- {t['subject_label']} --[{t['predicate']}]--> {t['object_label']}"
                    )

        elif question_type == "metabolism":
            metabolisms = [t for t in relevant_triples if t["predicate"] in ("METABOLIZED_BY", "TARGETS", "INHIBITS", "ACTIVATES")]
            if metabolisms:
                answer_parts.append("**Answer:**")
                for t in metabolisms[:5]:
                    pred_label = {
                        "METABOLIZED_BY": "is metabolized by",
                        "TARGETS": "targets",
                        "INHIBITS": "inhibits",
                        "ACTIVATES": "activates",
                    }.get(t["predicate"], t["predicate"].lower().replace("_", " "))
                    answer_parts.append(
                        f"- {t['subject_label']} {pred_label} {t['object_label']}."
                    )
            else:
                # Fallback: look for any TARGETS, INHIBITS, ACTIVATES triples
                target_triples = [t for t in relevant_triples if t["predicate"] in ("TARGETS", "INHIBITS", "ACTIVATES")]
                if target_triples:
                    answer_parts.append("**Answer:**")
                    for t in target_triples[:5]:
                        answer_parts.append(
                            f"- {t['subject_label']} --[{t['predicate'].lower().replace('_', ' ')}]--> {t['object_label']}"
                        )
                else:
                    answer_parts.append("**Answer:** No metabolism or enzyme interaction information found in the knowledge graph.")
        elif question_type == "causation":
            causes = [t for t in relevant_triples if t["predicate"] in ("CAUSES_SIDE_EFFECT",)]
            if causes:
                answer_parts.append("**Answer:**")
                for t in causes[:5]:
                    answer_parts.append(
                        f"- {t['subject_label']} can lead to {t['object_label']}, "
                        f"which may result in adverse outcomes."
                    )
            else:
                answer_parts.append("**Answer:** No causal relationship information found in the knowledge graph.")
        elif question_type == "prevention":
            prevents = [t for t in relevant_triples if t["predicate"] in ("TREATS",)]
            if prevents:
                answer_parts.append("**Answer:**")
                for t in prevents[:5]:
                    answer_parts.append(
                        f"- {t['subject_label']} may help prevent {t['object_label']}."
                    )
            else:
                answer_parts.append("**Answer:** No prevention information found in the knowledge graph.")
        else:
            # Generic answer
            answer_parts.append("**Answer:** Based on the knowledge graph traversal:")
            for t in relevant_triples[:5]:
                answer_parts.append(
                    f"- {t['subject_label']} --[{t['predicate'].lower().replace('_', ' ')}]--> {t['object_label']}"
                )

        # Reasoning path section
        if path_lines:
            answer_parts.append("")
            answer_parts.append("**Reasoning Path:**")
            answer_parts.extend(path_lines)

        # Evidence
        if relevant_triples:
            answer_parts.append("")
            answer_parts.append("**Supporting Evidence:**")
            for t in relevant_triples[:3]:
                if t.get("evidence"):
                    answer_parts.append(f"- Evidence: \"{t['evidence'][:150]}...\"")

        # Source
        answer_parts.append("")
        answer_parts.append(f"*Source: Multi-hop traversal of {len(relevant_triples)} connected triples across {len(paths)} reasoning paths in the knowledge graph.*")

        # Calculate confidence
        if relevant_triples:
            avg_conf = np.mean([t["weight"] for t in relevant_triples[:10]])
            confidence = min(0.95, max(0.3, float(avg_conf)))
        else:
            confidence = 0.0

        return "\n".join(answer_parts), confidence

    # ─────────────────────────────────────────────────────────
    # Helper Methods
    # ─────────────────────────────────────────────────────────

    def _extract_keywords(self, text: str) -> List[str]:
        """Extract important keywords from text."""
        # Simple keyword extraction: remove stopwords and get nouns
        try:
            from nltk.corpus import stopwords
            from nltk.tokenize import word_tokenize
            from nltk.tag import pos_tag

            stop_words = set(stopwords.words('english'))
            tokens = word_tokenize(text)
            tagged = pos_tag(tokens)

            # Extract nouns (NN, NNP, NNS, NNPS) and proper nouns
            keywords = [word for word, pos in tagged
                        if pos in ('NN', 'NNP', 'NNS', 'NNPS')
                        and word.lower() not in stop_words
                        and len(word) > 2]
            return keywords
        except Exception:
            # Fallback: simple word extraction
            words = re.findall(r'\b[A-Za-z]+\b', text)
            return [w for w in words if len(w) > 3][:10]

    def _classify_question(self, query: str) -> str:
        """Classify the question type based on keywords."""
        query_lower = query.lower()

        if any(w in query_lower for w in ["treat", "treatment", "cure", "therapy", "remedy"]):
            return "treatment"
        elif any(w in query_lower for w in ["interact", "interaction", "combine", "contraind"]):
            return "interaction"
        elif any(w in query_lower for w in ["side effect", "adverse", "reaction", "complication"]):
            return "side_effect"
        elif any(w in query_lower for w in ["associat", "linked", "related", "gene", "mutation", "genetic"]):
            return "association"
        elif any(w in query_lower for w in ["cause", "result", "lead to", "trigger"]):
            return "causation"
        elif any(w in query_lower for w in ["prevent", "prophylaxis", "protect"]):
            return "prevention"
        elif any(w in query_lower for w in ["metabol", "enzyme", "cyp", "pharmacokinetics", "clearance"]):
            return "metabolism"
        else:
            return "generic"

    def _filter_relevant_triples(
        self,
        triples: List[Dict[str, Any]],
        query: str,
        question_type: str,
    ) -> List[Dict[str, Any]]:
        """Filter triples to find those most relevant to the query."""
        query_lower = query.lower()
        query_terms = set(query_lower.split())

        # Score triples by relevance
        scored_triples = []
        for t in triples:
            # Calculate relevance score
            subject_match = any(term in t.get("subject_label", "").lower() for term in query_terms if len(term) > 3)
            object_match = any(term in t.get("object_label", "").lower() for term in query_terms if len(term) > 3)
            predicate_match = any(term in t.get("predicate", "").lower() for term in query_terms if len(term) > 3)

            # Base score from edge weight
            score = t.get("weight", 0.5)

            # Boost for matches
            if subject_match:
                score += 0.3
            if object_match:
                score += 0.3
            if predicate_match:
                score += 0.2

            # Boost for alphanumeric entity labels (e.g., gene/protein names like TCF7L2, PPARG, CYP2C9)
            # These are more likely to be real medical entities than descriptive phrases
            object_label = t.get("object_label", "")
            if object_label and any(c.isdigit() for c in object_label) and len(object_label.split()) < 3:
                score += 0.2
            # Penalize generic descriptive phrases like "Genetic screening", "Enzyme activity"
            generic_terms = {"genetic screening", "genetic testing", "genetics", "enzyme activity",
                            "normal function", "no function", "gene expression", "gene therapy",
                            "key genes", "normal enzyme"}
            if object_label.lower() in generic_terms:
                score -= 0.3

            scored_triples.append((score, t))

        # Sort by score and return top results
        scored_triples.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored_triples[:20]]

    def _build_answer_prompt(self, query: str, context: str, mode: str = "vector") -> str:
        """Build a prompt for answer synthesis using LLM backend."""
        if mode == "vector":
            return f"""
Synthesize a concise answer to the following question based on the retrieved text context.

Question: {query}

Retrieved Context:
{context[:3000]}

ANSWER:
""".strip()
        else:
            return f"""
Answer the question using the following knowledge graph triples.

Question: {query}

Triples:
{context[:3000]}

ANSWER:
""".strip()

    def get_traversal_path_edges(self, path: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Get the edges in a traversal path for visualization."""
        return path

    def build_subgraph_for_display(self, triples: List[Dict[str, Any]]) -> str:
        """Build a text-based representation of triples for display."""
        lines = []
        seen = set()
        for t in triples:
            key = (t["subject"], t["predicate"], t["object"])
            if key not in seen:
                seen.add(key)
                lines.append(
                    f"  ({t['subject_label']}) --[{t['predicate']}]--> ({t['object_label']})  "
                    f"confidence: {t.get('weight', 0):.2f}"
                )
        return "\n".join(lines)
