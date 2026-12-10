"""
Graph Store — manages the Knowledge Graph using NetworkX.

The Knowledge Graph stores entities as nodes and relationships as directed
edges. It supports:

1. **Graph construction**: Add nodes and edges from extracted triples
2. **Multi-hop traversal**: Find paths between entities (breadth-first search)
3. **Graph queries**: SPARQL-like queries for entity and relation lookup
4. **Centrality analysis**: Identify the most important entities
5. **Subgraph extraction**: Extract relevant subgraphs for visualization
6. **Persistence**: Save and load graphs using NetworkX's graph formats
7. **Visualization**: Generate interactive HTML graphs using NetworkX's
   built-in HTML export

Graph Schema
============
Nodes:
- id: str    — Normalized entity identifier
- label: str — Human-readable label
- type: str  — Entity type (DRUG, DISEASE, GENE, etc.)
- metadata: — Source chunk IDs, confidence, aliases

Edges:
- source: str — Source node ID
- target: str — Target node ID
- relation: str — Predicate (TREATES, CAUSES, etc.)
- weight: float — Confidence score
- metadata: — Source chunk, evidence text

Example:
    Aspirin --[TREATS]--> Myocardial Infarction
    Warfarin <--[INTERACTS_WITH]-- Aspirin
    BRCA1 --[ASSOCIATED_WITH]--> Breast Cancer

Multi-hop Reasoning
===================
The graph supports traversal queries that find connecting paths between
entities. For example, to answer "What are the side effects of drugs
that interact with aspirin?":

1. Find aspirin node
2. Traverse INTERACTS_WITH edges to find connected drugs
3. From each connected drug, traverse CAUSES_SIDE_EFFECT edges
4. Aggregate all side effects found

This enables reasoning across disconnected documents: if doc A mentions
aspirin-Warfarin interaction and doc B mentions Warfarin-side effects,
the graph connects them through Warfarin as the intermediate node.
"""

import os
import json
import pickle
import logging
import html
from collections import defaultdict, Counter
from typing import List, Dict, Any, Optional, Tuple, Set
from pathlib import Path
from datetime import datetime

import networkx as nx
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GRAPH_SCHEMA, REASONING_CONFIG

logger = logging.getLogger(__name__)


class GraphStore:
    """
    NetworkX-based Knowledge Graph store for healthcare entities and relations.

    Provides methods for graph construction, querying, traversal,
    and visualization.
    """

    def __init__(self, name: str = "healthcare_knowledge_graph"):
        """
        Initialize the graph store.

        Args:
            name: Name identifier for this graph
        """
        self.name = name
        self.graph = nx.DiGraph()  # Directed graph for asymmetric relations
        self._node_labels: Dict[str, str] = {}  # node_id -> display label
        self._node_types: Dict[str, str] = {}   # node_id -> entity type
        self._edge_metadata: Dict[Tuple[str, str, str], Dict] = {}  # (u, v, rel) -> metadata

    # ─────────────────────────────────────────────────────────
    # Graph Construction
    # ─────────────────────────────────────────────────────────

    def add_entity(self, entity_id: str, label: str, entity_type: str,
                   metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Add an entity node to the graph.

        Args:
            entity_id: Unique identifier (normalized)
            label: Human-readable name
            entity_type: One of GRAPH_SCHEMA["node_types"]
            metadata: Additional properties (source, confidence, aliases)

        Returns:
            The entity_id (for chaining)
        """
        if entity_id not in self.graph:
            self.graph.add_node(
                entity_id,
                label=label,
                type=entity_type,
                created_at=datetime.now().isoformat(),
                **(metadata or {}),
            )
            self._node_labels[entity_id] = label
            self._node_types[entity_id] = entity_type
        else:
            # Update existing node with new metadata
            existing = self.graph.nodes[entity_id]
            if metadata:
                existing.update(metadata)
            # Merge aliases if present
            if metadata and "aliases" in metadata:
                existing_aliases = existing.get("aliases", set())
                existing_aliases.update(metadata["aliases"])
                existing["aliases"] = list(existing_aliases)

            # Prefer the most canonical label
            if label and (not existing.get("label") or len(label) > len(existing.get("label", ""))):
                self.graph.nodes[entity_id]["label"] = label
                self._node_labels[entity_id] = label

        return entity_id

    def add_triple(self, subject: str, predicate: str, object_entity: str,
                   source_chunk: str = "", confidence: float = 1.0,
                   evidence: str = "") -> None:
        """
        Add a (Subject, Predicate, Object) triple to the graph.

        If a relation already exists between subject and object with the
        same predicate, the confidence is updated (taking the max).

        Args:
            subject: Subject entity ID
            predicate: Relation type
            object_entity: Object entity ID
            source_chunk: ID of the source text chunk
            confidence: Confidence score (0.0 - 1.0)
            evidence: Source text supporting the triple
        """
        # Ensure nodes exist (without type info if unknown)
        if subject not in self.graph:
            self.graph.add_node(subject, label=subject, type="UNKNOWN")
            self._node_labels[subject] = subject
            self._node_types[subject] = "UNKNOWN"

        if object_entity not in self.graph:
            self.graph.add_node(object_entity, label=object_entity, type="UNKNOWN")
            self._node_labels[object_entity] = object_entity
            self._node_types[object_entity] = "UNKNOWN"

        # Add edge with metadata
        edge_data = {
            "relation": predicate,
            "weight": confidence,
            "source_chunk": source_chunk,
            "evidence": evidence,
            "created_at": datetime.now().isoformat(),
        }

        # Check if edge already exists
        if self.graph.has_edge(subject, object_entity):
            existing_data = self.graph.get_edge_data(subject, object_entity)
            # Update confidence (take max)
            existing_data["weight"] = max(existing_data.get("weight", 0), confidence)

            # Merge source chunks (handle both string and list forms)
            chunks_val = existing_data.get("all_source_chunks", "")
            if isinstance(chunks_val, list):
                existing_chunks = set(chunks_val)
            elif isinstance(chunks_val, str) and chunks_val:
                existing_chunks = set(chunks_val.split(","))
            else:
                existing_chunks = set()
            existing_chunks.add(source_chunk)
            existing_data["all_source_chunks"] = ",".join(sorted(existing_chunks)) if existing_chunks else ""

            # Merge evidence
            if evidence and evidence not in existing_data.get("evidence", ""):
                existing_data["evidence"] = existing_data.get("evidence", "") + " | " + evidence

            existing_data["relations"] = existing_data.get("relations", {})
            if predicate not in existing_data["relations"]:
                existing_data["relations"][predicate] = []
            existing_data["relations"][predicate].append({
                "source_chunk": source_chunk,
                "confidence": confidence,
                "evidence": evidence,
            })
        else:
            # Initialize all_source_chunks for new edges
            edge_data["all_source_chunks"] = source_chunk
            self.graph.add_edge(subject, object_entity, **edge_data)
            self._edge_metadata[(subject, object_entity, predicate)] = edge_data

    def add_triples_batch(self, triples: List[Tuple[str, str, str, str, float, str]]) -> int:
        """
        Add multiple triples in batch.

        Args:
            triples: List of (subject, predicate, object, source_chunk, confidence, evidence)

        Returns:
            Number of triples successfully added
        """
        count = 0
        for subj, pred, obj, chunk, conf, evidence in triples:
            self.add_triple(subj, pred, obj, chunk, conf, evidence)
            count += 1
        return count

    # ─────────────────────────────────────────────────────────
    # Graph Queries
    # ─────────────────────────────────────────────────────────

    def get_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        """Get entity node data."""
        if entity_id in self.graph:
            data = dict(self.graph.nodes[entity_id])
            data["id"] = entity_id
            return data
        return None

    def get_entity_by_label(self, label: str, entity_type: str = None) -> Optional[str]:
        """Find an entity by its label (case-insensitive)."""
        for node_id, data in self.graph.nodes(data=True):
            if data.get("label", "").lower() == label.lower():
                if entity_type and data.get("type") != entity_type:
                    continue
                return node_id
        return None

    def get_neighbors(
        self,
        entity_id: str,
        relation: Optional[str] = None,
        max_hops: int = 1,
        include_meta: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Get neighboring entities of a given entity.

        Args:
            entity_id: Source entity
            relation: Optional relation type filter
            max_hops: Maximum traversal depth
            include_meta: Include node/edge metadata

        Returns:
            List of neighbor entity dicts with path info
        """
        if entity_id not in self.graph:
            return []

        neighbors = []
        visited = {entity_id}

        for hop in range(1, max_hops + 1):
            current_level = [entity_id]
            for _ in range(hop):
                next_level = []
                for node in current_level:
                    for successor in self.graph.successors(node):
                        if successor not in visited:
                            visited.add(successor)
                            edge_data = self.graph.get_edge_data(node, successor)
                            if relation is None or edge_data.get("relation") == relation:
                                result = {
                                    "entity_id": successor,
                                    "label": self._node_labels.get(successor, successor),
                                    "type": self._node_types.get(successor, "UNKNOWN"),
                                    "relation": edge_data.get("relation", "RELATED_TO"),
                                    "weight": edge_data.get("weight", 0.0),
                                    "source": node,
                                    "hop": hop,
                                }
                                if include_meta:
                                    result["evidence"] = edge_data.get("evidence", "")
                                    result["source_chunk"] = edge_data.get("source_chunk", "")
                                neighbors.append(result)
                            next_level.append(successor)
                current_level = list(set(next_level))

        return neighbors

    def find_paths(
        self,
        source: str,
        target: str,
        max_hops: int = None,
        max_paths: int = 100,
    ) -> List[List[Dict[str, Any]]]:
        """
        Find all paths between two entities up to max_hops length.

        Uses NetworkX's all_simple_paths for finding connecting paths.

        Args:
            source: Source entity ID
            target: Target entity ID
            max_hops: Maximum path length (None = use config default)
            max_paths: Maximum number of paths to return

        Returns:
            List of paths, where each path is a list of edge dicts
        """
        if max_hops is None:
            max_hops = REASONING_CONFIG.get("max_hops", 3)

        if source not in self.graph or target not in self.graph:
            return []

        paths = []

        # Handle direct connection
        if self.graph.has_edge(source, target):
            edge_data = self.graph.get_edge_data(source, target)
            relations = edge_data.get("relations", {edge_data.get("relation"): []})

            for rel, details in relations.items():
                for detail in details:
                    paths.append([{
                        "from": source,
                        "to": target,
                        "relation": rel,
                        "weight": detail.get("confidence", edge_data.get("weight", 1.0)),
                        "evidence": detail.get("evidence", edge_data.get("evidence", "")),
                        "source_chunk": detail.get("source_chunk", edge_data.get("source_chunk", "")),
                    }])
                    if len(paths) >= max_paths:
                        return paths

        # Find multi-hop paths
        try:
            simple_paths = nx.all_simple_paths(self.graph, source, target, cutoff=max_hops)
            for path in simple_paths:
                if len(path) <= 1:
                    continue

                # Build path with edge details
                path_edges = []
                total_weight = 1.0
                valid = True

                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    if self.graph.has_edge(u, v):
                        edge_data = self.graph.get_edge_data(u, v)
                        weight = edge_data.get("weight", 0.5)
                        if weight >= REASONING_CONFIG.get("min_edge_weight", 0.3):
                            path_edges.append({
                                "from": u,
                                "to": v,
                                "relation": edge_data.get("relation", "RELATED_TO"),
                                "weight": weight,
                                "evidence": edge_data.get("evidence", ""),
                                "source_chunk": edge_data.get("source_chunk", ""),
                                "label_from": self._node_labels.get(u, u),
                                "label_to": self._node_labels.get(v, v),
                            })
                            total_weight *= weight
                        else:
                            valid = False
                            break
                    else:
                        valid = False
                        break

                if valid and path_edges:
                    paths.append(path_edges)
                    if len(paths) >= max_paths:
                        break

        except nx.NetworkXNoPath:
            pass
        except Exception as e:
            logger.warning(f"Path finding error: {e}")

        # Sort by path length and total weight
        paths.sort(key=lambda p: (len(p), -np.mean([e["weight"] for e in p]) if p else 0))

        return paths[:max_paths]

    def query_graph(
        self,
        subject_filter: Optional[str] = None,
        relation_filter: Optional[str] = None,
        object_filter: Optional[str] = None,
        entity_type_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Query the graph with optional filters.

        Args:
            subject_filter: Filter by subject entity ID
            relation_filter: Filter by relation type
            object_filter: Filter by object entity ID
            entity_type_filter: Filter by entity type

        Returns:
            List of matching triples (as dicts)
        """
        results = []

        for u, v, data in self.graph.edges(data=True):
            # Apply filters
            if subject_filter and u != subject_filter:
                continue
            if object_filter and v != object_filter:
                continue
            if relation_filter and data.get("relation") != relation_filter:
                continue

            # Check entity types
            u_type = self._node_types.get(u, "UNKNOWN")
            v_type = self._node_types.get(v, "UNKNOWN")
            if entity_type_filter:
                if u_type != entity_type_filter and v_type != entity_type_filter:
                    continue

            results.append({
                "subject": u,
                "subject_label": self._node_labels.get(u, u),
                "subject_type": u_type,
                "predicate": data.get("relation", "RELATED_TO"),
                "object": v,
                "object_label": self._node_labels.get(v, v),
                "object_type": v_type,
                "weight": data.get("weight", 1.0),
                "evidence": data.get("evidence", ""),
                "source_chunk": data.get("source_chunk", ""),
            })

        return results

    def find_entity_subgraph(
        self,
        entity_ids: List[str],
        max_hops: int = 2,
        max_nodes: int = 100,
    ) -> nx.DiGraph:
        """
        Extract a subgraph around the given entities.

        Args:
            entity_ids: List of seed entity IDs
            max_hops: Maximum distance from seeds
            max_nodes: Maximum nodes in the subgraph

        Returns:
            Subgraph containing relevant nodes and edges
        """
        nodes_to_include = set()
        for entity_id in entity_ids:
            if entity_id not in self.graph:
                continue

            nodes_to_include.add(entity_id)

            # BFS to find nearby nodes
            try:
                for n, d in nx.single_source_shortest_path_length(
                    self.graph.to_undirected(), entity_id, cutoff=max_hops
                ).items():
                    nodes_to_include.add(n)
                    if len(nodes_to_include) >= max_nodes:
                        break
            except Exception:
                # Fallback: manual BFS
                visited = {entity_id}
                queue = [(entity_id, 0)]
                while queue and len(visited) < max_nodes:
                    node, depth = queue.pop(0)
                    if depth >= max_hops:
                        continue
                    for neighbor in self.graph.to_undirected().neighbors(node):
                        if neighbor not in visited:
                            visited.add(neighbor)
                            nodes_to_include.add(neighbor)
                            queue.append((neighbor, depth + 1))

        return self.graph.subgraph(nodes_to_include)

    # ─────────────────────────────────────────────────────────
    # Multi-hop Reasoning
    # ─────────────────────────────────────────────────────────

    def multi_hop_reason(
        self,
        query_entities: List[str],
        target_relation: Optional[str] = None,
        max_hops: int = 3,
    ) -> Dict[str, Any]:
        """
        Perform multi-hop reasoning starting from query entities.

        Traverses the graph up to max_hops, collecting all reachable
        entities and the paths connecting them.

        Args:
            query_entities: Starting entity IDs (from the question)
            target_relation: Optional specific relation to look for
            max_hops: Maximum traversal depth

        Returns:
            Dict with findings: {
                "paths": [...],  # Connecting paths found
                "entities_found": [...],  # All entities reached
                "answer": "...",  # Synthesized answer
            }
        """
        all_paths = []
        entities_found = {}
        visited = set()

        for start_entity in query_entities:
            if start_entity not in self.graph:
                continue

            # BFS traversal
            for hop in range(1, max_hops + 1):
                try:
                    for n, d in nx.single_source_shortest_path_length(
                        self.graph, start_entity, cutoff=hop
                    ).items():
                        if d == hop and n not in visited:
                            visited.add(n)
                            node_data = self.graph.nodes[n]
                            entities_found[n] = {
                                "label": node_data.get("label", n),
                                "type": node_data.get("type", "UNKNOWN"),
                                "distance": d,
                                "path_from": start_entity,
                            }
                except Exception:
                    pass

                # Find all simple paths to target entities
                for target in entities_found:
                    if target == start_entity:
                        continue
                    paths = self.find_paths(start_entity, target, max_hops=min(hop, max_hops), max_paths=10)
                    all_paths.extend(paths)

        # If target_relation is specified, filter paths
        if target_relation:
            filtered_paths = []
            for path in all_paths:
                if any(e["relation"] == target_relation for e in path):
                    filtered_paths.append(path)
            all_paths = filtered_paths

        return {
            "paths": all_paths,
            "entities_found": entities_found,
            "entity_count": len(entities_found),
        }

    # ─────────────────────────────────────────────────────────
    # Analytics and Statistics
    # ─────────────────────────────────────────────────────────

    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics about the knowledge graph."""
        # Node statistics
        node_types = Counter(self._node_types.values())

        # Edge statistics
        edge_relations = Counter()
        edge_weights = []
        for u, v, data in self.graph.edges(data=True):
            relation = data.get("relation", "UNKNOWN")
            edge_relations[relation] += 1
            edge_weights.append(data.get("weight", 0))

        # Degree statistics
        degrees = dict(self.graph.degree())
        in_degrees = dict(self.graph.in_degree())
        out_degrees = dict(self.graph.out_degree())

        # Centrality (for top entities)
        try:
            centrality = nx.betweenness_centrality(self.graph, k=min(50, len(self.graph.nodes())))
            top_central = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:10]
            top_central_entities = [
                {"id": nid, "label": self._node_labels.get(nid, nid),
                 "type": self._node_types.get(nid, "UNKNOWN"),
                 "centrality": float(c)}
                for nid, c in top_central
            ]
        except Exception:
            top_central_entities = []

        # Shortest path statistics
        try:
            if self.graph.number_of_nodes() > 0:
                # Use undirected graph for shortest path (works on disconnected graphs)
                undirected = self.graph.to_undirected()
                if nx.is_weakly_connected(self.graph.to_undirected()):
                    avg_shortest_path = nx.average_shortest_path_length(undirected)
                else:
                    # For disconnected graphs, compute average across connected components
                    components = [c for c in nx.connected_components(undirected) if len(c) > 1]
                    if components:
                        path_lengths = [
                            nx.average_shortest_path_length(undirected.subgraph(c))
                            for c in components
                        ]
                        avg_shortest_path = sum(path_lengths) / len(path_lengths)
                    else:
                        avg_shortest_path = 0
            else:
                avg_shortest_path = 0
        except Exception:
            avg_shortest_path = 0

        return {
            "graph_name": self.name,
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "node_types": dict(node_types),
            "edge_relations": dict(edge_relations),
            "avg_edge_weight": float(np.mean(edge_weights)) if edge_weights else 0,
            "top_central_entities": top_central_entities,
            "density": nx.density(self.graph),
            "avg_shortest_path_length": float(avg_shortest_path) if avg_shortest_path else 0,
            "isolated_nodes": len(list(nx.isolates(self.graph.to_undirected()))),
            "max_degree": max(degrees.values()) if degrees else 0,
            "avg_degree": float(np.mean(list(degrees.values()))) if degrees else 0,
        }

    def get_top_entities(self, n: int = 10, by: str = "degree") -> List[Dict[str, Any]]:
        """
        Get the top-N most important entities.

        Args:
            n: Number of entities to return
            by: Ranking metric ('degree', 'betweenness', 'pagerank')

        Returns:
            List of top entity dicts
        """
        if not self.graph.nodes():
            return []

        if by == "degree":
            scores = dict(self.graph.degree())
        elif by == "betweenness":
            try:
                scores = nx.betweenness_centrality(self.graph, k=min(50, len(self.graph.nodes())))
            except Exception:
                scores = dict(self.graph.degree())
        elif by == "pagerank":
            try:
                scores = nx.pagerank(self.graph, max_iter=100)
            except Exception:
                scores = dict(self.graph.degree())
        else:
            scores = dict(self.graph.degree())

        sorted_nodes = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]

        return [
            {
                "id": node_id,
                "label": self._node_labels.get(node_id, node_id),
                "type": self._node_types.get(node_id, "UNKNOWN"),
                "score": float(score),
            }
            for node_id, score in sorted_nodes
        ]

    # ─────────────────────────────────────────────────────────
    # Serialization / Persistence
    # ─────────────────────────────────────────────────────────

    def save(self, path: str):
        """Save the graph to disk in GraphML format."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        graph_file = path / "knowledge_graph.graphml"
        nx.write_graphml(self.graph, str(graph_file))

        # Save additional metadata
        meta = {
            "name": self.name,
            "node_labels": self._node_labels,
            "node_types": self._node_types,
            "saved_at": datetime.now().isoformat(),
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
        }
        with open(path / "graph_metadata.json", "w") as f:
            json.dump(meta, f, indent=2, default=str)

        # Save edge metadata for relations
        with open(path / "edge_metadata.pkl", "wb") as f:
            pickle.dump(dict(self._edge_metadata), f)

        # Also save as pickle for faster loading
        with open(path / "knowledge_graph.pkl", "wb") as f:
            pickle.dump(self.graph, f)

        logger.info(f"Graph saved to {path} ({self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges)")

    def load(self, path: str):
        """Load the graph from disk."""
        path = Path(path)

        # Try pickle first (faster, preserves all data)
        pkl_file = path / "knowledge_graph.pkl"
        if pkl_file.exists():
            with open(pkl_file, "rb") as f:
                self.graph = pickle.load(f)
            logger.info(f"Graph loaded from pickle: {self.graph.number_of_nodes()} nodes")
        else:
            graphml_file = path / "knowledge_graph.graphml"
            if graphml_file.exists():
                self.graph = nx.read_graphml(str(graphml_file))
                logger.info(f"Graph loaded from GraphML: {self.graph.number_of_nodes()} nodes")
            else:
                logger.warning("No graph file found to load")
                return

        # Load metadata
        meta_file = path / "graph_metadata.json"
        if meta_file.exists():
            with open(meta_file, "r") as f:
                meta = json.load(f)
            self._node_labels = meta.get("node_labels", {})
            self._node_types = meta.get("node_types", {})
            self.name = meta.get("name", self.name)

        # Load edge metadata
        edge_meta_file = path / "edge_metadata.pkl"
        if edge_meta_file.exists():
            with open(edge_meta_file, "rb") as f:
                self._edge_metadata = pickle.load(f)

    # ─────────────────────────────────────────────────────────
    # Visualization
    # ─────────────────────────────────────────────────────────

    def to_html(self, highlight_nodes: List[str] = None, max_nodes: int = 200) -> str:
        """
        Generate an interactive HTML representation of the graph.

        Uses NetworkX's built-in HTML export to create a vis.js-based
        interactive graph visualization.

        Args:
            highlight_nodes: Nodes to highlight (e.g., query results)
            max_nodes: Limit the number of nodes in the visualization

        Returns:
            HTML string with embedded graph visualization
        """
        highlight_nodes = set(highlight_nodes or [])

        # Convert to undirected for visualization
        if self.graph.number_of_nodes() > max_nodes:
            # Sample the graph
            subgraph_nodes = list(self.graph.nodes())[:max_nodes]
            vis_graph = self.graph.subgraph(subgraph_nodes)
        else:
            vis_graph = self.graph

        # Build HTML with vis.js
        graph_height = 500
        nodes_html = []
        edges_html = []
        seen_edges = set()

        for node_id, data in vis_graph.nodes(data=True):
            is_highlight = node_id in highlight_nodes
            etype = data.get("type", "UNKNOWN")
            label = data.get("label", node_id)

            # Color by type
            type_colors = {
                "DRUG": "#FF6B6B",
                "DISEASE": "#4ECDC4",
                "GENE": "#45B7D1",
                "PROTEIN": "#96CEB4",
                "SYMPTOM": "#FFEAA7",
                "SIDE_EFFECT": "#FF9AA2",
                "CLINICAL_TRIAL": "#C7CEEA",
                "PATHWAY": "#B5EAD7",
                "ORGAN": "#C7B2EB",
                "TEST": "#A0C4FF",
                "MECHANISM": "#FFADB0",
                "UNKNOWN": "#D3D3D3",
            }
            color = type_colors.get(etype, "#999999")
            if is_highlight:
                color = "#FFD700"  # Gold for highlights

            # Escape for HTML/JS
            safe_label = html.escape(str(label)[:30])
            safe_type = html.escape(str(etype))
            safe_title = html.escape(str(label))

            nodes_html.append(
                f'{{id: "{html.escape(node_id)}", label: "{safe_label}", '
                f'title: "{safe_type}: {safe_title}", color: "{color}"}}'
            )

        for u, v, data in vis_graph.edges(data=True):
            edge_key = (u, v)
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)

            relation = data.get("relation", "RELATED")
            weight = data.get("weight", 0.5)
            safe_u = html.escape(str(u))
            safe_v = html.escape(str(v))
            safe_rel = html.escape(str(relation))

            # Scale width by weight
            width = max(1, weight * 5)

            edges_html.append(
                f'{{from: "{safe_u}", to: "{safe_v}", label: "{safe_rel}", '
                f'width: {width:.1f}, color: {{color: "#888888"}}}}'
            )

        nodes_json = ",\n        ".join(nodes_html)
        edges_json = ",\n        ".join(edges_html)

        html_output = f"""
<!DOCTYPE html>
<html>
<head>
    <script src="https://unpkg.com/vis-network@9.1.2/standalone/umd/vis-network.min.js"></script>
    <style>
        #graph-container {{
            width: 100%;
            height: {graph_height}px;
            border: 1px solid #ddd;
            border-radius: 8px;
        }}
        .graph-legend {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 10px 0;
            font-size: 12px;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 4px;
        }}
        .legend-color {{
            width: 12px;
            height: 12px;
            border-radius: 2px;
        }}
    </style>
</head>
<body>
    <div id="graph-container"></div>
    <div class="graph-legend">
        <span class="legend-item"><span class="legend-color" style="background:#FF6B6B"></span>Drug</span>
        <span class="legend-item"><span class="legend-color" style="background:#4ECDC4"></span>Disease</span>
        <span class="legend-item"><span class="legend-color" style="background:#45B7D1"></span>Gene</span>
        <span class="legend-item"><span class="legend-color" style="background:#96CEB4"></span>Protein</span>
        <span class="legend-item"><span class="legend-color" style="background:#FFEAA7"></span>Symptom</span>
        <span class="legend-item"><span class="legend-color" style="background:#FFD700"></span>Highlighted</span>
    </div>
    <script>
        var nodes = new vis.DataSet([
            {nodes_json}
        ]);
        var edges = new vis.DataSet([
            {edges_json}
        ]);
        var container = document.getElementById('graph-container');
        var data = {{nodes: nodes, edges: edges}};
        var options = {{
            layout: {{
                improvedLayout: true,
                hierarchical: false
            }},
            physics: {{
                enabled: true,
                stabilization: {{iterations: 100}},
                barnesHut: {{
                    gravitational: 0.5,
                    centralGravity: 0.1,
                    springLength: 95,
                    springCoefficient: 0.01,
                    nodeDistance: 150
                }}
            }},
            interaction: {{
                hover: true,
                navigationButtons: true,
                keyboard: true
            }},
            nodes: {{
                shape: 'dot',
                size: 20,
                font: {{size: 12}},
                borderWidth: 2
            }},
            edges: {{
                font: {{size: 10, align: 'middle'}},
                arrows: 'to',
                smooth: true
            }}
        }};
        var network = new vis.Network(container, data, options);
    </script>
</body>
</html>"""

        return html_output

    def clear(self):
        """Clear all data from the graph."""
        self.graph = nx.DiGraph()
        self._node_labels.clear()
        self._node_types.clear()
        self._edge_metadata.clear()
        logger.info("Graph cleared")
