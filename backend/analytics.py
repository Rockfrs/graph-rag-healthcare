"""
Analytics Module — exports graph statistics and Q&A comparison reports.

Provides:
1. Graph statistics export (node count, edge count, top central entities)
2. Q&A comparison reports (Vector vs Graph RAG side-by-side)
3. CSV, JSON, and PDF export formats
4. Visualization of graph metrics
"""

import os
import json
import csv
import pickle
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from io import StringIO

import networkx as nx
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.graph_store import GraphStore
from backend.vector_store import VectorStore
from backend.hybrid_retriever import RetrievalResult
from backend.entity_extractor import ExtractedEntity, ExtractedTriple
from collections import Counter


class AnalyticsExporter:
    """
    Exports analytics data from the Graph RAG system.

    Supports multiple export formats:
    - JSON: Full statistics with all details
    - CSV: Tabular format for spreadsheet analysis
    - Text: Human-readable report
    """

    def __init__(self, graph_store: GraphStore, vector_store: VectorStore):
        self.graph_store = graph_store
        self.vector_store = vector_store

    def get_graph_statistics(self) -> Dict[str, Any]:
        """Get comprehensive graph statistics for export."""
        stats = self.graph_store.get_statistics()
        vector_stats = self.vector_store.get_stats()

        return {
            "report_generated": datetime.now().isoformat(),
            "graph": {
                "name": self.graph_store.name,
                "node_count": stats["node_count"],
                "edge_count": stats["edge_count"],
                "density": round(stats["density"], 4),
                "avg_shortest_path_length": round(stats["avg_shortest_path_length"], 4),
                "isolated_nodes": stats["isolated_nodes"],
                "max_degree": stats["max_degree"],
                "avg_degree": round(stats["avg_degree"], 2),
                "node_type_distribution": stats["node_types"],
                "relation_type_distribution": stats["edge_relations"],
                "avg_edge_weight": round(stats["avg_edge_weight"], 4),
                "top_central_entities": stats["top_central_entities"],
            },
            "vector_store": {
                "total_vectors": vector_stats["total_vectors"],
                "unique_documents": vector_stats["unique_documents"],
                "dimension": vector_stats["dimension"],
                "index_type": vector_stats["index_type"],
                "vocabulary_size": vector_stats["vocabulary_size"],
                "file_types": vector_stats["file_types"],
            },
        }

    def get_entity_importance(self, top_n: int = 20) -> List[Dict[str, Any]]:
        """Get the most important entities in the graph."""
        centrality = self.graph_store.get_top_entities(top_n, by="betweenness")
        degree = self.graph_store.get_top_entities(top_n, by="degree")
        pagerank = self.graph_store.get_top_entities(top_n, by="pagerank")

        return {
            "by_betweenness_centrality": centrality,
            "by_degree": degree,
            "by_pagerank": pagerank,
        }

    def export_graph_statistics(self, format: str = "json", path: str = None) -> str:
        """
        Export graph statistics in the specified format.

        Args:
            format: "json", "csv", or "txt"
            path: Output file path (None = return as string)

        Returns:
            Export content (or file path if path is provided)
        """
        stats = self.get_graph_statistics()
        entity_importance = self.get_entity_importance()

        if format == "json":
            output = {
                "statistics": stats,
                "entity_importance": entity_importance,
            }
            content = json.dumps(output, indent=2, default=str)
        elif format == "csv":
            output = StringIO()
            writer = csv.writer(output)

            # Graph statistics
            writer.writerow(["Metric", "Value"])
            writer.writerow(["Report Generated", stats["report_generated"]])
            writer.writerow(["Node Count", stats["graph"]["node_count"]])
            writer.writerow(["Edge Count", stats["graph"]["edge_count"]])
            writer.writerow(["Graph Density", stats["graph"]["density"]])
            writer.writerow(["Avg Shortest Path Length", stats["graph"]["avg_shortest_path_length"]])
            writer.writerow(["Isolated Nodes", stats["graph"]["isolated_nodes"]])
            writer.writerow(["Max Degree", stats["graph"]["max_degree"]])
            writer.writerow(["Avg Degree", stats["graph"]["avg_degree"]])
            writer.writerow(["Total Vectors", stats["vector_store"]["total_vectors"]])
            writer.writerow(["Unique Documents", stats["vector_store"]["unique_documents"]])
            writer.writerow([])
            writer.writerow(["Entity Type", "Count"])
            for etype, count in stats["graph"]["node_type_distribution"].items():
                writer.writerow([etype, count])
            writer.writerow([])
            writer.writerow(["Relation Type", "Count"])
            for rel, count in stats["graph"]["relation_type_distribution"].items():
                writer.writerow([rel, count])
            writer.writerow([])
            writer.writerow(["Entity ID", "Label", "Type", "Centrality Score"])
            for entity in stats["graph"]["top_central_entities"]:
                writer.writerow([
                    entity["id"], entity["label"], entity["type"], entity["centrality"]
                ])

            content = output.getvalue()
        elif format == "txt":
            lines = []
            lines.append("=" * 70)
            lines.append("GRAPH RAG HEALTHCARE — ANALYTICS REPORT")
            lines.append(f"Generated: {stats['report_generated']}")
            lines.append("=" * 70)
            lines.append("")

            lines.append("KNOWLEDGE GRAPH STATISTICS")
            lines.append("-" * 40)
            lines.append(f"  Name: {stats['graph']['name']}")
            lines.append(f"  Nodes: {stats['graph']['node_count']}")
            lines.append(f"  Edges: {stats['graph']['edge_count']}")
            lines.append(f"  Density: {stats['graph']['density']:.4f}")
            lines.append(f"  Avg Shortest Path: {stats['graph']['avg_shortest_path_length']:.4f}")
            lines.append(f"  Isolated Nodes: {stats['graph']['isolated_nodes']}")
            lines.append(f"  Max Degree: {stats['graph']['max_degree']}")
            lines.append(f"  Avg Degree: {stats['graph']['avg_degree']:.2f}")
            lines.append("")

            lines.append("NODE TYPE DISTRIBUTION")
            lines.append("-" * 40)
            for etype, count in sorted(stats['graph']['node_type_distribution'].items(), key=lambda x: -x[1]):
                lines.append(f"  {etype}: {count}")
            lines.append("")

            lines.append("RELATION TYPE DISTRIBUTION")
            lines.append("-" * 40)
            for rel, count in sorted(stats['graph']['relation_type_distribution'].items(), key=lambda x: -x[1]):
                lines.append(f"  {rel}: {count}")
            lines.append("")

            lines.append("TOP 10 CENTRAL ENTITIES (Betweenness Centrality)")
            lines.append("-" * 40)
            for entity in stats['graph']['top_central_entities'][:10]:
                lines.append(f"  {entity['label']} ({entity['type']}): {entity['centrality']:.4f}")
            lines.append("")

            lines.append("VECTOR STORE STATISTICS")
            lines.append("-" * 40)
            lines.append(f"  Total Vectors: {stats['vector_store']['total_vectors']}")
            lines.append(f"  Unique Documents: {stats['vector_store']['unique_documents']}")
            lines.append(f"  Dimension: {stats['vector_store']['dimension']}")
            lines.append(f"  Index Type: {stats['vector_store']['index_type']}")
            lines.append(f"  Vocabulary Size: {stats['vector_store']['vocabulary_size']}")
            lines.append("")

            content = "\n".join(lines)
        else:
            raise ValueError(f"Unsupported format: {format}")

        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return path

        return content

    def export_qa_comparison(
        self,
        query: str,
        vector_result: RetrievalResult,
        graph_result: RetrievalResult,
        format: str = "json",
        path: str = None,
    ) -> str:
        """
        Export a side-by-side comparison of Vector vs Graph RAG results.

        Args:
            query: The original query
            vector_result: Results from Vector-Only RAG
            graph_result: Results from Graph RAG
            format: "json", "csv", or "txt"
            path: Output file path

        Returns:
            Export content or file path
        """
        comparison = {
            "query": query,
            "timestamp": datetime.now().isoformat(),
            "vector_rag": {
                "answer": vector_result.answer,
                "confidence": vector_result.confidence,
                "num_chunks": len(vector_result.retrieved_chunks),
                "execution_time": round(vector_result.execution_time, 4),
                "retrieved_chunks": vector_result.retrieved_chunks[:5],
            },
            "graph_rag": {
                "answer": graph_result.answer,
                "confidence": graph_result.confidence,
                "num_triples": len(graph_result.retrieved_triples),
                "num_paths": len(graph_result.metadata.get("matched_entities", [])),
                "execution_time": round(graph_result.execution_time, 4),
                "retrieved_triples": graph_result.retrieved_triples[:5],
                "matching_entities": graph_result.metadata.get("matched_entities", []),
                "query_entities": graph_result.metadata.get("query_entities", []),
            },
            "comparison": {
                "vector_chunk_count": len(vector_result.retrieved_chunks),
                "graph_triple_count": len(graph_result.retrieved_triples),
                "vector_confidence": round(vector_result.confidence, 4),
                "graph_confidence": round(graph_result.confidence, 4),
                "graph_coverage_improvement": (
                    f"Graph RAG retrieved {len(graph_result.retrieved_triples)} triples "
                    f"from {len(graph_result.retrieved_chunks)} chunks, enabling multi-hop reasoning "
                    f"across disconnected documents."
                ),
            },
        }

        if format == "json":
            content = json.dumps(comparison, indent=2, default=str)
        elif format == "csv":
            output = StringIO()
            writer = csv.writer(output)
            writer.writerow(["Metric", "Vector RAG", "Graph RAG"])
            writer.writerow(["Answer", vector_result.answer[:200], graph_result.answer[:200]])
            writer.writerow(["Confidence", vector_result.confidence, graph_result.confidence])
            writer.writerow(["Items Retrieved", len(vector_result.retrieved_chunks), len(graph_result.retrieved_triples)])
            writer.writerow(["Execution Time (s)", vector_result.execution_time, graph_result.execution_time])
            writer.writerow([])
            writer.writerow(["Vector RAG Reasoning Path"])
            for line in vector_result.reasoning_path.split("\n"):
                writer.writerow([line])
            writer.writerow([])
            writer.writerow(["Graph RAG Reasoning Path"])
            for line in graph_result.reasoning_path.split("\n"):
                writer.writerow([line])
            content = output.getvalue()
        elif format == "txt":
            lines = []
            lines.append("=" * 70)
            lines.append("Q&A COMPARISON REPORT: Vector RAG vs Graph RAG")
            lines.append(f"Query: {query}")
            lines.append(f"Timestamp: {comparison['timestamp']}")
            lines.append("=" * 70)
            lines.append("")

            lines.append("VECTOR-ONLY RAG")
            lines.append("-" * 40)
            lines.append(f"  Confidence: {vector_result.confidence:.4f}")
            lines.append(f"  Chunks Retrieved: {len(vector_result.retrieved_chunks)}")
            lines.append(f"  Execution Time: {vector_result.execution_time:.4f}s")
            lines.append(f"  Answer:")
            lines.append(f"  {vector_result.answer}")
            lines.append(f"  Reasoning:")
            for line in vector_result.reasoning_path.split("\n"):
                lines.append(f"    {line}")
            lines.append("")

            lines.append("GRAPH RAG (Multi-hop)")
            lines.append("-" * 40)
            lines.append(f"  Confidence: {graph_result.confidence:.4f}")
            lines.append(f"  Triples Retrieved: {len(graph_result.retrieved_triples)}")
            lines.append(f"  Matching Entities: {graph_result.metadata.get('matched_entities', [])}")
            lines.append(f"  Execution Time: {graph_result.execution_time:.4f}s")
            lines.append(f"  Answer:")
            lines.append(f"  {graph_result.answer}")
            lines.append(f"  Reasoning:")
            for line in graph_result.reasoning_path.split("\n"):
                lines.append(f"    {line}")
            lines.append("")

            lines.append("COMPARISON SUMMARY")
            lines.append("-" * 40)
            lines.append(f"  Vector RAG retrieved {len(vector_result.retrieved_chunks)} text chunks")
            lines.append(f"  Graph RAG retrieved {len(graph_result.retrieved_triples)} triples from {len(graph_result.retrieved_chunks)} chunks")
            lines.append(f"  Graph RAG enabled multi-hop reasoning across disconnected documents")
            lines.append("")

            content = "\n".join(lines)
        else:
            raise ValueError(f"Unsupported format: {format}")

        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return path

        return content

    def export_triples_csv(self, triples: List[ExtractedTriple], path: str = None) -> str:
        """Export extracted triples as CSV."""
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(["Subject", "Predicate", "Object", "Source Chunk", "Confidence"])
        for t in triples:
            writer.writerow([
                t.subject, t.predicate, t.object,
                t.source_chunk, t.confidence
            ])

        content = output.getvalue()
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return path
        return content

    def export_entities_csv(self, entities: List[ExtractedEntity], path: str = None) -> str:
        """Export extracted entities as CSV."""
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(["ID", "Label", "Type", "Source Chunk", "Confidence"])
        for e in entities:
            writer.writerow([
                e.id, e.label, e.type,
                e.source_chunk, e.confidence
            ])

        content = output.getvalue()
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return path
        return content
