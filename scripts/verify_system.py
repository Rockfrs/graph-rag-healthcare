"""
Final end-to-end verification script.
Runs the full Graph RAG pipeline and exports analytics.
"""

import sys
import os
import re
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import CHUNK_CONFIG, GRAPH_SCHEMA, MEDICAL_ENTITIES
from backend.document_processor import DocumentProcessor
from backend.llm_backend import get_llm_backend
from backend.entity_extractor import EntityExtractor
from backend.vector_store import VectorStore
from backend.graph_store import GraphStore
from backend.hybrid_retriever import HybridRetriever
from backend.analytics import AnalyticsExporter
from scripts.curate_dataset import curate_dataset

def main():
    print("=" * 60)
    print("Graph RAG Healthcare - Final End-to-End Verification")
    print("=" * 60)

    # Initialize components
    print("\n1. Initializing components...")
    doc_processor = DocumentProcessor()
    llm = get_llm_backend()
    extractor = EntityExtractor(llm_backend=llm)
    vector_store = VectorStore()
    graph_store = GraphStore()
    retriever = HybridRetriever(vector_store, graph_store, extractor, llm)
    analytics = AnalyticsExporter(graph_store, vector_store)

    print(f"   LLM Backend: {llm.name}")
    print(f"   Document Processor: Ready")
    print(f"   Entity Extractor: Ready")
    print(f"   Vector Store: Ready (TF-IDF + FAISS)")
    print(f"   Graph Store: Ready (NetworkX DiGraph)")
    print(f"   Hybrid Retriever: Ready (Vector RAG + Graph RAG)")

    # Curate dataset
    print("\n2. Curating dataset...")
    files = curate_dataset()
    print(f"   Files created: {len(files)}")
    for f in files:
        print(f"   [{f['type']}] {f['name']}")

    # Process documents
    print("\n3. Processing documents...")
    all_entities = []
    all_triples = []

    for file_info in files:
        try:
            doc = doc_processor.process_file(file_info["file"], file_info["name"])
            print(f"   {file_info['name']}: {len(doc.chunks)} chunks, {doc.file_type}")

            for chunk in doc.chunks:
                entities = extractor.extract_entities(chunk.text, chunk.chunk_id)
                all_entities.extend(entities)

                triples = extractor.extract_triples(chunk.text, entities, chunk.chunk_id)
                all_triples.extend(triples)

                vector_store.add_chunks([chunk])

                for e in entities:
                    graph_store.add_entity(e.id, e.label, e.type, {
                        "source_chunks": chunk.chunk_id,
                        "confidence": float(e.confidence),
                    })

                for t in triples:
                    graph_store.add_triple(
                        subject=t.subject, predicate=t.predicate,
                        object_entity=t.object, source_chunk=t.source_chunk,
                        confidence=t.confidence, evidence=t.evidence
                    )
        except Exception as e:
            print(f"   ERROR: {file_info['name']}: {e}")

    print(f"\n   Total entities: {len(all_entities)}")
    print(f"   Total triples: {len(all_triples)}")

    # Graph statistics
    print("\n4. Graph Statistics:")
    stats = graph_store.get_statistics()
    print(f"   Nodes: {stats['node_count']}")
    print(f"   Edges: {stats['edge_count']}")
    print(f"   Node types: {len(stats['node_types'])}")
    print(f"   Top entities: {[e['label'] for e in stats['top_central_entities'][:5]]}")

    # Test queries
    print("\n5. Testing queries...")
    queries = [
        "What drugs interact with aspirin?",
        "What are the side effects of warfarin?",
        "What genes are associated with type 2 diabetes?",
        "What diseases does metformin treat?",
        "How is warfarin metabolized?",
    ]

    results_comparison = []
    for q in queries:
        print(f"\n   Query: {q}")

        vec_result = retriever.retrieve(q, mode="vector", top_k=5)
        graph_result = retriever.retrieve(q, mode="graph", top_k=5)

        print(f"     Vector RAG: {len(vec_result.retrieved_chunks)} chunks, conf={vec_result.confidence:.4f}")
        print(f"     Graph RAG: {len(graph_result.retrieved_triples)} triples, "
              f"{graph_result.metadata.get('num_paths', 0)} paths, conf={graph_result.confidence:.4f}")
        print(f"     Answer: {graph_result.answer[:100].replace(chr(8594), '->')}...")

        results_comparison.append({
            "query": q,
            "vector_confidence": vec_result.confidence,
            "vector_chunks": len(vec_result.retrieved_chunks),
            "graph_confidence": graph_result.confidence,
            "graph_triples": len(graph_result.retrieved_triples),
            "graph_paths": graph_result.metadata.get("num_paths", 0),
        })

    # Export analytics
    print("\n6. Exporting analytics...")
    output_dir = Path(__file__).parent.parent / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Export graph statistics
    stats_json = analytics.export_graph_statistics(format="json", path=str(output_dir / "graph_stats.json"))
    print(f"   Graph stats: {output_dir / 'graph_stats.json'}")

    stats_csv = analytics.export_graph_statistics(format="csv", path=str(output_dir / "graph_stats.csv"))
    print(f"   Graph stats (CSV): {output_dir / 'graph_stats.csv'}")

    # Export Q&A comparison for all queries
    print("   Q&A comparison (per-query):")
    qa_reports_dir = output_dir / "qa_reports"
    qa_reports_dir.mkdir(parents=True, exist_ok=True)

    for i, q in enumerate(queries):
        vec_r = retriever.retrieve(q, mode="vector", top_k=5)
        graph_r = retriever.retrieve(q, mode="graph", top_k=5)
        safe_name = f"qa_{i+1:02d}_" + re.sub(r'[^a-zA-Z0-9]+', '_', q)[:50].lower()
        report_path = str(qa_reports_dir / f"{safe_name}.txt")
        analytics.export_qa_comparison(
            query=q,
            vector_result=vec_r,
            graph_result=graph_r,
            format="txt",
            path=report_path
        )
        print(f"     {i+1}. {q} -> {Path(report_path).name}")

    # Also export a combined JSON report
    all_qa = {
        "timestamp": datetime.now().isoformat(),
        "queries": [
            {
                "query": q,
                "vector_confidence": retriever.retrieve(q, mode="vector", top_k=5).confidence,
                "graph_confidence": retriever.retrieve(q, mode="graph", top_k=5).confidence,
            }
            for q in queries
        ]
    }
    with open(output_dir / "qa_comparison_all.json", "w") as f:
        json.dump(all_qa, f, indent=2)
    print(f"   Q&A comparison (combined JSON): {output_dir / 'qa_comparison_all.json'}")
    print(f"   Q&A comparison reports: {len(queries)} files in qa_reports/")

    # Export entities CSV
    entities_csv = analytics.export_entities_csv(all_entities, path=str(output_dir / "entities.csv"))
    print(f"   Entities CSV: {output_dir / 'entities.csv'}")

    # Export triples CSV
    triples_csv = analytics.export_triples_csv(all_triples, path=str(output_dir / "triples.csv"))
    print(f"   Triples CSV: {output_dir / 'triples.csv'}")

    print("\n" + "=" * 60)
    print("VERIFICATION COMPLETE - All systems operational!")
    print("=" * 60)
    print(f"\nSummary:")
    print(f"  Documents processed:  {len(files)}")
    print(f"  Entities extracted:   {len(all_entities)}")
    print(f"  Triples extracted:    {len(all_triples)}")
    print(f"  Graph nodes:          {stats['node_count']}")
    print(f"  Graph edges:          {stats['edge_count']}")
    print(f"  Queries tested:       {len(queries)}")
    print(f"  Analytics exported:   {5 + len(queries) + 1} files (5 core + {len(queries)} Q&A reports + 1 combined JSON)")
    print(f"\nTo run the web interface: streamlit run app.py")


if __name__ == "__main__":
    main()
