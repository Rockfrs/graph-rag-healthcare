"""
Configuration module for Graph RAG Healthcare System.

Centralizes all configuration parameters including:
- Chunking strategy (size, overlap)
- Embedding parameters
- Graph schema definitions
- LLM backend settings
- Medical entity type definitions
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────────────────
# Base paths
# ─────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CURATED_DIR = DATA_DIR / "curated"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

# Ensure directories exist
for d in [DATA_DIR, RAW_DIR, PROCESSED_DIR, CURATED_DIR, CHECKPOINT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────
# Chunking Strategy
# ─────────────────────────────────────────────────────────
# Chunk size: 512 tokens ≈ 350–400 words ≈ 2000–2500 characters
# Long PDFs (clinical trial reports, full papers) use 512-token chunks
# with 128-token overlap so that entities at boundaries are captured.
#
# Short PDFs (fact sheets, executive briefs) use 256-token chunks
# with 64-token overlap — smaller context windows preserve density.
#
# Images (OCR text) use 512-token chunks since OCR output is
# lower fidelity and larger windows capture more context.
#
# Text files use adaptive chunking: 350-token target with 80-token overlap.
# ─────────────────────────────────────────────────────────
CHUNK_CONFIG = {
    "long_pdf": {
        "chunk_size": 512,      # tokens
        "chunk_overlap": 128,    # tokens
        "separators": ["\n\n", "\n", ". ", "; ", " "],
        "min_chunk_length": 100,  # characters
    },
    "short_pdf": {
        "chunk_size": 256,
        "chunk_overlap": 64,
        "separators": ["\n\n", "\n", ". ", "; ", " "],
        "min_chunk_length": 50,
    },
    "text": {
        "chunk_size": 350,
        "chunk_overlap": 80,
        "separators": ["\n\n", "\n", ". ", "; ", " "],
        "min_chunk_length": 30,
    },
    "image": {
        "chunk_size": 512,
        "chunk_overlap": 128,
        "separators": ["\n\n", "\n", ". ", "; ", " "],
        "min_chunk_length": 100,
    },
}

# ─────────────────────────────────────────────────────────
# Embedding Parameters
# ─────────────────────────────────────────────────────────
# We use TF-IDF vectors via sklearn as the primary embedding strategy
# (no torch/transformers available in the current environment).
# When sentence-transformers or OpenAI is available, the system switches
# to semantic embeddings automatically.
#
# TF-IDF configuration:
# - max_features=2048: limits vocabulary to top 2048 terms by frequency
# - ngram_range=(1,2): captures unigrams and bigrams for better entity matching
# - stop_words='english': removes common words that don't carry meaning
# - sublinear_tf=True: applies log scaling to term frequencies
# ─────────────────────────────────────────────────────────
EMBEDDING_CONFIG = {
    "tfidf": {
        "max_features": 2048,
        "ngram_range": (1, 2),
        "stop_words": "english",
        "sublinear_tf": True,
    },
    # Fallback / premium option
    "sentence_transformer": {
        "model_name": "all-MiniLM-L6-v2",
        "dim": 384,
    },
    "openai": {
        "model": "text-embedding-ada-002",
        "dim": 1536,
    },
}

# ─────────────────────────────────────────────────────────
# Graph Schema
# ─────────────────────────────────────────────────────────
# The graph stores entities as nodes and relationships as edges.
# Each node has:
#   - id: unique identifier (normalized entity name)
#   - label: human-readable name
#   - type: one of DISEASE, DRUG, GENE, PROTEIN, SYMPTOM,
#           CLINICAL_TRIAL, SIDE_EFFECT, MECHANISM, ORGAN, TEST
#   - metadata: source chunk IDs, confidence, aliases
#
# Each edge has:
#   - source: source node ID
#   - target: target node ID
#   - relation: predicate type (e.g., "TREATS", "CAUSES", "INTERACTS_WITH")
#   - weight: confidence score (0.0 - 1.0)
#   - metadata: source chunk, sentence, evidence
# ─────────────────────────────────────────────────────────
GRAPH_SCHEMA = {
    "node_types": [
        "DISEASE",
        "DRUG",
        "GENE",
        "PROTEIN",
        "SYMPTOM",
        "CLINICAL_TRIAL",
        "SIDE_EFFECT",
        "MECHANISM",
        "ORGAN",
        "TEST",
        "PATHWAY",
    ],
    "relation_types": [
        "TREATS",
        "CAUSES",
        "CAUSES_SIDE_EFFECT",
        "INTERACTS_WITH",
        "TARGETS",
        "INHIBITS",
        "ACTIVATES",
        "STUDIED_IN",
        "CONTRAINDICATED_WITH",
        "METABOLIZED_BY",
        "BELONGS_TO_PATHWAY",
        "ASSOCIATED_WITH",
        "HAS_SYMPTOM",
        "PART_OF",
        "REGULATES",
        "EXPRESSED_IN",
        "ALTERED_IN",
    ],
}

# ─────────────────────────────────────────────────────────
# LLM Backend Configuration
# ─────────────────────────────────────────────────────────
# The system tries multiple backends in order:
#   1. OpenAI API (if OPENAI_API_KEY env var is set)
#   2. Ollama (if available at localhost:11434)
#   3. Rule-based local backend (always available)
#
# For entity extraction LLM prompts, see entity_extractor.py
# ─────────────────────────────────────────────────────────
LLM_CONFIG = {
    "openai": {
        "api_key_env": "OPENAI_API_KEY",
        "model": "gpt-4o-mini",
        "max_tokens": 2048,
        "temperature": 0.3,
    },
    "ollama": {
        "base_url": "http://localhost:11434",
        "model": "llama3.2",
        "max_tokens": 2048,
        "temperature": 0.3,
    },
    "rule_based": {
        "enabled": True,
        "confidence_threshold": 0.7,
        "use_nltk_patterns": True,
    },
}

# ─────────────────────────────────────────────────────────
# Multi-hop Reasoning Parameters
# ─────────────────────────────────────────────────────────
REASONING_CONFIG = {
    "max_hops": 3,            # Maximum traversal depth for multi-hop reasoning
    "max_paths": 10,          # Maximum number of paths to explore per query
    "min_edge_weight": 0.3,   # Minimum confidence for including edges in traversal
    "vector_top_k": 15,       # Top-K results from vector search
    "graph_top_k": 10,        # Top-K results from graph traversal
    "context_window": 4096,   # Max tokens for LLM context
}

# ─────────────────────────────────────────────────────────
# Web UI Configuration
# ─────────────────────────────────────────────────────────
UI_CONFIG = {
    "app_title": "GraphRAG Healthcare",
    "app_subtitle": "Multi-Hop Reasoning over Clinical Knowledge Graphs",
    "theme": "light",
    "graph_height": 500,
    "max_upload_size_mb": 50,
    "supported_formats": [".pdf", ".txt", ".png", ".jpg", ".jpeg"],
}

# ─────────────────────────────────────────────────────────
# Medical Entity Type Mappings
# ─────────────────────────────────────────────────────────
# Maps NLTK POS patterns and keywords to entity types
# Used by the rule-based entity extractor
# ─────────────────────────────────────────────────────────

# Healthcare-specific entity keywords for dictionary-based extraction
MEDICAL_ENTITIES = {
    "DRUG": [
        "aspirin", "warfarin", "ibuprofen", "metformin", "lisinopril",
        "atorvastatin", "simvastatin", "amoxicillin", "omeprazole",
        "acetaminophen", "morphine", "insulin", "digoxin", "heparin",
        "enoxaparin", "clopidogrel", "losartan", "metoprolol",
        "carvedilol", "furosemide", "spironolactone", "citalopram",
        "sertraline", "fluoxetine", "bupropion", "naltrexone",
        "acamprosate", "disulfiram", "chlordiazepoxide", "loratadine",
        "cetirizine", "fexofenadine", "prednisone", "prednisolone",
        "hydrocortisone", "celecoxib", "naproxen", "meloxicam",
        "tolcaprofen", "diclofenac", "etoricoxib", "tamoxifen",
        "trastuzumab", "trastuzumab", "pertuzumab", "trastuzumab",
        "erlotinib", "gefitinib", "osimertinib", "crizotinib",
        "crizotinib", "imatinib", "dasatinib", "nilotinib",
        "sunitinib", "sorafenib", "bevacizumab", "bevacizumab",
        "pembrolizumab", "nivolumab", "ipilimumab", "atezolizumab",
        "durvalumab", "avelumab", "duvalumab", "ramucirumab",
        "tremelimumab", "relatlimab", "lashutaserv", "tirzepatide",
        "semaglutide", "liraglutide", "exenatide", "canagliflozin",
        "empagliflozin", "dapagliflozin", "ertugliflozin", "sitagliptin",
        "saxagliptin", "linagliptin", "alogliptin", "repaglinide",
        "nateglinide", "glyburide", "glipizide", "glimepiride",
        "chloroquine", "hydroxychloroquine", "azithromycin", "ceftriaxone",
        "vancomycin", "linezolid", "daptomycin", "meropenem",
        "piperacillin", "tazobactam", "ceftriaxone", "ceftriaxone",
    ],
    "DISEASE": [
        "diabetes", "type 2 diabetes", "type 1 diabetes",
        "hypertension", "high blood pressure",
        "alzheimer's disease", "alzheimer",
        "parkinson's disease", "parkinson",
        "cancer", "breast cancer", "lung cancer",
        "colorectal cancer", "prostate cancer",
        "liver cancer", "kidney cancer",
        "cardiovascular disease", "heart disease",
        "myocardial infarction", "heart attack",
        "stroke", "ischemic stroke", "hemorrhagic stroke",
        "chronic kidney disease", "ckd",
        "chronic obstructive pulmonary disease", "copd",
        "asthma", "chronic asthma",
        "chronic liver disease", "cirrhosis",
        "hepatitis b", "hepatitis c", "hepatitis",
        "inflammatory bowel disease", "crohn's", "ulcerative colitis",
        "rheumatoid arthritis", "arthritis",
        "multiple sclerosis", "ms",
        "depression", "anxiety disorder",
        "schizophrenia", "bipolar disorder",
        "osteoporosis", "arthritis",
        "glaucoma", "macular degeneration",
        "anemia", "thalassemia",
        "sickle cell disease", "thalassemia",
        "huntington's disease",
        "cystic fibrosis",
        "marfan syndrome", "down syndrome",
        "hiv", "aids", "tuberculosis", "malaria",
        "influenza", "flu", "covid-19", "coronavirus",
    ],
    "GENE": [
        "brca1", "brca2", "p53", "tp53", "egfr", "kras",
        "nras", "braf", "her2", "erbb2", "alk", "ros1",
        "egfr", "kdr", "flt1", "flt3", "kit", "pdgfr",
        "atm", "palb2", "chek2", "cdh1", "mlh1", "msh2",
        "msl6", "pml", "rar-alpha", "bcr", "abl1",
        "akt1", "akt2", "mtorc", "pten", "pi3kca",
        "pi3kcb", "mapk1", "mapk3", "src", "yes1",
        "fgt", "fgfr1", "fgfr2", "fgfr3", "fgfr4",
        "vkorc1", "cyp2c9", "cyp2d6", "cyp3a4", "cyp2c19",
        "slc22a1", "tcf7l2", "pparg", "kcnj11", "cdkala1",
        "slc30a8", "kcnq1", "cdk1", "slc30a8", "umod",
        "ren", "agtr1b", "nppa", "nppb", "bdnf",
        "dmd", "cftr", "hfe", "hla", "il6",
        "tnfa", "stat3", "jak2", "mapk14", "atp1a1",
    ],
    "PROTEIN": [
        "insulin", "p53", "amyloid-beta", "tau protein",
        "alpha-synuclein", "huntingtin", "dystrophin",
        "hemoglobin", "myoglobin", "albumin",
        "fibrinogen", "collagen", "elastin",
        "insulin receptor", "epidermal growth factor receptor",
        "tumor necrosis factor", "tnf-alpha", "interleukin",
        "interferon", "cytokine", "chemokine",
        "cyp2c9", "cyp3a4", "cyp2d6", "cyp2c19", "cyp1a2",
        "vkorc1", "vko reductase",
    ],
    "SYMPTOM": [
        "pain", "headache", "fever", "nausea", "vomiting",
        "fatigue", "dizziness", "weakness", "shortness of breath",
        "breathlessness", "chest pain", "palpitations",
        "cough", "wheezing", "sneezing", "runny nose",
        "constipation", "diarrhea", "abdominal pain",
        "joint pain", "muscle pain", "rash", "itching",
        "swelling", "edema", "confusion", "memory loss",
        "tremor", "rigidity", "bradykinesia",
    ],
    "SIDE_EFFECT": [
        "bleeding", "nausea", "vomiting", "diarrhea", "headache",
        "dizziness", "fatigue", "rash", "itching",
        "liver toxicity", "hepatotoxicity", "renal impairment",
        "hypertension", "hypotension", "bradycardia", "tachycardia",
        "arrhythmia", "myelosuppression", "anemia",
        "thrombocytopenia", "leukopenia", "neutropenia",
        "stomatitis", "rash", "pruritus", "dry mouth",
        "weight gain", "weight loss", "swelling",
    ],
    "PATHWAY": [
        "pi3k-akt-mtor pathway", "mapk pathway", "wnt signaling pathway",
        "notch signaling pathway", "jAK-STAT pathway", "jak-stat pathway",
        "hedgehog pathway", "tgf-beta pathway", "nf-kb pathway",
        "apoptosis pathway", "cell cycle pathway", "dna repair pathway",
        "insulin signaling pathway", "mTOR signaling pathway",
        "EGFR signaling pathway", "p53 signaling pathway",
    ],
}

# Relation pattern rules: (pattern_text, relation_type, confidence)
# These patterns are matched against dependency parses or simple sentence patterns
RELATION_PATTERNS = [
    # Drug treats disease
    (r"({drug}).*?\b(?:treats?|therapeutic effect|therapeutic use)\s+(?:of\s+)?({disease})", "TREATS", 0.85),
    (r"({drug}).*?\b(?:used to|indicated for|indicated in|prescribed for)\s+(?:the\s+treatment\s+of\s+)?({disease})", "TREATS", 0.9),
    (r"({drug}).*?\b(?:mechanism of action|works by|acts by|inhibits)\s+(?:the\s+)?({protein_target})", "TARGETS", 0.8),
    # Drug causes side effect
    (r"({drug}).*?\b(?:causes|associated with|leads to|results in|induces)\s+({side_effect})", "CAUSES_SIDE_EFFECT", 0.8),
    (r"({drug}).*?\b(?:may cause|can cause|side effects? include|adverse effects? include)\s+({side_effect})", "CAUSES_SIDE_EFFECT", 0.85),
    # Drug interacts with drug
    (r"({drug1}).*?\b(?:interacts? with|interaction with|contraindicated with)\s+({drug2})", "INTERACTS_WITH", 0.9),
    # Disease causes symptom
    (r"({disease}).*?\b(?:causes|leads to|results in|presents with|manifests as|characterized by)\s+({symptom})", "HAS_SYMPTOM", 0.8),
    # Disease associated with gene
    (r"({disease}).*?\b(?:associated with|linked to|caused by|mutations? in)\s+({gene})", "ASSOCIATED_WITH", 0.85),
    # Drug studied in clinical trial
    (r"({drug}).*?\b(?:studied in|investigated in|tested in|trialed in)\s+({clinical_trial})", "STUDIED_IN", 0.9),
    # Gene associated with disease
    (r"({gene}).*?\b(?:associated with|linked to|mutations? cause|cause)\s+({disease})", "ASSOCIATED_WITH", 0.8),
    # Drug metabolized by enzyme
    (r"({drug}).*?\b(?:metabolized(?:\s+\w+)?\s+by|metabolized via|processed by)\s+({protein})", "METABOLIZED_BY", 0.8),
    # Disease altered in tissue/organ
    (r"({disease}).*?\b(?:affects|alters|impacts|in)\s+({organ})", "AFFECTS_ORGAN", 0.75),
    # Gene expressed in organ
    (r"({gene}).*?\b(?:expressed in|found in|present in)\s+({organ})", "EXPRESSED_IN", 0.75),
    # Drug belongs to class
    (r"({drug}).*?\b(?:belongs to|class of|type of|member of)\s+({mechanism})", "BELONGS_TO_CLASS", 0.7),
    # Disease part of syndrome
    (r"({disease}).*?\b(?:part of|component of|feature of)\s+({disease2})", "PART_OF", 0.7),
]

# ─────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────
def get_env_bool(key: str, default: bool = False) -> bool:
    """Read a boolean environment variable."""
    val = os.environ.get(key, "").strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def get_llm_backend_preference() -> str:
    """Determine which LLM backend to use based on environment."""
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    # Check Ollama
    import urllib.request
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return "ollama"
    except Exception:
        pass
    return "rule_based"
