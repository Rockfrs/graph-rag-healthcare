"""
Entity Extractor — extracts structured (Subject, Predicate, Object) triples
from unstructured text in the healthcare domain.

The extractor uses a hybrid approach:

1. **Healthcare Dictionary Lookup**: A curated list of medical entities
   (drugs, diseases, genes, proteins, symptoms, etc.) from config.py
   is matched against text using case-insensitive regex with word boundaries.

2. **Relation Pattern Matching**: Predefined regex patterns capture
   common medical relationships (e.g., "Drug X treats Disease Y").
   Patterns are sourced from config.py RELATION_PATTERNS.

3. **LLM-based Extraction** (when available): When an LLM backend
   (OpenAI/Ollama) is configured, the extractor sends the text
   to the LLM with a structured prompt and parses the response.

4. **Co-occurrence Analysis**: For sentences where no explicit
   relation is stated, the extractor infers relationships based
   on entity co-occurrence and contextual verb patterns.

Chunk Size Impact on Entity Resolution
======================================
- **Long PDFs (512 tokens, 128 overlap)**: Entities at section boundaries
  (e.g., a drug mentioned at the end of one chunk and its target at the
  start of the next) may be missed if overlap is insufficient. The 128-token
  overlap ensures cross-boundary entities are captured in at least one chunk.

- **Short PDFs (256 tokens, 64 overlap)**: Dense information is preserved
  within smaller chunks, reducing noise. The 64-token overlap (25%) ensures
  sentences spanning boundaries are still captured.

- **Text files (350 tokens, 80 overlap)**: Adaptive for news snippets
  where entity density varies. Overlap prevents entity loss in shorter
  texts where a 256-token chunk might be too small.

- **Images (512 tokens, 128 overlap)**: OCR introduces noise (misrecognized
  characters, broken lines). Larger windows and higher overlap compensate
  by providing multiple opportunities for entity matching.

The overlap strategy is critical for multi-hop reasoning: an entity in chunk
N might relate to an entity in chunk N+1, and the overlapping region
ensures both chains can be built.
"""

import re
import logging
import nltk
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict, Counter

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    GRAPH_SCHEMA,
    RELATION_PATTERNS,
    MEDICAL_ENTITIES,
    LLM_CONFIG,
    REASONING_CONFIG,
)
from backend.llm_backend import LLMBackend, RuleBasedBackend, get_llm_backend

logger = logging.getLogger(__name__)


@dataclass
class ExtractedEntity:
    """A single extracted entity from text."""
    id: str               # Unique identifier (normalized name)
    label: str            # Human-readable name
    type: str             # Entity type (DRUG, DISEASE, etc.)
    source_chunk: str     # Chunk ID where entity was found
    source_text: str      # Exact text span
    confidence: float     # Extraction confidence (0.0 - 1.0)
    char_start: int = -1  # Character start in chunk
    char_end: int = -1    # Character end in chunk


@dataclass
class ExtractedTriple:
    """A single (Subject, Predicate, Object) triple."""
    subject: str          # Subject entity ID
    predicate: str        # Relation type
    object: str           # Object entity ID
    source_chunk: str     # Chunk ID where triple was found
    confidence: float     # Extraction confidence (0.0 - 1.0)
    evidence: str = ""    # Source text supporting the triple


class EntityExtractor:
    """
    Extracts entities and relation triples from text chunks.

    Uses a multi-strategy approach combining dictionary lookup,
    pattern matching, and optional LLM-based extraction.

    The extractor maintains entity normalization maps to merge
    duplicate mentions (e.g., "Myocardial Infarction" and "Heart Attack"
    both map to "myocardial_infarction").
    """

    # Entity type aliases for normalization
    ENTITY_ALIASES = {
        "myocardial infarction": "myocardial_infarction",
        "heart attack": "myocardial_infarction",
        "mi": "myocardial_infarction",
        "high blood pressure": "hypertension",
        "htn": "hypertension",
        "chronic obstructive pulmonary disease": "copd",
        "chronic obstructive pulmonary disease (copd)": "copd",
        "type 2 diabetes mellitus": "type_2_diabetes",
        "type 2 diabetes": "type_2_diabetes",
        "type 1 diabetes mellitus": "type_1_diabetes",
        "type 1 diabetes": "type_1_diabetes",
        "alzheimer disease": "alzheimers_disease",
        "alzheimer's disease": "alzheimers_disease",
        "parkinson disease": "parkinsons_disease",
        "parkinson's disease": "parkinsons_disease",
        "chronic kidney disease": "ckd",
    }

    # Regex patterns for medical abbreviations and complex terms
    ABBREVIATION_PATTERNS = {
        "DISEASE": [
            r'\bchronic obstructive pulmonary disease\s*\(?copd\)?',
            r'\bchronic kidney disease\s*\(?ckd\)?',
        ],
        "DRUG": [
            r'\b(?:hydroxycholoroquine|hydroxychloroquine)',
        ],
    }

    # POS patterns for noun phrase extraction (fallback when dictionaries miss)
    # Pattern: Optional adjective(s) + Noun(s)
    NP_PATTERN = r'<JJ.*>*<NN.*>+'

    def __init__(self, llm_backend: Optional[LLMBackend] = None, config: Optional[Dict] = None):
        """
        Initialize the entity extractor.

        Args:
            llm_backend: Optional LLM backend for enhanced extraction.
                        If None, uses RuleBasedBackend.
            config: Optional configuration overrides.
        """
        self.llm_backend = llm_backend or get_llm_backend()
        self.config = config or {}

        self.rule_based = isinstance(self.llm_backend, RuleBasedBackend)

        # Build normalized entity index
        self._entity_index = self._build_entity_index()

        # Track extracted entities for deduplication
        self._entity_cache: Dict[str, ExtractedEntity] = {}

        # Track extracted triples
        self._triples: List[ExtractedTriple] = []

        # Noun phrase extractor (NLTK-based)
        self._np_chunker = None
        self._setup_np_chunker()

    def _build_entity_index(self) -> Dict[str, Set[str]]:
        """
        Build a normalized index mapping entity type to set of entity strings.

        Returns a dict like: {"DRUG": {"aspirin", "warfarin", ...}, ...}
        """
        index = {}
        for etype, keywords in MEDICAL_ENTITIES.items():
            index[etype] = set()
            for kw in keywords:
                normalized = kw.lower().strip()
                index[etype].add(normalized)
        return index

    def _setup_np_chunker(self):
        """Set up NLTK noun phrase chunker."""
        try:
            import nltk
            from nltk.chunk import RegexpParser
            from nltk.tokenize import word_tokenize, sent_tokenize
            from nltk.tag import pos_tag

            # Pattern: optional determiner/adjective + noun phrase
            self._np_pattern = r'NP: {<DT>?<JJ.*>*<NN.*>+}'
            self._np_chunker = RegexpParser(self._np_pattern)
            self._word_tokenize = word_tokenize
            self._sent_tokenize = sent_tokenize
            self._pos_tag = pos_tag
            logger.info("EntityExtractor: NP chunker initialized")
        except Exception as e:
            logger.warning(f"EntityExtractor: Cannot set up NP chunker: {e}")

    def extract_entities(self, text: str, source_chunk: str, min_confidence: float = 0.5) -> List[ExtractedEntity]:
        """
        Extract all medical entities from a text chunk.

        Uses dictionary-based matching and pattern extraction:
        1. Match against healthcare entity dictionaries
        2. Find medical abbreviations and compound terms
        3. Extract noun phrases as candidate entities (for entities not in dictionaries)

        Args:
            text: Input text
            source_chunk: ID of the source chunk
            min_confidence: Minimum confidence threshold

        Returns:
            List of ExtractedEntity objects
        """
        entities = []
        text_lower = text.lower()

        # Step 1: Dictionary-based entity matching
        for etype, keywords in self._entity_index.items():
            for kw in keywords:
                # Use word boundary matching
                pattern = r'\b' + re.escape(kw) + r'\b'
                for match in re.finditer(pattern, text_lower):
                    original_text = text[match.start():match.end()]
                    entity_id = self._normalize_entity_name(kw)

                    # Get canonical (original case) from matched text
                    entity_label = original_text.strip()

                    entities.append(ExtractedEntity(
                        id=entity_id,
                        label=entity_label,
                        type=etype,
                        source_chunk=source_chunk,
                        source_text=original_text,
                        confidence=0.95,  # High confidence for dictionary matches
                        char_start=match.start(),
                        char_end=match.end(),
                    ))

        # Step 2: Noun phrase extraction for entities not in dictionary
        np_entities = self._extract_noun_phrases(text, source_chunk)
        for np_entity in np_entities:
            # Only add if not already found by dictionary lookup
            if not any(
                np_entity.id == e.id and np_entity.type == e.type
                for e in entities
            ):
                entities.append(np_entity)

        # Step 3: Deduplicate
        seen_ids = set()
        unique_entities = []
        for e in entities:
            key = (e.id, e.type)
            if key not in seen_ids:
                seen_ids.add(key)
                unique_entities.append(e)

        return unique_entities

    def _extract_noun_phrases(self, text: str, source_chunk: str) -> List[ExtractedEntity]:
        """
        Extract noun phrases as candidate entities using NLTK POS tagging.

        This is a fallback for entities not in our dictionary.
        Only extracts noun phrases that look like they could be medical entities
        (e.g., contain medical-sounding words).
        """
        if not self._np_chunker:
            return []

        entities = []

        try:
            sentences = self._sent_tokenize(text)
            for sent in sentences:
                tokens = self._word_tokenize(sent)
                pos_tags = self._pos_tag(tokens)

                # Parse and extract noun phrases
                tree = self._np_chunker.parse(pos_tags)

                for subtree in tree:
                    if isinstance(subtree, nltk.Tree) and subtree.label() == 'NP':
                        np_words = [word for word, pos in subtree.leaves()]
                        np_text = ' '.join(np_words)

                        # Basic filtering: skip if too short or starts with common non-entity words
                        if len(np_text) < 3 or len(np_words) > 6:
                            continue
                        if np_words[0].lower() in ('the', 'a', 'an', 'this', 'that', 'these', 'those'):
                            continue

                        # Filter: skip NP chunks that contain verb-like words
                        # (NLTK POS tagger sometimes misclassifies words like "acts" as nouns)
                        verb_like = {'acts', 'act', 'acts', 'is', 'are', 'was', 'were', 'have', 'has', 'had'}
                        if any(w.lower() in verb_like for w in np_words):
                            continue

                        # Check if it might be a medical entity
                        np_lower = np_text.lower()
                        np_type = self._classify_noun_phrase(np_lower)

                        if np_type:
                            entity_id = self._normalize_entity_name(np_lower)
                            entities.append(ExtractedEntity(
                                id=entity_id,
                                label=np_text,
                                type=np_type,
                                source_chunk=source_chunk,
                                source_text=np_text,
                                confidence=0.6,  # Lower confidence for inferred entities
                            ))
        except Exception as e:
            logger.debug(f"NP extraction error: {e}")

        return entities

    def _classify_noun_phrase(self, np_text: str) -> Optional[str]:
        """Classify a noun phrase into a medical entity type."""
        # Check against known medical word patterns
        medical_indicators = {
            "DRUG": ["inhibitor", "tablet", "capsule", "treatment", "therapy", "solution",
                     "-mab", "-nib", "-vir", "-ciclib", "hcl", "sodium", "calcium"],
            "DISEASE": ["disease", "disorder", "syndrome", "condition", "infection",
                       "deficiency", "anemia", "deficiency"],
            "GENE": ["gene", "protein", "receptor", "enzyme"],
            "SYMPTOM": ["pain", "syndrome", "disorder"],
            "TEST": ["test", "scan", "assay", "analysis", "level"],
        }

        for etype, indicators in medical_indicators.items():
            for indicator in indicators:
                if indicator in np_text:
                    return etype
        return None

    def extract_triples(
        self,
        text: str,
        entities: List[ExtractedEntity],
        source_chunk: str,
    ) -> List[ExtractedTriple]:
        """
        Extract (Subject, Predicate, Object) triples from text.

        Uses multiple strategies:
        1. LLM-based extraction (when LLM backend is available)
        2. Relation pattern matching (regex-based, always available)
        3. Co-occurrence analysis (inference for implicit relations)

        Args:
            text: Source text
            entities: Pre-extracted entities from the same chunk
            source_chunk: Chunk ID

        Returns:
            List of ExtractedTriple objects
        """
        triples = []

        # Strategy 1: LLM-based extraction (if available and not rule-based only)
        if not self.rule_based:
            llm_triples = self._extract_triples_llm(text, entities, source_chunk)
            triples.extend(llm_triples)
        else:
            # Strategy 2: Pattern-based extraction
            pattern_triples = self._extract_triples_patterns(text, entities, source_chunk)
            triples.extend(pattern_triples)

            # Strategy 3: Co-occurrence-based extraction
            cooccur_triples = self._extract_triples_cooccurrence(text, entities, source_chunk)
            triples.extend(cooccur_triples)

        # Deduplicate triples
        seen = set()
        unique_triples = []
        for t in triples:
            key = (t.subject, t.predicate, t.object)
            if key not in seen:
                seen.add(key)
                unique_triples.append(t)

        return unique_triples

    def _extract_triples_llm(
        self,
        text: str,
        entities: List[ExtractedEntity],
        source_chunk: str,
    ) -> List[ExtractedTriple]:
        """Extract triples using the LLM backend."""
        triples = []

        try:
            prompt = self.llm_backend.extract_triples_prompt(text)
            response = self.llm_backend.generate(prompt, max_tokens=2048, temperature=0.3)

            # Parse the response - expected format: (Subject, Predicate, Object)
            for line in response.text.strip().split('\n'):
                line = line.strip()
                if line.startswith('(') and line.endswith(')'):
                    # Parse: (Subject, Predicate, Object)
                    content = line[1:-1]
                    parts = [p.strip() for p in content.split(', ', 2)]
                    if len(parts) == 3:
                        subj, pred, obj = parts
                        subj_id = self._normalize_entity_name(subj.lower())
                        obj_id = self._normalize_entity_name(obj.lower())
                        triples.append(ExtractedTriple(
                            subject=subj_id,
                            predicate=pred.upper(),
                            object=obj_id,
                            source_chunk=source_chunk,
                            confidence=0.85,
                            evidence=line,
                        ))
        except Exception as e:
            logger.warning(f"LLM triple extraction failed: {e}")
            # Fall back to pattern-based extraction
            triples = self._extract_triples_patterns(text, entities, source_chunk)

        return triples

    def _extract_triples_patterns(
        self,
        text: str,
        entities: List[ExtractedEntity],
        source_chunk: str,
    ) -> List[ExtractedTriple]:
        """Extract triples using relation pattern matching."""
        triples = []
        text_lower = text.lower()

        # Build entity lookup for this text
        entity_texts = {}  # normalized_name -> original_text
        for e in entities:
            entity_texts[e.id] = e.label

        # Apply each relation pattern
        for pattern_str, rel_type, confidence in RELATION_PATTERNS:
            # Replace placeholders with entity lists
            formatted_pattern = self._build_relation_regex(pattern_str, entity_texts)

            try:
                matches = re.finditer(formatted_pattern, text_lower, re.IGNORECASE)
                for match in matches:
                    groups = match.groups()
                    if len(groups) >= 2:
                        subj_raw = groups[0]
                        obj_raw = groups[1]

                        subj_id = self._normalize_entity_name(subj_raw.strip().lower())
                        obj_id = self._normalize_entity_name(obj_raw.strip().lower())

                        # Find source text for evidence
                        evidence = text[match.start():match.end()].strip()

                        triples.append(ExtractedTriple(
                            subject=subj_id,
                            predicate=rel_type,
                            object=obj_id,
                            source_chunk=source_chunk,
                            confidence=confidence,
                            evidence=evidence,
                        ))
            except re.error as e:
                logger.debug(f"Pattern regex error: {e}")

        return triples

    def _build_relation_regex(self, pattern_str: str, entity_texts: Dict) -> str:
        """Build a regex from a relation pattern template."""
        # Map entity type placeholders to their actual regex patterns
        # For pattern matching, we use generic entity patterns
        # plus specific medical terms
        etype_patterns = {
            "drug": self._build_entity_regex("DRUG", entity_texts),
            "drug1": self._build_entity_regex("DRUG", entity_texts),
            "drug2": self._build_entity_regex("DRUG", entity_texts),
            "disease": self._build_entity_regex("DISEASE", entity_texts),
            "disease2": self._build_entity_regex("DISEASE", entity_texts),
            "gene": self._build_entity_regex("GENE", entity_texts),
            "protein": self._build_entity_regex("PROTEIN", entity_texts),
            "protein_target": self._build_entity_regex("PROTEIN", entity_texts),
            "symptom": self._build_entity_regex("SYMPTOM", entity_texts),
            "side_effect": self._build_entity_regex("SIDE_EFFECT", entity_texts),
            "clinical_trial": r'[a-z0-9\-_]+(?:\s+[a-z0-9\-_]+){0,5}',
            "organ": r'(?:liver|lung|kidney|brain|heart|intestine|stomach|colon|breast|pancreas|bone|marrow|brain)',
            "mechanism": r'(?:inhibition|inhibitor|activator|activation|bind|binding|modulator)',
        }

        # Replace all {placeholder} patterns with their regex equivalents
        result = pattern_str
        for placeholder, regex in etype_patterns.items():
            # Handle both ({placeholder}) and {{placeholder}} formats
            result = result.replace("({" + placeholder + "})", "(" + regex + ")")
            result = result.replace("{" + placeholder + "}", regex)

        return result

    def _build_entity_regex(self, etype: str, entity_texts: Dict) -> str:
        """Build a regex pattern that matches entities of a given type."""
        keywords = self._entity_index.get(etype, set())
        if not keywords:
            return r'[a-z][a-z\-_]+(?:\s+[a-z][a-z\-_]+){0,3}'

        # Escape and sort by length (longer first for matching)
        escaped = sorted([re.escape(k) for k in keywords], key=len, reverse=True)
        return '|'.join(escaped) if escaped else r'[a-z][a-z\-_]+'

    def _extract_triples_cooccurrence(
        self,
        text: str,
        entities: List[ExtractedEntity],
        source_chunk: str,
    ) -> List[ExtractedTriple]:
        """
        Extract triples based on entity co-occurrence within sentences.

        This is a fallback that infers relationships when no explicit
        relation pattern matches. It uses verbs in the sentence to
        determine the relationship type.
        """
        triples = []

        try:
            import nltk
            sentences = nltk.sent_tokenize(text) if self._np_chunker else re.split(r'[.!?]+\s+', text)
        except:
            sentences = re.split(r'[.!?]+\s+', text)

        # Group entities by type
        entities_by_type = defaultdict(list)
        for e in entities:
            entities_by_type[e.type].append(e)

        for sent in sentences:
            sent_lower = sent.lower()

            # Find entities mentioned in this sentence
            sent_entities = []
            for e in entities:
                if e.label.lower() in sent_lower or e.id in sent_lower:
                    sent_entities.append(e)

            # Extract verb keywords for relation classification
            relation_verbs = self._extract_relation_verbs(sent_lower)

            # Generate co-occurrence triples
            drugs = [e for e in sent_entities if e.type == "DRUG"]
            diseases = [e for e in sent_entities if e.type == "DISEASE"]
            symptoms = [e for e in sent_entities if e.type == "SYMPTOM"]
            side_effects = [e for e in sent_entities if e.type == "SIDE_EFFECT"]
            genes = [e for e in sent_entities if e.type == "GENE"]

            for drug in drugs:
                for disease in diseases:
                    if "treat" in sent_lower or "therapy" in sent_lower or "indicate" in sent_lower:
                        triples.append(ExtractedTriple(
                            subject=drug.id,
                            predicate="TREATS",
                            object=disease.id,
                            source_chunk=source_chunk,
                            confidence=0.6,
                            evidence=sent[:200],
                        ))
                    elif "prevent" in sent_lower or "prophylaxis" in sent_lower:
                        triples.append(ExtractedTriple(
                            subject=drug.id,
                            predicate="PREVENTS",
                            object=disease.id,
                            source_chunk=source_chunk,
                            confidence=0.6,
                            evidence=sent[:200],
                        ))

                for se in side_effects:
                    if "side effect" in sent_lower or "adverse" in sent_lower or "reaction" in sent_lower:
                        triples.append(ExtractedTriple(
                            subject=drug.id,
                            predicate="CAUSES_SIDE_EFFECT",
                            object=se.id,
                            source_chunk=source_chunk,
                            confidence=0.6,
                            evidence=sent[:200],
                        ))
                    elif "cause" in sent_lower or "induce" in sent_lower:
                        triples.append(ExtractedTriple(
                            subject=drug.id,
                            predicate="CAUSES_SIDE_EFFECT",
                            object=se.id,
                            source_chunk=source_chunk,
                            confidence=0.55,
                            evidence=sent[:200],
                        ))

                for drug2 in drugs:
                    if drug.id != drug2.id:
                        if "interact" in sent_lower or "contraind" in sent_lower or "combination" in sent_lower:
                            triples.append(ExtractedTriple(
                                subject=drug.id,
                                predicate="INTERACTS_WITH",
                                object=drug2.id,
                                source_chunk=source_chunk,
                                confidence=0.6,
                                evidence=sent[:200],
                            ))

            for disease in diseases:
                for symptom in symptoms:
                    if "symptom" in sent_lower or "present" in sent_lower or "manifest" in sent_lower:
                        triples.append(ExtractedTriple(
                            subject=disease.id,
                            predicate="HAS_SYMPTOM",
                            object=symptom.id,
                            source_chunk=source_chunk,
                            confidence=0.6,
                            evidence=sent[:200],
                        ))

                for gene in genes:
                    if "gene" in sent_lower or "mutation" in sent_lower or "genetic" in sent_lower or "associate" in sent_lower:
                        triples.append(ExtractedTriple(
                            subject=disease.id,
                            predicate="ASSOCIATED_WITH",
                            object=gene.id,
                            source_chunk=source_chunk,
                            confidence=0.6,
                            evidence=sent[:200],
                        ))
                        triples.append(ExtractedTriple(
                            subject=gene.id,
                            predicate="ASSOCIATED_WITH",
                            object=disease.id,
                            source_chunk=source_chunk,
                            confidence=0.6,
                            evidence=sent[:200],
                        ))

        return triples

    def _extract_relation_verbs(self, text: str) -> List[str]:
        """Extract verbs that indicate relationships."""
        verbs = []
        verb_patterns = [
            "treat", "treated", "treats", "treating",
            "cause", "caused", "causes", "causing",
            "interact", "interacted", "interacts", "interacting",
            "associate", "associated", "associates", "associating",
            "target", "targeted", "targets", "targeting",
            "inhibit", "inhibited", "inhibits", "inhibiting",
            "activate", "activated", "activates", "activating",
            "study", "studied", "studies", "studying",
            "prevent", "prevented", "prevents", "preventing",
            "bind", "bound", "binds", "binding",
            "metabolize", "metabolized", "metabolizes", "metabolizing",
        ]
        for v in verb_patterns:
            if v in text:
                verbs.append(v)
        return verbs

    def _normalize_entity_name(self, name: str) -> str:
        """
        Normalize an entity name to a canonical ID.

        - Lowercases
        - Removes special characters
        - Applies aliases (e.g., "heart attack" -> "myocardial_infarction")
        - Replaces spaces with underscores
        """
        name = name.strip().lower()

        # Apply aliases
        if name in self.ENTITY_ALIASES:
            return self.ENTITY_ALIASES[name]

        # Normalize: replace spaces with underscores, remove special chars
        name = re.sub(r'[^a-z0-9\s]', '', name)
        name = re.sub(r'\s+', '_', name)
        return name

    def extract_from_documents(
        self,
        documents: List[Any],  # List of ProcessedDocument
    ) -> Tuple[List[ExtractedEntity], List[ExtractedTriple]]:
        """
        Extract entities and triples from a batch of processed documents.

        This is the main entry point for the full extraction pipeline.

        Args:
            documents: List of ProcessedDocument objects from DocumentProcessor

        Returns:
            Tuple of (entities, triples)
        """
        all_entities = []
        all_triples = []

        for doc in documents:
            for chunk in doc.chunks:
                # Extract entities
                entities = self.extract_entities(chunk.text, chunk.chunk_id)
                all_entities.extend(entities)

                # Extract triples
                triples = self.extract_triples(chunk.text, entities, chunk.chunk_id)
                all_triples.extend(triples)

        logger.info(f"Extraction complete: {len(all_entities)} entities, {len(all_triples)} triples")
        return all_entities, all_triples

    def get_entity_statistics(self, entities: List[ExtractedEntity]) -> Dict[str, Any]:
        """Compute statistics about extracted entities."""
        type_counts = Counter(e.type for e in entities)
        return {
            "total_entities": len(entities),
            "by_type": dict(type_counts),
            "unique_entities": len(set(e.id for e in entities)),
            "avg_confidence": sum(e.confidence for e in entities) / len(entities) if entities else 0,
        }

    def get_triple_statistics(self, triples: List[ExtractedTriple]) -> Dict[str, Any]:
        """Compute statistics about extracted triples."""
        pred_counts = Counter(t.predicate for t in triples)
        return {
            "total_triples": len(triples),
            "by_predicate": dict(pred_counts),
            "avg_confidence": sum(t.confidence for t in triples) / len(triples) if triples else 0,
            "unique_subjects": len(set(t.subject for t in triples)),
            "unique_objects": len(set(t.object for t in triples)),
        }
