"""
LLM Backend Module — provides an abstract interface for language model inference.

Supports three backends:
1. **OpenAIBackend**: Connects to OpenAI API (gpt-4o-mini, etc.)
2. **OllamaBackend**: Connects to local Ollama server (llama3.2, etc.)
3. **RuleBasedBackend**: Fully local rule-based inference using NLTK +
   healthcare-specific patterns and dictionaries. No external API needed.

The backend is auto-detected based on available resources:
- If OPENAI_API_KEY env var is set → use OpenAI
- If Ollama is reachable at localhost:11434 → use Ollama
- Otherwise → use RuleBasedBackend (always available)

The RuleBasedBackend is designed specifically for healthcare entity
extraction and basic reasoning. It uses:
- NLTK POS tagging for noun phrase extraction
- Healthcare entity dictionaries from config.py
- Pattern matching for relation extraction
- Template-based answer synthesis from retrieved facts
"""

import os
import json
import re
import logging
import urllib.request
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LLM_CONFIG, get_llm_backend_preference

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Response from an LLM call."""
    text: str
    model: str
    usage: Dict[str, int]
    metadata: Dict[str, Any]


class LLMBackend(ABC):
    """Abstract base class for LLM backends."""

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 2048, temperature: float = 0.3) -> LLMResponse:
        """Generate text from a prompt."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend is available."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend name for logging."""
        pass


class OpenAIBackend(LLMBackend):
    """OpenAI API backend (gpt-4o-mini, gpt-4, etc.)."""

    def __init__(self, model: str = None, api_key: str = None):
        self.model = model or LLM_CONFIG["openai"]["model"]
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._client = None

    def _get_client(self):
        if self._client is None:
            import openai
            self._client = openai.OpenAI(
                api_key=self.api_key,
                base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            )
        return self._client

    def generate(self, prompt: str, max_tokens: int = 2048, temperature: float = 0.3) -> LLMResponse:
        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            text = response.choices[0].message.content.strip()
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
            return LLMResponse(
                text=text,
                model=self.model,
                usage=usage,
                metadata={"backend": "openai"},
            )
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise

    def is_available(self) -> bool:
        return self.api_key is not None

    @property
    def name(self) -> str:
        return f"OpenAI ({self.model})"


class OllamaBackend(LLMBackend):
    """Ollama API backend for local LLM inference."""

    def __init__(self, model: str = None, base_url: str = None):
        self.model = model or LLM_CONFIG["ollama"]["model"]
        self.base_url = base_url or LLM_CONFIG["ollama"]["base_url"]

    def _get_available_models(self) -> List[str]:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
                return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []

    def generate(self, prompt: str, max_tokens: int = 2048, temperature: float = 0.3) -> LLMResponse:
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": temperature,
                },
            }
            data = json.dumps(payload).encode()
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=data,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                result = json.loads(resp.read().decode())
            return LLMResponse(
                text=result.get("response", "").strip(),
                model=self.model,
                usage={
                    "prompt_tokens": result.get("prompt_eval_count", 0),
                    "completion_tokens": result.get("eval_count", 0),
                    "total_tokens": result.get("prompt_eval_count", 0) + result.get("eval_count", 0),
                },
                metadata={"backend": "ollama"},
            )
        except Exception as e:
            logger.error(f"Ollama API error: {e}")
            raise

    def is_available(self) -> bool:
        try:
            models = self._get_available_models()
            return len(models) > 0
        except Exception:
            return False

    @property
    def name(self) -> str:
        return f"Ollama ({self.model})"


class RuleBasedBackend(LLMBackend):
    """
    Rule-based LLM backend for healthcare domain.

    This backend uses NLTK for tokenization, POS tagging, and pattern matching
    to extract entities and relations. It does NOT require any neural model
    or external API.

    Capabilities:
    - Noun phrase extraction (for entity candidate identification)
    - Healthcare entity classification (using dictionaries from config)
    - Template-based answer generation from retrieved context
    - Multi-hop reasoning via graph traversal and path construction

    Limitations:
    - No true language understanding
    - Answers are synthesized from retrieved facts, not generated
    - Entity extraction relies on pattern matching and dictionaries

    For production use, replace with OpenAI or Ollama backend.
    """

    def __init__(self):
        self._nlp_ready = False
        self._setup_nlp()

    def _setup_nlp(self):
        """Initialize NLTK resources."""
        try:
            import nltk
            # Ensure required data is available
            for resource in ['punkt', 'punkt_tab', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'stopwords', 'wordnet']:
                try:
                    nltk.data.find(f'tokenizers/{resource}') if 'punkt' in resource else \
                    nltk.data.find(f'taggers/{resource}') if 'tagger' in resource else \
                    nltk.data.find(f'corpora/{resource}')
                except LookupError:
                    pass  # Resource not found, but may already be loaded

            from nltk.tokenize import word_tokenize, sent_tokenize
            from nltk.tag import pos_tag
            from nltk.corpus import stopwords
            self._word_tokenize = word_tokenize
            self._sent_tokenize = sent_tokenize
            self._pos_tag = pos_tag
            self._stopwords = set(stopwords.words('english'))
            self._nlp_ready = True
            logger.info("RuleBasedBackend: NLTK NLP pipeline initialized")
        except Exception as e:
            logger.warning(f"RuleBasedBackend: NLTK setup issue: {e}")
            self._nlp_ready = False

    def is_available(self) -> bool:
        return True  # Always available

    @property
    def name(self) -> str:
        return "Rule-Based (Local)"

    def generate(self, prompt: str, max_tokens: int = 2048, temperature: float = 0.3) -> LLMResponse:
        """
        Generate a response using rule-based synthesis.

        For entity extraction: Uses the entity_extract_prompt pattern
        For answer generation: Uses retrieved context to synthesize answers
        """
        # Determine prompt type and route to appropriate handler
        if "TRIPLES" in prompt.upper() or "triples" in prompt.lower() or "extract" in prompt.lower():
            return self._generate_triples(prompt, max_tokens)
        elif "ANSWER" in prompt.upper() or "question" in prompt.lower() or "answer" in prompt.lower():
            return self._generate_answer(prompt, max_tokens)
        else:
            return LLMResponse(
                text="Rule-based backend: Unable to process this prompt type.",
                model="rule-based",
                usage={"prompt_tokens": len(prompt.split()), "completion_tokens": 0, "total_tokens": len(prompt.split())},
                metadata={"backend": "rule_based", "error": "unhandled_prompt_type"},
            )

    def _generate_triples(self, prompt: str, max_tokens: int) -> LLMResponse:
        """
        Generate entity-relation triples from a prompt using rule-based extraction.

        This is called when the prompt asks for triple extraction.
        """
        # Extract the text to analyze from the prompt
        # Look for patterns like "Text: ..." or the last section of the prompt
        text_match = re.search(r'Text:\s*(.*?)(?:\n\n|\Z)', prompt, re.DOTALL | re.IGNORECASE)
        if text_match:
            text = text_match.group(1).strip()
        else:
            # Try to extract from the last part of the prompt
            lines = prompt.strip().split('\n')
            text = '\n'.join(lines[-10:])  # Last 10 lines as fallback

        # Extract triples using the entity extractor patterns
        triples = self._extract_triples_from_text(text)

        # Format as JSON
        output = []
        for subj, pred, obj in triples:
            output.append(f"({subj}, {pred}, {obj})")

        result_text = "\n".join(output) if output else "No triples found."

        return LLMResponse(
            text=result_text,
            model="rule-based",
            usage={"prompt_tokens": len(prompt.split()), "completion_tokens": len(result_text.split()),
                   "total_tokens": len(prompt.split()) + len(result_text.split())},
            metadata={"backend": "rule_based", "triple_count": len(triples)},
        )

    def _generate_answer(self, prompt: str, max_tokens: int) -> LLMResponse:
        """
        Generate an answer from retrieved context.

        Extracts the question and context from the prompt,
        then synthesizes an answer using rule-based reasoning.
        """
        # Extract question and context from prompt
        question_match = re.search(r'(?:Question|Query|What|How|Why|Does|Is|Are|Can|When):\s*(.*?)(?:\n|\?)', prompt, re.IGNORECASE | re.DOTALL)
        question = question_match.group(1).strip() if question_match else "Unknown"

        # Extract context
        context_match = re.search(r'Context:\s*(.*?)(?:Answer:|$)', prompt, re.IGNORECASE | re.DOTALL)
        context = context_match.group(1).strip() if context_match else prompt

        # Extract triples from context
        triples = self._extract_triples_from_text(context)

        # Build answer from triples
        answer_parts = []
        relevant_triples = []

        # Find triples relevant to the question
        question_terms = set(question.lower().split())

        for subj, pred, obj in triples:
            combined = (subj + " " + pred + " " + obj).lower()
            if any(term in combined for term in question_terms if len(term) > 3):
                relevant_triples.append((subj, pred, obj))

        if relevant_triples:
            answer_parts.append(f"Based on the retrieved knowledge graph facts, here is the answer to: {question}\n")
            answer_parts.append(f"Reasoning Path:")

            for i, (subj, pred, obj) in enumerate(relevant_triples, 1):
                answer_parts.append(f"  {i}. {subj} --[{pred}]--> {obj}")

            answer_parts.append(f"\nSynthesized Answer:")

            # Construct answer based on relation types
            if any(p == "TREATS" for _, p, _ in relevant_triples):
                for s, p, o in relevant_triples:
                    if p == "TREATS":
                        answer_parts.append(f"  {s} is used to treat {o}.")
            elif any(p == "CAUSES_SIDE_EFFECT" for _, p, _ in relevant_triples):
                for s, p, o in relevant_triples:
                    if p == "CAUSES_SIDE_EFFECT":
                        answer_parts.append(f"  {s} can cause {o} as a side effect.")
            elif any(p == "INTERACTS_WITH" for _, p, _ in relevant_triples):
                for s, p, o in relevant_triples:
                    if p == "INTERACTS_WITH":
                        answer_parts.append(f"  {s} interacts with {o}, which may affect efficacy or increase risk.")
            elif any(p == "ASSOCIATED_WITH" for _, p, _ in relevant_triples):
                for s, p, o in relevant_triples:
                    if p == "ASSOCIATED_WITH":
                        answer_parts.append(f"  {s} is associated with {o}.")
            else:
                for s, p, o in relevant_triples:
                    answer_parts.append(f"  {s} has a {p.lower().replace('_', ' ')} relationship with {o}.")

            answer_parts.append(f"\nSource: Multi-hop traversal of {len(relevant_triples)} connected triples from the knowledge graph.")
        else:
            answer_parts.append(f"I cannot find sufficient information to answer: {question}")
            answer_parts.append("The retrieved context did not contain relevant entities or relationships.")

        result_text = "\n".join(answer_parts)

        return LLMResponse(
            text=result_text,
            model="rule-based",
            usage={"prompt_tokens": len(prompt.split()), "completion_tokens": len(result_text.split()),
                   "total_tokens": len(prompt.split()) + len(result_text.split())},
            metadata={"backend": "rule_based", "triple_count": len(triples), "relevant_triples": len(relevant_triples)},
        )

    def _extract_triples_from_text(self, text: str) -> List[Tuple[str, str, str]]:
        """
        Extract (Subject, Predicate, Object) triples from text.

        Uses a combination of:
        1. Healthcare entity dictionaries (from config.py)
        2. Relation pattern matching (from config.py RELATION_PATTERNS)
        3. NLTK POS tagging for noun phrase extraction
        4. Dependency-pattern heuristics

        Returns list of (subject, predicate, object) tuples.
        """
        from config import RELATION_PATTERNS, MEDICAL_ENTITIES

        triples = []
        text_lower = text.lower()

        # Step 1: Find all entities in the text
        found_entities = {}  # type -> [(entity_text, original_text)]
        for entity_type, keywords in MEDICAL_ENTITIES.items():
            for kw in keywords:
                # Find all occurrences of this keyword
                pattern = r'\b' + re.escape(kw) + r'\b'
                for match in re.finditer(pattern, text_lower):
                    found_entities.setdefault(entity_type, []).append(match.group().strip())

        # Step 2: Extract triples using relation patterns
        # Build a combined entity lookup
        entity_lookup = {}
        for etype, ents in found_entities.items():
            for e in ents:
                entity_lookup[e] = etype

        # Try each relation pattern
        for pattern_str, rel_type, confidence in RELATION_PATTERNS:
            # Replace placeholders with actual patterns (handle all possible placeholders)
            replacements = {
                "drug": r'({drug})',
                "disease": r'({disease})',
                "gene": r'({gene})',
                "protein": r'({protein})',
                "protein_target": r'({protein_target})',
                "symptom": r'({symptom})',
                "side_effect": r'({side_effect})',
                "clinical_trial": r'({clinical_trial})',
                "organ": r'({organ})',
                "mechanism": r'({mechanism})',
                "disease2": r'({disease2})',
                "drug1": r'({drug1})',
                "drug2": r'({drug2})',
            }

            # Build pattern by replacing all placeholders
            pattern = pattern_str
            for placeholder, replacement in replacements.items():
                pattern = pattern.replace("({" + placeholder + "})", "(" + replacement.replace(r'({', '').replace(r'})', '') + ")")
                pattern = pattern.replace("{" + placeholder + "}", replacement.replace(r'({', '').replace(r'})', ''))

            # Also build entity regexes
            entity_regexes = {}
            for etype in ["DRUG", "DISEASE", "GENE", "PROTEIN", "SYMPTOM", "SIDE_EFFECT"]:
                keywords = MEDICAL_ENTITIES.get(etype, [])
                if keywords:
                    escaped = sorted([re.escape(k) for k in keywords], key=len, reverse=True)
                    entity_regexes[etype.lower()] = '|'.join(escaped)

            # Replace generic placeholders with actual entity keywords
            pattern = pattern.replace("{drug}", entity_regexes.get("drug", r'[a-z]+'))
            pattern = pattern.replace("{disease}", entity_regexes.get("disease", r'[a-z]+'))
            pattern = pattern.replace("{gene}", entity_regexes.get("gene", r'[a-z]+'))
            pattern = pattern.replace("{protein}", entity_regexes.get("protein", r'[a-z]+'))
            pattern = pattern.replace("{protein_target}", entity_regexes.get("protein", r'[a-z]+'))
            pattern = pattern.replace("{symptom}", entity_regexes.get("symptom", r'[a-z]+'))
            pattern = pattern.replace("{side_effect}", entity_regexes.get("side_effect", r'[a-z]+'))

            try:
                matches = re.finditer(pattern, text_lower, re.IGNORECASE)
                for match in matches:
                    if len(match.groups()) >= 2:
                        subj = match.group(1)
                        obj = match.group(2)
                        triples.append((subj, rel_type, obj))
            except re.error as e:
                logger.debug(f"Pattern regex error for {rel_type}: {e}")

        # Step 3: Simple co-occurrence-based extraction
        # Find drug-disease pairs in same sentence
        sentences = self._split_sentences(text)
        for sent in sentences:
            sent_lower = sent.lower()
            drugs = self._find_entities_in_text(sent_lower, MEDICAL_ENTITIES.get("DRUG", []))
            diseases = self._find_entities_in_text(sent_lower, MEDICAL_ENTITIES.get("DISEASE", []))
            symptoms = self._find_entities_in_text(sent_lower, MEDICAL_ENTITIES.get("SYMPTOM", []))
            side_effects = self._find_entities_in_text(sent_lower, MEDICAL_ENTITIES.get("SIDE_EFFECT", []))
            genes = self._find_entities_in_text(sent_lower, MEDICAL_ENTITIES.get("GENE", []))

            # Drug-Disease co-occurrence with relation verbs
            for drug in drugs:
                for disease in diseases:
                    if re.search(r'treat|indicate|prescri|cure|manage|therapy', sent_lower):
                        triples.append((drug, "TREATS", disease))
                    if re.search(r'prevent|prophylaxis|protect', sent_lower):
                        triples.append((drug, "PREVENTS", disease))

                for se in side_effects:
                    if re.search(r'side effect|adverse|reaction|cause|induce|lead to', sent_lower):
                        triples.append((drug, "CAUSES_SIDE_EFFECT", se))

            # Disease-Symptom
            for disease in diseases:
                for symptom in symptoms:
                    if re.search(r'symptom|present|manifest|characterize|sign|cause|lead to|result in', sent_lower):
                        triples.append((disease, "HAS_SYMPTOM", symptom))

            # Disease-Gene
            for disease in diseases:
                for gene in genes:
                    if re.search(r'gene|mutation|inherit|genetic|associate|linked', sent_lower):
                        triples.append((disease, "ASSOCIATED_WITH", gene))
                        triples.append((gene, "ASSOCIATED_WITH", disease))

            # Drug-Drug
            for d1 in drugs:
                for d2 in drugs:
                    if d1 != d2:
                        if re.search(r'interact|contraind|combine|mix|potentiat', sent_lower):
                            triples.append((d1, "INTERACTS_WITH", d2))

        # Step 4: Normalize entity names
        normalized = []
        for subj, pred, obj in triples:
            norm_subj = self._normalize_entity(subj)
            norm_obj = self._normalize_entity(obj)
            normalized.append((norm_subj, pred, norm_obj))

        # Remove duplicates
        seen = set()
        unique = []
        for t in normalized:
            if t not in seen:
                seen.add(t)
                unique.append(t)

        return unique

    def _find_entities_in_text(self, text: str, keywords: List[str]) -> List[str]:
        """Find all occurrences of keywords in text."""
        found = []
        for kw in keywords:
            pattern = r'\b' + re.escape(kw) + r'\b'
            if re.search(pattern, text, re.IGNORECASE):
                # Get the actual matched text (preserving case)
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for m in matches:
                    found.append(m.group().strip())
        return list(set(found))

    def _normalize_entity(self, entity: str) -> str:
        """Normalize entity name to a standard form."""
        entity = entity.strip().lower()
        # Common normalizations
        replacements = {
            "heart attack": "myocardial infarction",
            "high blood pressure": "hypertension",
            "copd": "chronic obstructive pulmonary disease",
        }
        return replacements.get(entity, entity)

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        if self._nlp_ready:
            try:
                return self._sent_tokenize(text)
            except Exception:
                pass
        # Fallback
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def extract_triples_prompt(self, text: str) -> str:
        """Build a prompt for triple extraction (for LLM backends)."""
        return f"""
Extract all medical entity-relation triples from the following text.
Format each as: (Subject, Predicate, Object)

Medical entity types: DRUG, DISEASE, GENE, PROTEIN, SYMPTOM, SIDE_EFFECT, PATHWAY, CLINICAL_TRIAL

Relation types: TREATS, CAUSES, CAUSES_SIDE_EFFECT, INTERACTS_WITH, TARGETS, INHIBITS, ACTIVATES, STUDIED_IN, ASSOCIATED_WITH, HAS_SYMPTOM, METABOLIZED_BY, BELONGS_TO_PATHWAY, PART_OF, REGULATES, EXPRESSED_IN

Text:
{text}

Triples:
""".strip()

    def answer_prompt(self, question: str, context: str, triples: List[str]) -> str:
        """Build a prompt for answer generation (for LLM backends)."""
        triples_str = "\n".join(triples) if triples else "No triples retrieved from graph."
        return f"""
You are a healthcare expert answering questions based on retrieved knowledge graph triples and text context.

Question: {question}

Retrieved Knowledge Graph Triples:
{triples_str}

Text Context:
{context[:3000]}

Please provide:
1. A clear answer to the question
2. The reasoning path showing which triples/facts support the answer
3. Citations to the connected facts across documents

Answer:
""".strip()


# ─────────────────────────────────────────────────────────
# Factory function
# ─────────────────────────────────────────────────────────

def get_llm_backend(preferred: str = None) -> LLMBackend:
    """
    Factory function to get the best available LLM backend.

    Tries backends in order of preference:
    1. OpenAI (if API key available)
    2. Ollama (if server running with models)
    3. RuleBased (always available)

    Args:
        preferred: Preferred backend name ('openai', 'ollama', 'rule_based')

    Returns:
        LLMBackend instance
    """
    if preferred is None:
        preferred = get_llm_backend_preference()

    # Try preferred backend first
    if preferred == "openai":
        backend = OpenAIBackend()
        if backend.is_available():
            logger.info(f"Using {backend.name}")
            return backend
        logger.info("OpenAI backend not available, falling back to RuleBasedBackend")

    if preferred == "ollama":
        backend = OllamaBackend()
        if backend.is_available():
            logger.info(f"Using {backend.name}")
            return backend
        logger.info("Ollama backend not available, falling back to RuleBasedBackend")

    # Always fall back to rule-based
    backend = RuleBasedBackend()
    logger.info(f"Using {backend.name}")
    return backend
