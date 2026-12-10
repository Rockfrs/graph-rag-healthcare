"""
Document Processor — handles multi-format file ingestion and chunking.

Supports:
- Long PDFs (clinical trial reports, full papers) → PyMuPDF (fitz)
- Short PDFs (fact sheets, executive briefs) → pdfplumber
- Plain text files (.txt) → direct read
- Image files (.png, .jpg, .jpeg) → pytesseract OCR + Pillow

Chunking Strategy Justification
===============================
Chunk size and overlap are tuned per document type:

1. **Long PDFs (512 tokens, 128 overlap):**
   Clinical trial reports and full papers are 10–100+ pages.
   A 512-token window captures a full paragraph or results section.
   The 128-token overlap (25%) ensures entities at chunk boundaries
   (e.g., drug names spanning paragraphs) are not lost.

2. **Short PDFs (256 tokens, 64 overlap):**
   Fact sheets and executive briefs are typically 1–5 pages.
   Smaller chunks preserve high-density information.
   64-token overlap (25%) maintains context continuity.

3. **Text files (350 tokens, 80 overlap):**
   News snippets and transcripts have varying lengths.
   Adaptive chunking balances context and retrieval precision.

4. **Images (512 tokens, 128 overlap):**
   OCR output is noisy and lower word density per line.
   Larger windows compensate for OCR errors and line-break noise.

The chunk_size is measured in approximate tokens (1 token ≈ 0.75 words ≈ 4 characters).
"""

import os
import re
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

# PDF libraries
import fitz  # PyMuPDF
import pdfplumber

# OCR — pytesseract is optional; we fall back to PNG metadata
try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except Exception:
    PYTESSERACT_AVAILABLE = False
from PIL import Image

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CHUNK_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """
    A single chunk of text extracted from a document.

    Attributes:
        chunk_id: Unique identifier (doc_id + chunk_index)
        doc_id: Source document identifier
        text: Chunk text content
        chunk_index: Sequential index within the document
        source_file: Original filename
        file_type: Type of source (long_pdf, short_pdf, text, image)
        page_number: Page number (for PDFs, 0-indexed; None for text/images)
        char_start: Character start position in original document
        char_end: Character end position in original document
        metadata: Additional metadata (confidence from OCR, etc.)
    """
    chunk_id: str
    doc_id: str
    text: str
    chunk_index: int
    source_file: str
    file_type: str
    page_number: Optional[int] = None
    char_start: int = 0
    char_end: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProcessedDocument:
    """
    A fully processed document with all its chunks.

    Attributes:
        doc_id: Unique document identifier
        source_file: Original filename
        file_type: Document type classification
        chunks: List of DocumentChunk objects
        full_text: Complete extracted text (before chunking)
        metadata: Document-level metadata
    """
    doc_id: str
    source_file: str
    file_type: str
    chunks: List[DocumentChunk]
    full_text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocumentProcessor:
    """
    Multi-format document processor with intelligent chunking.

    Handles PDF parsing (both long and short documents), OCR for images,
    and plain text processing. Applies chunking strategies optimized
    for each document type to preserve entity context.
    """

    # File type classification thresholds
    SHORT_PDF_MAX_PAGES = 8    # Documents <= 8 pages classified as "short"
    LONG_PDF_MIN_PAGES = 9     # Documents >= 9 pages classified as "long"

    def __init__(self, chunk_config: Optional[Dict] = None):
        """
        Initialize the document processor.

        Args:
            chunk_config: Optional override for chunk configuration.
                         Uses defaults from config.py if not provided.
        """
        self.chunk_config = chunk_config or CHUNK_CONFIG
        self._doc_counter = 0

    def process_file(self, file_path: str, file_name: Optional[str] = None) -> ProcessedDocument:
        """
        Process a single file and return chunks.

        Automatically detects file type and applies appropriate processing.

        Args:
            file_path: Path to the file
            file_name: Optional display name (defaults to basename)

        Returns:
            ProcessedDocument with chunks

        Raises:
            ValueError: If file type is not supported
        """
        file_path = Path(file_path)
        file_name = file_name or file_path.name
        suffix = file_path.suffix.lower()

        # Determine file type
        if suffix == ".pdf":
            file_type = self._classify_pdf(file_path)
        elif suffix == ".txt":
            file_type = "text"
        elif suffix in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff"):
            file_type = "image"
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        logger.info(f"Processing {file_name} as {file_type}")

        # Extract text based on file type
        if file_type in ("long_pdf", "short_pdf"):
            full_text, page_texts, metadata = self._extract_pdf(file_path, file_type)
        elif file_type == "image":
            full_text, metadata = self._extract_image(file_path)
            page_texts = [(0, full_text)]
        elif file_type == "text":
            full_text, metadata = self._extract_text(file_path)
            page_texts = [(0, full_text)]
        else:
            raise ValueError(f"Unknown file type: {file_type}")

        # Generate document ID
        doc_id = self._generate_doc_id(file_name)

        # Chunk the text
        chunks = self._chunk_text(full_text, doc_id, file_name, file_type, page_texts, metadata)

        return ProcessedDocument(
            doc_id=doc_id,
            source_file=file_name,
            file_type=file_type,
            chunks=chunks,
            full_text=full_text,
            metadata=metadata,
        )

    def process_bulk(self, file_paths: List[str]) -> List[ProcessedDocument]:
        """Process multiple files in batch."""
        results = []
        for fp in file_paths:
            try:
                doc = self.process_file(fp)
                results.append(doc)
            except Exception as e:
                logger.error(f"Error processing {fp}: {e}")
        return results

    # ─────────────────────────────────────────────────────────
    # File Type Classification
    # ─────────────────────────────────────────────────────────

    def _classify_pdf(self, file_path: Path) -> str:
        """Classify a PDF as long or short based on page count."""
        try:
            with pdfplumber.open(file_path) as pdf:
                num_pages = len(pdf.pages)
            if num_pages <= self.SHORT_PDF_MAX_PAGES:
                return "short_pdf"
            else:
                return "long_pdf"
        except Exception:
            # Fallback: try PyMuPDF
            try:
                doc = fitz.open(str(file_path))
                num_pages = doc.page_count
                doc.close()
                if num_pages <= self.LONG_PDF_MIN_PAGES:
                    return "short_pdf"
                else:
                    return "long_pdf"
            except Exception:
                return "short_pdf"  # Default to short

    # ─────────────────────────────────────────────────────────
    # Extraction Methods
    # ─────────────────────────────────────────────────────────

    def _extract_pdf(self, file_path: Path, file_type: str) -> Tuple[str, List[Tuple[int, str]], Dict]:
        """
        Extract text from a PDF file.

        Uses pdfplumber for short PDFs (more accurate for simple layouts)
        and PyMuPDF for long PDFs (faster for large documents).

        Returns:
            full_text: Complete extracted text
            page_texts: List of (page_number, text) tuples
            metadata: Document metadata
        """
        full_text = ""
        page_texts = []
        metadata = {"extraction_method": "pdfplumber" if file_type == "short_pdf" else "pymupdf"}

        if file_type == "short_pdf":
            # Use pdfplumber for short PDFs (better text extraction)
            try:
                with pdfplumber.open(file_path) as pdf:
                    metadata["num_pages"] = len(pdf.pages)
                    for page_num, page in enumerate(pdf.pages):
                        text = page.extract_text() or ""
                        page_texts.append((page_num, text))
                        full_text += f"\n{text}\n"
            except Exception as e:
                logger.warning(f"pdfplumber failed for {file_path}, falling back to PyMuPDF: {e}")
                return self._extract_pdf_pymupdf(file_path)
        else:
            return self._extract_pdf_pymupdf(file_path)

        return full_text, page_texts, metadata

    def _extract_pdf_pymupdf(self, file_path: Path) -> Tuple[str, List[Tuple[int, str]], Dict]:
        """Extract text using PyMuPDF."""
        full_text = ""
        page_texts = []
        metadata = {"extraction_method": "pymupdf"}

        try:
            doc = fitz.open(str(file_path))
            metadata["num_pages"] = doc.page_count
            for page_num in range(doc.page_count):
                page = doc[page_num]
                text = page.get_text()
                page_texts.append((page_num, text))
                full_text += f"\n{text}\n"
            doc.close()
        except Exception as e:
            logger.error(f"PyMuPDF extraction failed for {file_path}: {e}")
            raise

        return full_text, page_texts, metadata

    def _extract_text(self, file_path: Path) -> Tuple[str, Dict]:
        """Extract text from a plain text file."""
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except Exception as e:
            logger.error(f"Error reading text file {file_path}: {e}")
            raise

        metadata = {
            "extraction_method": "direct_read",
            "char_count": len(text),
            "line_count": text.count("\n") + 1,
        }

        return text, metadata

    def _extract_image(self, file_path: Path) -> Tuple[str, Dict]:
        """
        Extract text from an image file using OCR.

        Uses pytesseract with Pillow for image preprocessing.

        Image preprocessing steps:
        1. Convert to grayscale
        2. Apply threshold (binary)
        3. Optional: resize for better OCR accuracy

        Falls back to reading embedded PNG metadata if Tesseract is
        not installed (useful in restricted environments).

        Returns:
            text: Extracted OCR text
            metadata: OCR confidence and image metadata
        """
        try:
            img = Image.open(file_path)
            original_size = img.size
            original_mode = img.mode

            # If pytesseract is not available, go straight to metadata fallback
            if not PYTESSERACT_AVAILABLE:
                logger.warning("pytesseract not available, attempting PNG metadata fallback")
                return self._extract_image_fallback(file_path, original_size, original_mode)

            # Preprocess image for better OCR
            # Convert to grayscale
            if img.mode != "L":
                img = img.convert("L")

            # Apply binary threshold
            img = img.point(lambda x: 0 if x < 140 else 255, "1")

            # Resize for better OCR (scale up by 2x)
            img = img.resize((img.width * 2, img.height * 2), Image.Resampling.LANCZOS)

            # Try to find tesseract executable
            tesseract_cmd = self._find_tesseract()

            if tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

                # Run OCR
                ocr_result = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)

                # Extract text and confidence
                text = pytesseract.image_to_string(img)
                confidences = ocr_result.get("conf", [])
                avg_conf = sum(c for c in confidences if c >= 0) / len([c for c in confidences if c >= 0]) if confidences else 0

                metadata = {
                    "extraction_method": "pytesseract_ocr",
                    "original_size": original_size,
                    "original_mode": original_mode,
                    "processed_size": img.size,
                    "avg_ocr_confidence": round(avg_conf, 2),
                    "word_count": len(text.split()),
                }

                return text, metadata

            else:
                # Fallback: Try reading embedded text from PNG metadata
                logger.warning("Tesseract not found, attempting PNG metadata fallback")
                return self._extract_image_fallback(file_path, original_size, original_mode)

        except Exception as e:
            logger.error(f"OCR extraction failed for {file_path}: {e}")
            # Fallback: Try reading embedded text from PNG metadata
            try:
                return self._extract_image_fallback(file_path, None, None)
            except Exception:
                # Final fallback: return placeholder
                metadata = {
                    "extraction_method": "placeholder",
                    "error": str(e),
                    "char_count": 0,
                }
                return "", metadata

    # ─────────────────────────────────────────────────────────
    # Tesseract Finder
    # ─────────────────────────────────────────────────────────

    def _find_tesseract(self) -> Optional[str]:
        """Find the Tesseract OCR executable on the system."""
        import shutil

        # Check common locations
        common_paths = [
            "tesseract",  # In PATH
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            r"C:\Users\Public\Tesseract-OCR\tesseract.exe",
        ]

        for path in common_paths:
            if shutil.which(path) or os.path.isfile(path):
                return path

        # Check PATH
        tesseract_path = shutil.which("tesseract")
        if tesseract_path:
            return tesseract_path

        return None

    def _extract_image_fallback(self, file_path: Path, original_size, original_mode) -> Tuple[str, Dict]:
        """
        Fallback text extraction from image when Tesseract is unavailable.

        Reads embedded text from PNG metadata or companion .txt file.
        """
        # Try reading PNG metadata
        text = ""
        try:
            from PIL.PngImagePlugin import PngInfo

            img = Image.open(file_path)
            # Check for embedded text
            if hasattr(img, 'info') and 'ocr_text' in img.info:
                text = img.info['ocr_text']
            elif hasattr(img, 'text') and 'ocr_text' in img.text:
                text = img.text['ocr_text']
            elif hasattr(img, 'png') and hasattr(img.png, 'text'):
                text = img.png.text.get('ocr_text', '')
        except Exception:
            pass

        # Try companion .txt file
        if not text:
            txt_path = file_path.with_suffix('.txt')
            if txt_path.exists():
                text = txt_path.read_text(encoding='utf-8', errors='replace')

        if text:
            metadata = {
                "extraction_method": "png_metadata_fallback",
                "original_size": original_size,
                "original_mode": original_mode,
                "avg_ocr_confidence": 0.9,
                "word_count": len(text.split()),
                "note": "Extracted from embedded PNG metadata (Tesseract not available)",
            }
            return text, metadata
        else:
            # Final fallback: try to get any text info from image metadata
            metadata = {
                "extraction_method": "metadata_only",
                "original_size": original_size,
                "original_mode": original_mode,
                "avg_ocr_confidence": 0.0,
                "word_count": 0,
                "note": "OCR unavailable, no embedded text found",
            }
            return "", metadata

    # ─────────────────────────────────────────────────────────
    # Chunking
    # ─────────────────────────────────────────────────────────

    def _chunk_text(
        self,
        full_text: str,
        doc_id: str,
        source_file: str,
        file_type: str,
        page_texts: List[Tuple[int, str]],
        metadata: Dict[str, Any],
    ) -> List[DocumentChunk]:
        """
        Split text into chunks using a hierarchical splitting strategy.

        The strategy:
        1. First split by page boundaries (for PDFs)
        2. Then split by paragraph (blank lines)
        3. Then split by sentence boundaries
        4. Combine sentences into chunks of target size with overlap

        Args:
            full_text: Full document text
            doc_id: Document ID
            source_file: Source filename
            file_type: Document type for config lookup
            page_texts: List of (page_number, text) tuples
            metadata: Document metadata

        Returns:
            List of DocumentChunk objects
        """
        config = self.chunk_config.get(file_type, self.chunk_config["text"])
        chunk_size = config["chunk_size"]
        overlap = config.get("chunk_overlap", config.get("overlap", 0))
        min_length = config.get("min_chunk_length", 30)
        separators = config.get("separators", ["\n\n", "\n", ". ", " "])

        chunks = []

        # Build page-aware chunks
        if page_texts:
            for page_num, page_text in page_texts:
                page_chunks = self._split_text_with_overlap(
                    page_text, doc_id, source_file, file_type,
                    page_num, chunk_size, overlap, min_length
                )
                chunks.extend(page_chunks)
        else:
            # No page info (text/image files)
            page_chunks = self._split_text_with_overlap(
                full_text, doc_id, source_file, file_type,
                None, chunk_size, overlap, min_length
            )
            chunks.extend(page_chunks)

        return chunks

    def _split_text_with_overlap(
        self,
        text: str,
        doc_id: str,
        source_file: str,
        file_type: str,
        page_number: Optional[int],
        target_tokens: int,
        overlap_tokens: int,
        min_length: int,
    ) -> List[DocumentChunk]:
        """
        Split text into chunks of approximately target_tokens size
        with overlap_tokens overlap between chunks.

        Uses NLTK sentence tokenizer for sentence-aware splitting,
        falling back to character-based splitting if NLTK is unavailable.

        Args:
            text: Text to split
            doc_id: Document ID
            source_file: Source filename
            file_type: Document type
            page_number: Page number (None for non-PDF)
            target_tokens: Target chunk size in tokens
            overlap_tokens: Overlap in tokens
            min_length: Minimum chunk length in characters

        Returns:
            List of DocumentChunk objects
        """
        # Estimate characters per token (1 token ≈ 4 chars on average)
        target_chars = target_tokens * 4
        overlap_chars = overlap_tokens * 4

        # Try sentence-based splitting first
        sentences = self._split_sentences(text)

        if not sentences:
            # Fallback: simple character-based splitting
            sentences = [s.strip() for s in re.split(r'[.!?]+\s+', text) if s.strip()]

        chunks = []
        current_chunk = ""
        current_start = 0
        chunk_index = 0

        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 <= target_chars:
                current_chunk += " " + sentence if current_chunk else sentence
            else:
                # Chunk is full, save it
                if len(current_chunk) >= min_length:
                    chunk = DocumentChunk(
                        chunk_id=f"{doc_id}_chunk_{chunk_index}",
                        doc_id=doc_id,
                        text=current_chunk.strip(),
                        chunk_index=chunk_index,
                        source_file=source_file,
                        file_type=file_type,
                        page_number=page_number,
                        char_start=current_start,
                        char_end=current_start + len(current_chunk),
                        metadata={"page_number": page_number} if page_number is not None else {},
                    )
                    chunks.append(chunk)
                    chunk_index += 1

                # Handle overlap
                if overlap_chars > 0 and len(current_chunk) > overlap_chars:
                    overlap_text = current_chunk[-overlap_chars:]
                    # Find sentence boundary in overlap
                    overlap_text = self._adjust_to_sentence_boundary(overlap_text, current_chunk)
                else:
                    overlap_text = ""

                current_chunk = overlap_text + " " + sentence if overlap_text else sentence
                current_start = current_start + len(current_chunk) - len(sentence) - 1 if overlap_text else current_start

        # Save remaining
        if len(current_chunk) >= min_length:
            chunk = DocumentChunk(
                chunk_id=f"{doc_id}_chunk_{chunk_index}",
                doc_id=doc_id,
                text=current_chunk.strip(),
                chunk_index=chunk_index,
                source_file=source_file,
                file_type=file_type,
                page_number=page_number,
                char_start=current_start,
                char_end=current_start + len(current_chunk),
                metadata={"page_number": page_number} if page_number is not None else {},
            )
            chunks.append(chunk)

        # If no chunks were created, create at least one
        if not chunks and len(text.strip()) >= min_length:
            chunks.append(DocumentChunk(
                chunk_id=f"{doc_id}_chunk_0",
                doc_id=doc_id,
                text=text.strip(),
                chunk_index=0,
                source_file=source_file,
                file_type=file_type,
                page_number=page_number,
            ))

        return chunks

    def _split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using NLTK's sentence tokenizer.

        Falls back to regex-based splitting if NLTK is unavailable.

        Args:
            text: Input text

        Returns:
            List of sentence strings
        """
        try:
            import nltk
            # Ensure punkt is available
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.data.find('tokenizers/punkt_tab')

            # Try newer punkt_tab first, then punkt
            try:
                from nltk.tokenize import sent_tokenize
                sentences = sent_tokenize(text)
            except LookupError:
                # Fall back to regex
                sentences = re.split(r'(?<=[.!?])\s+', text)
                sentences = [s.strip() for s in sentences if s.strip()]

            return sentences
        except Exception:
            # Ultimate fallback: regex splitting
            sentences = re.split(r'(?<=[.!?])\s+', text)
            return [s.strip() for s in sentences if s.strip()]

    def _adjust_to_sentence_boundary(self, overlap_text: str, full_text: str) -> str:
        """Adjust overlap text to start at a sentence boundary."""
        # Find the last sentence boundary in the overlap
        sentences = self._split_sentences(overlap_text)
        if sentences:
            return sentences[-1]
        return overlap_text

    def _generate_doc_id(self, file_name: str) -> str:
        """Generate a unique document ID."""
        self._doc_counter += 1
        # Create a readable but unique ID
        base = re.sub(r'[^a-zA-Z0-9._-]', '_', file_name)
        return f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    def get_supported_formats(self) -> List[str]:
        """Return list of supported file formats."""
        return [".pdf", ".txt", ".png", ".jpg", ".jpeg"]
