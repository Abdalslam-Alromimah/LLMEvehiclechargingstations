import pdfplumber
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
    handlers=[
        logging.FileHandler('logs/Tinnew300_test_pdfs_20250801.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Suppress pdfplumber warnings for non-critical issues
logging.getLogger('pdfplumber.pdfminer.pdfinterp').setLevel(logging.ERROR)

def extract_text_pdfplumber(pdf_path: str, preserve_layout: bool = False) -> tuple[str, int]:
    """Extract text from a PDF using pdfplumber."""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            page_count = len(pdf.pages)
            text = ""
            for i, page in enumerate(pdf.pages):
                try:
                    page_text = page.extract_text(layout=preserve_layout)
                    text += (page_text or "") + "\n"
                except Exception as e:
                    logger.warning(f"Error extracting page {i+1} of {pdf_path}: {str(e)}")
            return text.strip(), page_count
    except Exception as e:
        logger.error(f"pdfplumber failed for {pdf_path}: {str(e)}")
        return "", 0

def extract_text_pymupdf_ocr(pdf_path: str) -> tuple[str, int]:
    """Extract text from a PDF using PyMuPDF with OCR fallback."""
    try:
        doc = fitz.open(pdf_path)
        page_count = len(doc)
        text = ""
        for page in doc:
            try:
                # Try direct text extraction
                page_text = page.get_text()
                if page_text.strip():
                    text += page_text + "\n"
                else:
                    # Fallback to OCR
                    pix = page.get_pixmap(dpi=150)  # Reduced DPI for faster processing
                    img = Image.open(io.BytesIO(pix.tobytes()))
                    page_text = pytesseract.image_to_string(img)
                    text += (page_text or "") + "\n"
            except Exception as e:
                logger.warning(f"Error extracting page {page.number+1} of {pdf_path}: {str(e)}")
        doc.close()
        return text.strip(), page_count
    except Exception as e:
        logger.error(f"PyMuPDF failed for {pdf_path}: {str(e)}")
        return "", 0

def test_all_pdfs(source_dir: str = "data/pdfs"):
    """Test text extraction for all PDFs in the source directory and its subdirectories."""
    source_path = Path(source_dir)
    pdf_files = list(source_path.rglob("*.pdf"))
    
    logger.info(f"Found {len(pdf_files)} PDF files in {source_dir}")
    
    if not pdf_files:
        logger.warning(f"No PDF files found in {source_dir}")
        return

    for i, pdf_path in enumerate(pdf_files, 1):
        logger.info(f"Processing PDF {i}/{len(pdf_files)}: {pdf_path}")
        
        # Try pdfplumber first
        text, page_count = extract_text_pdfplumber(str(pdf_path), preserve_layout=False)
        if text:
            logger.info(f"pdfplumber extracted {page_count} pages from {pdf_path}")
            logger.debug(f"First 100 chars: {text[:100]}")
        else:
            logger.warning(f"No text extracted by pdfplumber from {pdf_path}")
            # Fallback to PyMuPDF with OCR
            text, page_count = extract_text_pymupdf_ocr(str(pdf_path))
            if text:
                logger.info(f"PyMuPDF extracted {page_count} pages from {pdf_path}")
                logger.debug(f"First 100 chars: {text[:100]}")
            else:
                logger.warning(f"No text extracted by PyMuPDF from {pdf_path}")

if __name__ == "__main__":
    try:
        test_all_pdfs()
    except Exception as e:
        logger.error(f"Script failed: {str(e)}")