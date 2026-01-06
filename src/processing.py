import io
from pypdf import PdfReader
import logging

logger = logging.getLogger(__name__)

def extract_text_from_pdf_bytes(pdf_bytes):
    """
    Extracts text from PDF binary content.
    Returns a single string of text.
    """
    try:
        # Wrap bytes in a file-like object
        pdf_file = io.BytesIO(pdf_bytes)
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {e}")
        return ""

def chunk_text(text, chunk_size=1000, chunk_overlap=200):
    """
    Splits text into chunks of specified size with overlap.
    Simple character-based chunking for now. 
    Can be upgraded to token-based or sentence-based.
    """
    if not text:
        return []
    
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - chunk_overlap
        
    return chunks
