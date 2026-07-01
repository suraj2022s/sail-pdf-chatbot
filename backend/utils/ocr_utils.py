import fitz  # PyMuPDF
import pytesseract
from PIL import Image

from backend.config import get_settings


def tesseract_path_from_env():
    p = get_settings().tesseract_cmd.strip()
    if p:
        pytesseract.pytesseract.tesseract_cmd = p

def extract_pages_text_ocr(pdf_path: str):
    tesseract_path_from_env()
    doc = fitz.open(pdf_path)
    try:
        for i, page in enumerate(doc):
            # Rasterize page to image, then OCR
            pix = page.get_pixmap(matrix=fitz.Matrix(2,2))  # 2x for better OCR
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = pytesseract.image_to_string(img)
            yield i+1, text
    finally:
        doc.close()
