from pathlib import Path
import pymupdf


def extract_pdf_text(pdf_path: Path):
    """Extract page text and embedded hyperlinks.

    SOURCE MAPPING: mirrors the uploaded prototype's main.py -> extract_pdf_text()
    and extract_pdf_links(). This is the exact preprocessing entry point used by
    that prototype; it is not represented as analyze.py's separate PDF extractor.
    """
    with pymupdf.open(pdf_path) as doc:
        pages = [page.get_text("text") for page in doc]
        links = []
        for page in doc:
            for link in page.get_links():
                uri = link.get("uri")
                if uri and uri not in links:
                    links.append(uri)
    if not any(page.strip() for page in pages):
        raise ValueError("No selectable text was extracted. Scanned PDFs may need OCR.")
    text = "\n".join(
        f"\n--- PAGE {number} ---\n{page}"
        for number, page in enumerate(pages, start=1)
    )
    return text, links
