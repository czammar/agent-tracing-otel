"""Download the FEMSA 2024 annual report and convert it to Markdown.

The report is the official public PDF published by FEMSA
(annualreport.femsa.com). The Spanish edition URL returned 404 when
this was written, so the English edition is used; figures are the
same and the embedding model is multilingual. The converted Markdown
is large, so it stays out of git (see .gitignore) and this script
regenerates it: ``make download``.
"""

import urllib.request
from pathlib import Path

SOURCE_URL = "https://annualreport.femsa.com/pdf/FEMSA_2024_Annual_Report.pdf"
DATA_DIR = Path(__file__).parent / "data"
PDF_PATH = DATA_DIR / "femsa-annual-report-2024.pdf"
MARKDOWN_PATH = DATA_DIR / "femsa-annual-report-2024.md"


def download_pdf(url: str = SOURCE_URL, destination: Path = PDF_PATH) -> Path:
    """Download the official report PDF.

    Args:
        url: Official public PDF URL.
        destination: Where to save the PDF.

    Returns:
        Path of the downloaded PDF.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (agent-tracing-otel)"})
    with urllib.request.urlopen(request, timeout=120) as response:
        destination.write_bytes(response.read())
    return destination


def convert_to_markdown(pdf_path: Path = PDF_PATH,
                        markdown_path: Path = MARKDOWN_PATH) -> Path:
    """Convert the report PDF to Markdown with pymupdf4llm.

    Args:
        pdf_path: Downloaded PDF.
        markdown_path: Where to write the Markdown.

    Returns:
        Path of the written Markdown file.
    """
    import pymupdf4llm

    markdown = pymupdf4llm.to_markdown(str(pdf_path))
    header = (
        "# FEMSA 2024 Integrated Annual Report (converted from PDF)\n\n"
        f"Source: {SOURCE_URL} (official FEMSA public report, English "
        "edition; converted with pymupdf4llm by download_document.py).\n\n"
    )
    markdown_path.write_text(header + markdown, encoding="utf-8")
    return markdown_path


def main() -> None:
    """Download (if needed) and convert the report, printing sizes."""
    if not PDF_PATH.exists():
        download_pdf()
    markdown_path = convert_to_markdown()
    print(f"PDF: {PDF_PATH} ({PDF_PATH.stat().st_size / 1e6:.1f} MB)")
    print(f"Markdown: {markdown_path} "
          f"({markdown_path.stat().st_size / 1e6:.2f} MB, "
          f"{len(markdown_path.read_text(encoding='utf-8')):,} chars)")


if __name__ == "__main__":
    main()
