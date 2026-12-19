"""Step 1: extract text from every PDF, page by page, then clean it.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

PDF_DIR = Path("documents/raw_pdfs")
OUT_DIR = Path("documents/extracted")

EDGE_LINES = 3           # only look at the first/last 3 non-empty lines of a page
MIN_REPEAT_RATIO = 0.5   # pattern must appear at the edges of at least half the pages
MIN_REPEAT_PAGES = 3     # ...and on at least this many pages

# A line starting like this begins a new clause/item, so it is NOT joined to the line before.
CLAUSE_START = re.compile(
    r"^(\d+\.\s|\d+\.(?=[A-Z])|\d+(\.\d+)+\.?\s|\(\d{1,3}[A-Za-z]?\)|\([a-z]{1,3}\)|\([A-Z]\)|[a-zA-Z]\.\s|[ivxIVX]+\.\s)"
    r"|^(Provided|Explanation|Illustration|CHAPTER)\b"
)


# ---------- extraction ----------

def extract_pages(pdf_path: Path, extractor: str):
    """Return the text of each page, in order."""
    if extractor == "pypdf":
        from pypdf import PdfReader

        return [(page.extract_text() or "") for page in PdfReader(pdf_path).pages]
    if extractor == "pymupdf":
        try:
            import pymupdf
        except ImportError:
            import fitz as pymupdf  # older PyMuPDF versions

        with pymupdf.open(pdf_path) as doc:
            return [page.get_text() for page in doc]
    raise SystemExit(f"Unknown extractor '{extractor}' - use pypdf or pymupdf")


def extract_pdf(pdf_path: Path, extractor: str) -> dict:
    pages = [
        {"page": i + 1, "text": text}  # 1-based for humans
        for i, text in enumerate(extract_pages(pdf_path, extractor))
    ]
    return {
        "doc_id": pdf_path.stem,
        "source_file": pdf_path.name,  # file name only, not the full local path
        "extractor": extractor,
        "num_pages": len(pages),
        "pages": pages,
    }


# ---------- cleaning ----------

def pattern(line: str) -> str:
    """Digits become '#', so 'Page 1 of 52' and 'Page 2 of 52' look the same."""
    return re.sub(r"\d+", "#", line.strip())


def edge_indexes(lines):
    """Indexes of the first and last few non-empty lines of a page."""
    non_empty = [i for i, line in enumerate(lines) if line.strip()]
    return set(non_empty[:EDGE_LINES]) | set(non_empty[-EDGE_LINES:])


def find_repeated_patterns(page_texts):
    """Patterns that show up at the page edges on most pages = headers/footers/page numbers."""
    counts = Counter()
    for text in page_texts:
        lines = text.splitlines()
        counts.update({pattern(lines[i]) for i in edge_indexes(lines)})
    needed = max(MIN_REPEAT_PAGES, MIN_REPEAT_RATIO * len(page_texts))
    return {p for p, c in counts.items() if c >= needed}


def remove_edge_noise(text: str, repeated) -> str:
    lines = text.splitlines()
    drop = {i for i in edge_indexes(lines) if pattern(lines[i]) in repeated}
    return "\n".join(line for i, line in enumerate(lines) if i not in drop)


def tidy_spacing(text: str) -> str:
    """Collapse repeated spaces and remove spaces before punctuation."""
    text = re.sub(r"[ \t]+", " ", text)          # 'afford  the' -> 'afford the'
    text = re.sub(r" ?\n ?", "\n", text)         # no spaces around line breaks
    text = re.sub(r" ([,.;:])", r"\1", text)     # 'void .' -> 'void.'
    text = re.sub(r" (’s\b)", r"\1", text)       # 'night ’s' -> 'night’s'
    return text


def join_wrapped_lines(text: str) -> str:
    """Join lines that were wrapped mid-sentence; keep clause starts and blank lines."""
    out = []
    for para in re.split(r"\n\s*\n", text):
        merged = []
        for line in para.splitlines():
            line = line.strip()
            if not line:
                continue
            if merged and not CLAUSE_START.match(line):
                merged[-1] += " " + line
            else:
                merged.append(line)
        if merged:
            out.append("\n".join(merged))
    return "\n\n".join(out)


def clean_page(text: str, repeated) -> str:
    text = remove_edge_noise(text, repeated)
    text = tidy_spacing(text)
    return join_wrapped_lines(text)


def clean_document(doc: dict) -> None:
    repeated = find_repeated_patterns([p["text"] for p in doc["pages"]])
    for p in doc["pages"]:
        p["clean_text"] = clean_page(p["text"], repeated)
    doc["removed_patterns"] = sorted(repeated)


# ---------- output ----------

def pages_to_text(doc: dict, key: str) -> str:
    return "\n\n".join(f"===== Page {p['page']} =====\n{p[key]}" for p in doc["pages"])


def main(extractor: str):
    out_dir = OUT_DIR / extractor
    out_dir.mkdir(parents=True, exist_ok=True)
    # case-insensitive so '.PDF' files are found on Linux too
    pdfs = sorted(p for p in PDF_DIR.iterdir() if p.suffix.lower() == ".pdf")
    if not pdfs:
        raise SystemExit(f"No PDFs found in {PDF_DIR.resolve()}")

    print(f"Extractor: {extractor} -> {out_dir}")
    for pdf in pdfs:
        doc = extract_pdf(pdf, extractor)
        clean_document(doc)
        doc_id = doc["doc_id"]

        (out_dir / f"{doc_id}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / f"{doc_id}.txt").write_text(pages_to_text(doc, "text"), encoding="utf-8")
        (out_dir / f"{doc_id}_clean.txt").write_text(
            pages_to_text(doc, "clean_text"), encoding="utf-8"
        )

        raw_chars = sum(len(p["text"]) for p in doc["pages"])
        clean_chars = sum(len(p["clean_text"]) for p in doc["pages"])
        print(f"{pdf.name}: {doc['num_pages']} pages, {raw_chars} -> {clean_chars} characters")

        if doc["removed_patterns"]:
            print("  removed repeated lines (digits shown as #):")
            for pat in doc["removed_patterns"]:
                print(f"    {pat!r}")

        empty = [p["page"] for p in doc["pages"] if not p["text"].strip()]
        if empty:
            print(f"  warning: {len(empty)} page(s) with no text, e.g. {empty[:10]}")

        heavy = [
            p["page"]
            for p in doc["pages"]
            if p["text"] and len(p["clean_text"]) < 0.85 * len(p["text"])
        ]
        if heavy:
            print(f"  check pages that lost over 15% of their text: {heavy[:10]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pypdf")