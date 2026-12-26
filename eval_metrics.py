"""Retrieval scoring shared by the basic and agentic evals, so both are scored the same way."""


def score_sources(doc_id, page_numbers: list, sources: list[dict]) -> dict | None:
    """Return hit, mrr, recall and the first hit rank. None for out-of-scope questions.

    Scoring is by page: a chunk counts if its (document, page) is a gold page.
    """
    if not doc_id:
        return None

    # Single-doc and multi-doc questions both become a set of gold (document, page) pairs
    if isinstance(doc_id, list):
        gold = {(d.lower(), page) for d, pages in zip(doc_id, page_numbers) for page in pages}
    else:
        gold = {(doc_id.lower(), page) for page in page_numbers}

    found = set()  # a set, so two chunks from the same page count once
    first_rank = None

    for rank, s in enumerate(sources, start=1):
        key = (str(s.get("doc_id", "")).lower(), s.get("page"))
        if key in gold:
            found.add(key)
            if first_rank is None:
                first_rank = rank

    return {
        "hit": 1 if found else 0,
        "mrr": 1.0 / first_rank if first_rank else 0.0,
        "recall": len(found) / len(gold),  # gold pages found / total gold pages
        "first_rank": first_rank,
        "found": len(found),
        "total": len(gold),
    }
