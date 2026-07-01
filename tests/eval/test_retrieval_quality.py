"""Retrieval-quality regression suite.

Runs real embeddings (and, depending on config, real BM25/reranking) against a small
synthetic PDF with known answers, measuring Hit@k and MRR. This is what would have caught
the "Annexure-1" retrieval failure before a user hit it. See tests/eval/conftest.py for the
fixture PDF content and tests/eval/fixtures/qna_set.json for the labeled questions.

Excluded from the default `pytest` run via the `eval` marker (see pyproject.toml) since it
loads real ML models — run explicitly with `pytest tests/eval -m eval`.
"""
import fitz
import pytest
from pdf_builder import build_sample_pdf_bytes

from backend.config import get_settings
from backend.rag.retriever import retrieve_context

pytestmark = pytest.mark.eval


def test_qna_set_expected_pages_actually_contain_their_keywords(qna_set):
    """Guards against exactly the kind of drift that's easy to introduce when tuning the
    fixture: qna_set.json's expected_page must still point at a page that really contains
    the expected_keywords, otherwise the whole suite would be silently measuring the wrong
    thing (e.g. after changing how many filler pages precede the target pages)."""
    doc = fitz.open(stream=build_sample_pdf_bytes(), filetype="pdf")
    try:
        for item in qna_set:
            page_text = doc[item["expected_page"] - 1].get_text("text")
            for keyword in item["expected_keywords"]:
                assert keyword in page_text, (
                    f"{item['id']}: expected_page {item['expected_page']} does not contain "
                    f"keyword {keyword!r} - qna_set.json is out of sync with the fixture PDF"
                )
    finally:
        doc.close()

# Tuned once against the fixture set above; if EMBED_MODEL/RERANKER_MODEL defaults change,
# these may need retuning.
HIT_AT_K_BASELINE = 0.75
MRR_BASELINE = 0.5
TOP_K = 6


def _hit_and_reciprocal_rank(results, expected_doc, expected_page):
    for rank, r in enumerate(results, start=1):
        if r["doc_name"] == expected_doc and r["page"] == expected_page:
            return 1, 1.0 / rank
    return 0, 0.0


def _score(qna_set, collection, top_k=TOP_K):
    hits = 0
    reciprocal_ranks = []
    for item in qna_set:
        results = retrieve_context(question=item["question"], collection=collection, top_k=top_k)
        hit, rr = _hit_and_reciprocal_rank(results, item["expected_doc"], item["expected_page"])
        hits += hit
        reciprocal_ranks.append(rr)
    hit_rate = hits / len(qna_set)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    return hit_rate, mrr


def test_hit_at_k_and_mrr_meet_baseline_with_default_config(eval_collection, qna_set):
    """The shipped default (hybrid retrieval + reranking both on) must clear the baseline."""
    settings = get_settings()
    assert settings.hybrid_retrieval_enabled is True
    assert settings.reranker_enabled is True

    hit_rate, mrr = _score(qna_set, eval_collection)
    assert hit_rate >= HIT_AT_K_BASELINE, f"Hit@{TOP_K}={hit_rate:.2f} below baseline {HIT_AT_K_BASELINE}"
    assert mrr >= MRR_BASELINE, f"MRR={mrr:.2f} below baseline {MRR_BASELINE}"


@pytest.mark.parametrize(
    "hybrid_enabled,reranker_enabled",
    [
        (True, True),
        (True, False),
        (False, False),
    ],
    ids=["hybrid+rerank", "hybrid-only", "pure-cosine"],
)
def test_retrieval_quality_across_configurations(
    eval_collection, qna_set, monkeypatch, hybrid_enabled, reranker_enabled
):
    """Records Hit@k/MRR for each retrieval configuration against the same fixture set.

    Not a strict inequality assertion between configs (real-model behavior on a tiny
    fixture set can tie or vary slightly) — each configuration only needs to clear its own,
    lower bar. This exists so a future change that silently guts hybrid/reranking's
    contribution shows up as a dropped score here rather than going unnoticed.
    """
    settings = get_settings()
    monkeypatch.setattr(settings, "hybrid_retrieval_enabled", hybrid_enabled)
    monkeypatch.setattr(settings, "reranker_enabled", reranker_enabled)

    hit_rate, mrr = _score(qna_set, eval_collection)
    print(f"\n[{hybrid_enabled=} {reranker_enabled=}] Hit@{TOP_K}={hit_rate:.2f} MRR={mrr:.2f}")

    # Baseline floor for every configuration - even pure cosine should get the clearly
    # semantic questions right; it's the keyword-heavy one it's expected to struggle with.
    assert hit_rate >= 0.5
