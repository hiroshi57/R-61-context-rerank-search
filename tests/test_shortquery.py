import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docsearch import SearchEngine, load_dir

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def test_short_query_secret_finds_nda():
    engine = SearchEngine().build(load_dir(DATA_DIR))
    assert "nda" in engine.ranked_doc_ids("秘", top_k=3)


def test_short_query_fee_finds_relevant_documents():
    engine = SearchEngine().build(load_dir(DATA_DIR))
    ids = engine.ranked_doc_ids("料", top_k=5)
    assert "saas_riyou_keiyaku" in ids or "riyou_kiyaku" in ids
