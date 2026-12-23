import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docsearch import SearchEngine
from docsearch.embed import analyze
from docsearch.loader import Doc


def test_generic_phrases_do_not_add_renew_or_inspect_concepts():
    tokens = analyze("継続審議と確認完了について議論する")
    assert "syn:renew" not in tokens
    assert "syn:inspect" not in tokens


def test_specific_contract_surfaces_keep_synonym_hits():
    tokens = analyze("契約継続と検収完了を定める")
    assert "syn:renew" in tokens
    assert "syn:inspect" in tokens
    engine = SearchEngine().build([
        Doc("renew", "契約書", "契約継続の条項"),
        Doc("inspect", "検収書", "検収完了を確認する"),
    ])
    assert "renew" in engine.ranked_doc_ids("自動更新", top_k=2)
    assert "inspect" in engine.ranked_doc_ids("受入検査", top_k=2)
