import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from service import api
from service.db import ServiceDB


def test_engine_cache_reuses_and_invalidates_per_tenant(monkeypatch):
    db = ServiceDB(":memory:")
    monkeypatch.setattr(api, "DB", db)
    api._ENGINE_CACHE.clear()
    builds = []
    original_build = api.SearchEngine.build

    def counted_build(engine, docs):
        builds.append(len(docs))
        return original_build(engine, docs)

    monkeypatch.setattr(api.SearchEngine, "build", counted_build)
    assert api._engine("empty") is None
    db.add_doc("a", "one", "契約", "料金と解約")
    first = api._engine("a")
    assert api._engine("a") is first
    assert builds == [1]

    db.add_doc("b", "other", "議事録", "別テナント")
    second = api._engine("b")
    assert second is not first
    assert api._engine("a") is first
    assert builds == [1, 1]

    db.add_doc("a", "two", "契約", "更新")
    api._ENGINE_CACHE.pop("a", None)  # /v1/docs が行うテナント別無効化
    rebuilt = api._engine("a")
    assert rebuilt is not first
    assert builds == [1, 1, 2]
    api._ENGINE_CACHE.clear()
    db.close()
