"""ServiceDB の同時並行アクセス回帰テスト（⑧b）.

ロック無しの単一共有接続では、複数スレッドからの add_doc/get_docs 混在で
transaction 状態破壊・API misuse 等のクラッシュが発生する。ロック直列化で
「例外ゼロ・書き込み件数が正確」になることを固定化する。
"""

import os
import sys
import concurrent.futures

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from service.db import ServiceDB  # noqa: E402

WRITERS = 16
READERS = 16
INSERTS_PER_WRITER = 50


def test_concurrent_writes_and_reads_no_crash():
    db = ServiceDB(":memory:")
    errors = []

    def writer(i):
        try:
            for j in range(INSERTS_PER_WRITER):
                db.add_doc(
                    f"tenant{i % 3}", f"doc{i}_{j}", f"t{i}", f"body {i} {j} " * 5
                )
        except Exception as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}")

    def reader(i):
        try:
            for _ in range(INSERTS_PER_WRITER):
                db.get_docs(f"tenant{i % 3}")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=WRITERS + READERS) as ex:
        futs = [ex.submit(writer, i) for i in range(WRITERS)]
        futs += [ex.submit(reader, i) for i in range(READERS)]
        concurrent.futures.wait(futs)

    assert not errors, f"concurrent access raised: {errors[:5]}"

    # 書き込みは全件入り、テナント分離も保たれる
    total = sum(len(db.get_docs(f"tenant{t}")) for t in range(3))
    assert total == WRITERS * INSERTS_PER_WRITER


def test_concurrent_access_preserves_tenant_isolation():
    db = ServiceDB(":memory:")

    def writer(tenant, n):
        for j in range(n):
            db.add_doc(tenant, f"{tenant}_{j}", "t", "body")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        ex.submit(writer, "a", 30)
        ex.submit(writer, "b", 20)
        ex.submit(writer, "a", 30)
        ex.submit(writer, "b", 20)
        # wait for completion
    assert len(db.get_docs("a")) == 60
    assert len(db.get_docs("b")) == 40
    assert db.get_docs("c") == []
