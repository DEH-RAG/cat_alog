"""Standalone regression suite for ``CatalogCardsPhase.diagnose`` (todo 15).

Covers the read-only catalogue-card diagnostics:

- a non-empty card next to its chunks -> ``status="ok"``;
- chunks without a card -> ``catalog.card_missing`` warning;
- a card with an empty ``page_content`` or ``full_card`` -> ``catalog.summary_empty`` warning;
- a card carrying chunk-only metadata keys -> ``catalog.stale_metadata`` warning;
- ``applies_to`` false -> ``skipped`` with the reason and no store read;
- no chunks and no card -> ``ok``;
- image points are not counted as chunks; a store failure -> ``failed``.

Import-safe per plugin rules: the host imports every ``.py`` under the plugin
folder, so the ENTIRE body lives inside ``if __name__ == "__main__":`` and
importing this file executes zero code. No network, no Redis, no real vector
store: in-memory fakes only.

Run from the host venv with the core checkout on ``PYTHONPATH``:

    python tests/test_catalog_diagnosis.py
"""

if __name__ == "__main__":
    import asyncio
    import os
    import sys
    import traceback
    from types import SimpleNamespace

    # Test-only environment defaults so the script is self-contained; nothing
    # here connects to Redis or any external service.
    os.environ.setdefault("CAT_API_KEY", "test_api_key")
    os.environ.setdefault("CAT_ADMIN_DEFAULT_PASSWORD", "test_admin_password")
    os.environ.setdefault("CAT_CRYPTO_KEY", "test_only_crypto_key_0123456789_abcdefghij")
    os.environ.setdefault("CAT_CRYPTO_SALT", "test_only_crypto_salt_0123456789_abcdefghij")
    os.environ.setdefault("CAT_JWT_SECRET", "test_only_jwt_secret_0123456789_abcdefghij")
    os.environ.setdefault("CAT_REDIS_HOST", "127.0.0.1")
    os.environ.setdefault("CAT_REDIS_PORT", "6379")
    os.environ.setdefault("CAT_REDIS_DB", "1")

    import cat_alog  # noqa: E402
    from cat.rabbit_hole.phases import IngestionSource  # noqa: E402

    class FakeStore:
        """In-memory vector store: filters by metadata and rejects any write."""

        def __init__(self, records):
            self.records = list(records)
            self.calls = []
            self.writes = []

        async def get_all_tenant_points(
            self, collection_name, metadata=None, limit=None, offset=None,
            with_vectors=True,
        ):
            self.calls.append((collection_name, metadata, with_vectors))
            records = self.records
            if metadata:
                records = [
                    record for record in records
                    if all(
                        ((record.payload or {}).get("metadata", {}) or {}).get(key) == value
                        for key, value in metadata.items()
                    )
                ]
            return list(records), None

        async def add_points_to_tenant(self, *args, **kwargs):
            self.writes.append(("add", args, kwargs))
            raise AssertionError("diagnose must never write points")

        async def delete_tenant_points_by_ids(self, *args, **kwargs):
            self.writes.append(("delete", args, kwargs))
            raise AssertionError("diagnose must never delete points")

    class FakeCat:
        def __init__(self, store):
            self.vector_memory_handler = store
            self.agent_key = "agent"
            self.id = "chat"

    def _card(source, page_content=None, full_card=None, **extra_meta):
        if page_content is None:
            page_content = "# CATALOGUE CARD\n\n## Summary\n\nfake summary\n"
        if full_card is None:
            full_card = page_content
        metadata = {
            "source": source,
            "is_catalogue_card": True,
            "full_card": full_card,
        }
        metadata.update(extra_meta)
        return SimpleNamespace(
            payload={"page_content": page_content, "metadata": metadata}
        )

    def _chunk(source, text="chunk body", **extra_meta):
        metadata = {"source": source, "chunk_index": 0}
        metadata.update(extra_meta)
        return SimpleNamespace(payload={"page_content": text, "metadata": metadata})

    def _source(name, chat_id=None):
        return IngestionSource("agent", chat_id, name)

    async def _diagnose(records, name="report.pdf", chat_id=None, phase=None):
        store = FakeStore(records)
        cat = FakeCat(store)
        phase = phase or cat_alog.CatalogCardsPhase()
        diagnosis = await phase.diagnose(_source(name, chat_id), cat)
        return diagnosis, store

    def _codes(diagnosis):
        return [finding.code for finding in diagnosis.findings]

    async def test_card_present_non_empty_ok():
        card = _card("report.pdf")
        diagnosis, store = await _diagnose([card, _chunk("report.pdf")])
        assert diagnosis.status == "ok", diagnosis
        assert diagnosis.findings == (), diagnosis
        assert diagnosis.phase_id == "catalog_cards", diagnosis
        assert all(
            with_vectors is False for _, _, with_vectors in store.calls
        ), store.calls
        assert all(
            collection == "declarative" for collection, _, _ in store.calls
        ), store.calls
        assert store.writes == [], store.writes

    async def test_chat_scoped_uses_episodic_collection():
        card = _card("chat.pdf", chat_id="chat1")
        diagnosis, store = await _diagnose(
            [card, _chunk("chat.pdf", chat_id="chat1")],
            name="chat.pdf",
            chat_id="chat1",
        )
        assert diagnosis.status == "ok", diagnosis
        assert all(
            collection == "episodic" for collection, _, _ in store.calls
        ), store.calls

    async def test_chat_scoped_metadata_filters_include_chat_id():
        card = _card("chat.pdf", chat_id="chat1")
        diagnosis, store = await _diagnose(
            [card, _chunk("chat.pdf", chat_id="chat1")],
            name="chat.pdf",
            chat_id="chat1",
        )
        assert diagnosis.status == "ok", diagnosis
        filters = [metadata for _, metadata, _ in store.calls]
        assert filters == [
            {"source": "chat.pdf", "chat_id": "chat1", "is_catalogue_card": True},
            {"source": "chat.pdf", "chat_id": "chat1"},
        ], filters

    async def test_card_missing_with_chunks():
        diagnosis, store = await _diagnose([
            _chunk("report.pdf"),
            _chunk("report.pdf", chunk_index=1),
        ])
        assert diagnosis.status == "findings", diagnosis
        assert _codes(diagnosis) == ["catalog.card_missing"], diagnosis
        finding = diagnosis.findings[0]
        assert finding.severity == "warning", finding
        assert finding.count == 2, finding
        assert "report.pdf" in finding.detail, finding
        assert store.writes == [], store.writes

    async def test_empty_page_content_summary_empty():
        card = _card(
            "report.pdf",
            page_content="   ",
            full_card="# CATALOGUE CARD\n\n## Summary\n\nx\n",
        )
        diagnosis, _ = await _diagnose([card, _chunk("report.pdf")])
        assert diagnosis.status == "findings", diagnosis
        assert _codes(diagnosis) == ["catalog.summary_empty"], diagnosis
        finding = diagnosis.findings[0]
        assert finding.severity == "warning", finding
        assert finding.count == 1, finding

    async def test_empty_full_card_summary_empty():
        card = _card(
            "report.pdf",
            page_content="# CATALOGUE CARD\n\n## Summary\n\nx\n",
            full_card="",
        )
        diagnosis, _ = await _diagnose([card, _chunk("report.pdf")])
        assert diagnosis.status == "findings", diagnosis
        assert _codes(diagnosis) == ["catalog.summary_empty"], diagnosis
        assert diagnosis.findings[0].severity == "warning", diagnosis

    async def test_stale_metadata_chunk_only_keys():
        card = _card(
            "report.pdf",
            page=3,
            chunk_index=0,
            source_chunks=[{"text": "x"}],
        )
        diagnosis, _ = await _diagnose([card, _chunk("report.pdf")])
        assert diagnosis.status == "findings", diagnosis
        assert _codes(diagnosis) == ["catalog.stale_metadata"], diagnosis
        finding = diagnosis.findings[0]
        assert finding.severity == "warning", finding
        assert finding.count == 1, finding
        for key in ("page", "chunk_index", "source_chunks"):
            assert key in finding.detail, finding.detail

    async def test_start_index_alone_is_not_stale():
        card = _card("report.pdf", start_index=0)
        diagnosis, _ = await _diagnose([card, _chunk("report.pdf")])
        assert diagnosis.status == "ok", diagnosis
        assert diagnosis.findings == (), diagnosis

    async def test_inactive_phase_skipped_with_reason():
        class InactivePhase(cat_alog.CatalogCardsPhase):
            async def applies_to(self, source, cat):
                return False, "catalogue disabled"

        diagnosis, store = await _diagnose(
            [_chunk("report.pdf")], phase=InactivePhase()
        )
        assert diagnosis.status == "skipped", diagnosis
        assert diagnosis.reason == "catalogue disabled", diagnosis
        assert diagnosis.findings == (), diagnosis
        assert store.calls == [], store.calls

    async def test_no_chunks_and_no_card_ok():
        diagnosis, store = await _diagnose([])
        assert diagnosis.status == "ok", diagnosis
        assert diagnosis.findings == (), diagnosis
        assert store.writes == [], store.writes

    async def test_image_point_is_not_a_chunk():
        image = SimpleNamespace(payload={
            "page_content": "[Image] report.pdf",
            "metadata": {
                "source": "report.pdf",
                "image": True,
                "image_file": "report_img.png",
            },
        })
        diagnosis, _ = await _diagnose([image])
        assert diagnosis.status == "ok", diagnosis
        assert diagnosis.findings == (), diagnosis

    async def test_store_failure_returns_failed():
        class RaisingStore:
            async def get_all_tenant_points(self, *args, **kwargs):
                raise RuntimeError("store down")

        cat = FakeCat(RaisingStore())
        diagnosis = await cat_alog.CatalogCardsPhase().diagnose(
            _source("report.pdf"), cat
        )
        assert diagnosis.status == "failed", diagnosis
        assert "store down" in (diagnosis.reason or ""), diagnosis

    TESTS = [
        value for key, value in dict(globals()).items()
        if key.startswith("test_") and asyncio.iscoroutinefunction(value)
    ]

    async def run_all():
        failed = 0
        for test in TESTS:
            try:
                await test()
                print(f"PASS {test.__name__}")
            except Exception:  # noqa: BLE001 - report every failure
                failed += 1
                print(f"FAIL {test.__name__}")
                traceback.print_exc()
        print(f"\ntest_catalog_diagnosis: {len(TESTS) - failed}/{len(TESTS)} passed")
        return failed

    async def show_empty_card():
        card = _card("report.pdf", page_content="", full_card="")
        diagnosis, _ = await _diagnose([card, _chunk("report.pdf")])
        assert diagnosis.status == "findings", diagnosis
        assert _codes(diagnosis) == ["catalog.summary_empty"], diagnosis
        finding = diagnosis.findings[0]
        print("status:", diagnosis.status)
        print("finding:", finding.code, finding.severity, finding.detail)
        return 0

    if "--case" in sys.argv:
        case = sys.argv[sys.argv.index("--case") + 1]
        if case == "empty-card":
            sys.exit(asyncio.run(show_empty_card()))
        raise SystemExit(f"unknown case: {case}")

    sys.exit(1 if asyncio.run(run_all()) else 0)
