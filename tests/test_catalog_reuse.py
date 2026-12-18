"""Standalone regression suite for ``CatalogCardsPhase`` content reuse.

Covers the content-keyed reuse of the catalogue cards:

- ``reuse_key`` excludes the source name and changes with the phase settings
  and the upstream parsing/embedding reuse keys;
- two identical-content sources (different names) produce one card build: the
  second source gets the card/segment points by copy, with deterministic ids
  and no duplicate points when the embedding phase already copied them;
- a stale donor card hash raises ``ReuseStale`` and falls through to ``process``;
- a donor without card points returns ``None`` (the phase processes).

Import-safe per plugin rules: the host imports every ``.py`` under the plugin
folder, so the ENTIRE body lives inside ``if __name__ == "__main__":`` and
importing this file executes zero code. No network, no Redis, no real vector
store: in-memory fakes only.

Run from the host venv with the core checkout on ``PYTHONPATH``:

    python tests/test_catalog_reuse.py
"""

if __name__ == "__main__":
    import asyncio
    import copy as copy_mod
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
    from cat.rabbit_hole.phases import (  # noqa: E402
        IngestionSource,
        ReuseDonor,
        ReuseStale,
    )
    from cat.services.memory.models import VectorMemoryType  # noqa: E402

    DEC = str(VectorMemoryType.DECLARATIVE)
    EPS = str(VectorMemoryType.EPISODIC)

    class FakeStore:
        """In-memory vector store: metadata filtering, upsert by id, delete by id."""

        def __init__(self, by_collection=None):
            self.by_collection = {
                name: list(records) for name, records in (by_collection or {}).items()
            }
            self.added = []
            self.deleted = []

        async def get_all_tenant_points(
            self, collection_name, metadata=None, limit=None, offset=None,
            with_vectors=True,
        ):
            records = self.by_collection.get(collection_name, [])
            if metadata:
                records = [
                    record for record in records
                    if all(
                        ((record.payload or {}).get("metadata", {}) or {}).get(key) == value
                        for key, value in metadata.items()
                    )
                ]
            return list(records), None

        async def add_points_to_tenant(self, collection_name, points):
            points = list(points)
            self.added.append((collection_name, points))
            store = self.by_collection.setdefault(collection_name, [])
            new_ids = {point.id for point in points}
            store[:] = [
                record for record in store if getattr(record, "id", None) not in new_ids
            ]
            for point in points:
                store.append(
                    SimpleNamespace(id=point.id, payload=point.payload, vector=point.vector)
                )

        async def delete_tenant_points_by_ids(self, collection_name, points_ids):
            ids = set(points_ids)
            self.deleted.append((collection_name, ids))
            store = self.by_collection.get(collection_name, [])
            self.by_collection[collection_name] = [
                record for record in store if getattr(record, "id", None) not in ids
            ]

    class FakePlugin:
        def __init__(self, settings):
            self._settings = settings

        async def load_settings(self):
            return dict(self._settings)

    class FakePluginManager:
        def __init__(self, settings):
            self._settings = settings

        def get_plugin(self):
            return FakePlugin(self._settings)

    class FakeCat:
        def __init__(self, store, settings=None):
            self.agent_key = "agent"
            self.id = "chat"
            self.vector_memory_handler = store
            self.plugin_manager = FakePluginManager(settings or {})
            self.file_manager = None

    class FakeEmbedder:
        def __init__(self, max_tokens=20):
            self.max_input_tokens = max_tokens

        def _estimate_tokens(self, text):
            return max(1, len(text.split()))

        def embed_documents(self, texts):
            return [[float(len(text))] for text in texts]

    def _chunk_record(source, hash_value, text="same content"):
        return SimpleNamespace(
            id=f"chunk-{source}",
            payload={
                "page_content": text,
                "metadata": {
                    "source": source,
                    "hash": hash_value,
                    "chunk_index": 0,
                },
            },
            vector=[0.1],
        )

    def _source(name, chat_id=None):
        return IngestionSource("agent", chat_id, name)

    def _cards(store, source, collection=DEC):
        return [
            record for record in store.by_collection.get(collection, [])
            if ((record.payload or {}).get("metadata") or {}).get("source") == source
            and ((record.payload or {}).get("metadata") or {}).get("is_catalogue_card") is True
        ]

    summary_calls = []
    current_hash = {"value": "H"}

    async def _fake_summary(cat, prompt):
        summary_calls.append(prompt)
        return " ".join(f"word{i}" for i in range(300))

    async def _fake_embedder(cat):
        return FakeEmbedder(20)

    async def _fake_llm_identity(cat):
        return "llm-test"

    def _fake_read_chunks(file_manager, agent_id, chat_id, source):
        return ([SimpleNamespace(metadata={"hash": current_hash["value"]})], [])

    async def test_reuse_key_excludes_source_name_and_tracks_inputs():
        cat = FakeCat(FakeStore(), settings={"max_summary_words": 200})
        phase = cat_alog.CatalogCardsPhase()
        phase.upstream_reuse_keys = {"parsing_chunking": "p1", "embedding": "e1"}
        key_a = await phase.reuse_key(_source("a.pdf"), cat)
        key_b = await phase.reuse_key(_source("b.pdf"), cat)
        assert key_a is not None, "a complete upstream key must produce a reuse key"
        assert key_a == key_b, "the source name must not be part of the reuse key"

        phase.upstream_reuse_keys = {"embedding": "e1"}
        assert await phase.reuse_key(_source("a.pdf"), cat) is None, (
            "a missing parsing key must disable reuse"
        )
        phase.upstream_reuse_keys = {"parsing_chunking": "p1"}
        assert await phase.reuse_key(_source("a.pdf"), cat) is None, (
            "a missing embedding key must disable reuse"
        )

        phase.upstream_reuse_keys = {"parsing_chunking": "p1", "embedding": "e1"}
        cat_settings = FakeCat(FakeStore(), settings={"max_summary_words": 201})
        assert await phase.reuse_key(_source("a.pdf"), cat_settings) != key_a, (
            "a catalogue settings change must change the reuse key"
        )
        phase.upstream_reuse_keys = {"parsing_chunking": "p2", "embedding": "e1"}
        assert await phase.reuse_key(_source("a.pdf"), cat) != key_a, (
            "a parsing key change must change the reuse key"
        )
        phase.upstream_reuse_keys = {"parsing_chunking": "p1", "embedding": "e2"}
        assert await phase.reuse_key(_source("a.pdf"), cat) != key_a, (
            "an embedding key change must change the reuse key"
        )

    async def test_copy_reuses_card_and_segments_without_rebuild():
        summary_calls.clear()
        current_hash["value"] = "H"
        store = FakeStore({DEC: [_chunk_record("donor.pdf", "H")]})
        cat = FakeCat(store)
        phase = cat_alog.CatalogCardsPhase()

        donor = _source("donor.pdf")
        result = await phase.process(donor, cat)
        assert result.status == "done", result
        assert len(summary_calls) == 1, "the donor card must be built once"
        donor_cards = _cards(store, "donor.pdf")
        assert len(donor_cards) > 1, "the oversized card must be segmented"

        copy_source = _source("copy.pdf")
        copy_result = await phase.copy(
            ReuseDonor("agent", None, "donor.pdf"), copy_source, cat
        )
        assert copy_result is not None and copy_result.status == "done", copy_result
        assert copy_result.processed == len(donor_cards), copy_result
        assert len(summary_calls) == 1, "copy must not rebuild the card"

        copy_cards = _cards(store, "copy.pdf")
        assert len(copy_cards) == len(donor_cards), "every segment must be copied"
        assert all(
            ((record.payload or {}).get("metadata") or {}).get("source") == "copy.pdf"
            for record in copy_cards
        ), "the copied card must be renamed for the new source"
        assert all(
            ((record.payload or {}).get("metadata") or {}).get("hash") == "H"
            for record in copy_cards
        ), "the copied card must keep the content hash"
        donor_sorted = sorted(
            donor_cards,
            key=lambda record: (
                ((record.payload or {}).get("metadata") or {}).get("start_index", 0)
            ),
        )
        copy_sorted = sorted(
            copy_cards,
            key=lambda record: (
                ((record.payload or {}).get("metadata") or {}).get("start_index", 0)
            ),
        )
        for index, (donor_card, copy_card) in enumerate(zip(donor_sorted, copy_sorted)):
            meta = (copy_card.payload or {}).get("metadata") or {}
            expected_id = cat_alog._catalogue_card_point_id(
                "agent", None, "copy.pdf", index, start_index=meta.get("start_index"),
            )
            assert copy_card.id == expected_id, (
                f"copied segment {index} must use the deterministic card id"
            )
            assert copy_card.vector == donor_card.vector, "the vector must be copied"
            assert (copy_card.payload or {}).get("page_content") == (
                (donor_card.payload or {}).get("page_content")
            ), "the card text must be copied"
        assert len(_cards(store, "donor.pdf")) == len(donor_cards), (
            "the donor card must stay untouched"
        )

        # Simulate the embedding phase having already copied the donor card
        # points for a third source with fresh uuid ids: the catalog copy must
        # replace them, never duplicate them.
        for index, donor_card in enumerate(donor_cards):
            payload = copy_mod.deepcopy(donor_card.payload)
            payload["id"] = f"random-{index}"
            payload["metadata"]["source"] = "copy2.pdf"
            store.by_collection[DEC].append(
                SimpleNamespace(id=f"random-{index}", payload=payload, vector=donor_card.vector)
            )
        copy2 = _source("copy2.pdf")
        result2 = await phase.copy(
            ReuseDonor("agent", None, "donor.pdf"), copy2, cat
        )
        assert result2 is not None and result2.status == "done", result2
        cards2 = _cards(store, "copy2.pdf")
        assert len(cards2) == len(donor_cards), (
            "points already copied by the embedding phase must not be duplicated"
        )
        assert all(not record.id.startswith("random-") for record in cards2), (
            "the embedding-copied card points must be replaced by canonical ids"
        )

    async def test_stale_donor_card_raises_and_falls_through_to_process():
        summary_calls.clear()
        current_hash["value"] = "H"
        store = FakeStore({DEC: [_chunk_record("donor.pdf", "H")]})
        cat = FakeCat(store)
        phase = cat_alog.CatalogCardsPhase()
        donor = _source("donor.pdf")
        assert (await phase.process(donor, cat)).status == "done"
        assert len(summary_calls) == 1

        current_hash["value"] = "OTHER"
        copy_source = _source("copy.pdf")
        try:
            await phase.copy(ReuseDonor("agent", None, "donor.pdf"), copy_source, cat)
            raise AssertionError("a stale donor card must raise ReuseStale")
        except ReuseStale:
            pass
        assert _cards(store, "copy.pdf") == [], (
            "a stale donor must not write any card point"
        )

        # The engine falls through to process after ReuseStale.
        store.by_collection[DEC].append(_chunk_record("copy.pdf", "OTHER"))
        result = await phase.process(copy_source, cat)
        assert result.status == "done", result
        assert len(summary_calls) == 2, "the stale donor must fall through to process"
        assert _cards(store, "copy.pdf"), "process must build the card for the source"

    async def test_copy_without_donor_cards_returns_none():
        current_hash["value"] = "H"
        store = FakeStore()
        cat = FakeCat(store)
        phase = cat_alog.CatalogCardsPhase()
        result = await phase.copy(
            ReuseDonor("agent", None, "ghost.pdf"), _source("copy.pdf"), cat
        )
        assert result is None, "a donor without card points must let the phase process"

    async def test_build_catalogue_card_drops_chunk_only_metadata():
        seed = {
            "source": "report.pdf",
            "hash": "H",
            "start_index": 12,
            "custom": "keep",
            "source_chunks": [{"text": "x"}],
            "page": 3,
            "page_number": 4,
            "chunk_index": 2,
            "is_catalogue_card": True,
            "full_card": "stale",
        }
        card, metadata = cat_alog._build_catalogue_card(
            "report.pdf", seed, "abstract", "summary"
        )
        for key in ("source_chunks", "page", "page_number", "chunk_index"):
            assert key not in metadata, f"chunk-only key {key} leaked into the card"
        assert metadata["source"] == "report.pdf"
        assert metadata["hash"] == "H"
        assert metadata["start_index"] == 12, "start_index must be preserved"
        assert metadata["custom"] == "keep"
        assert metadata["is_catalogue_card"] is True
        assert metadata["full_card"] == card
        assert "is_catalogue_card_segment" not in metadata
        assert seed["chunk_index"] == 2, "the caller's seed must not be mutated"

    async def test_copy_card_point_strips_legacy_chunk_only_metadata():
        legacy_meta = {
            "source": "donor.pdf",
            "hash": "H",
            "is_catalogue_card": True,
            "is_catalogue_card_segment": True,
            "full_card": "# CATALOGUE CARD\n\nbody\n",
            "start_index": 7,
            "source_chunks": [{"text": "x"}],
            "page": 1,
            "page_number": 2,
            "chunk_index": 0,
        }
        record = SimpleNamespace(
            id="legacy-id",
            payload={"page_content": "body", "metadata": legacy_meta},
            vector=[0.5],
        )
        point = cat_alog.CatalogCardsPhase._copy_card_point(
            record, _source("copy.pdf"), 0
        )
        meta = point.payload["metadata"]
        for key in ("source_chunks", "page", "page_number", "chunk_index"):
            assert key not in meta, f"chunk-only key {key} survived the copy"
        assert meta["source"] == "copy.pdf"
        assert meta["full_card"] == legacy_meta["full_card"]
        assert meta["is_catalogue_card"] is True
        assert meta["is_catalogue_card_segment"] is True
        assert meta["start_index"] == 7
        assert point.id == cat_alog._catalogue_card_point_id(
            "agent", None, "copy.pdf", 0, start_index=7
        )
        assert legacy_meta["chunk_index"] == 0, "the donor metadata must not be mutated"

    async def test_built_and_copied_cards_have_no_stale_metadata_finding():
        summary_calls.clear()
        current_hash["value"] = "H"
        store = FakeStore({DEC: [_chunk_record("donor.pdf", "H")]})
        cat = FakeCat(store)
        phase = cat_alog.CatalogCardsPhase()
        donor = _source("donor.pdf")
        assert (await phase.process(donor, cat)).status == "done"
        built = await phase.diagnose(donor, cat)
        assert built.status == "ok", built
        assert "catalog.stale_metadata" not in [f.code for f in built.findings], built

        copy_source = _source("copy.pdf")
        assert (
            await phase.copy(ReuseDonor("agent", None, "donor.pdf"), copy_source, cat)
        ).status == "done"
        copied = await phase.diagnose(copy_source, cat)
        assert copied.status == "ok", copied
        assert "catalog.stale_metadata" not in [f.code for f in copied.findings], copied

    async def test_load_source_chunk_groups_ignores_other_source_records():
        class LeakyStore:
            async def get_all_tenant_points(
                self, collection_name, metadata=None, limit=None, offset=None,
                with_vectors=True,
            ):
                if collection_name != DEC:
                    return [], None
                return [
                    _chunk_record("copy_2.pdf", "H", text="wanted body"),
                    _chunk_record("copy.pdf", "H", text="other body"),
                ], None

        groups = await cat_alog._load_source_chunk_groups(
            LeakyStore(), "copy_2.pdf", "agent"
        )
        assert len(groups) == 1, groups
        _, _, points = groups[0]
        assert [p.payload["metadata"]["source"] for p in points] == ["copy_2.pdf"], (
            "a record of another source must never seed this source's card"
        )

    async def test_purge_removes_legacy_non_canonical_card_but_keeps_chunk():
        legacy_card = SimpleNamespace(
            id="legacy-random-uuid",
            payload={
                "page_content": "# CATALOGUE CARD\n\nbody\n",
                "metadata": {
                    "source": "legacy.pdf",
                    "is_catalogue_card": True,
                    "full_card": "# CATALOGUE CARD\n\nbody\n",
                    "chunk_index": 0,
                },
            },
        )
        flagged_chunk = SimpleNamespace(
            id="flagged-chunk",
            payload={
                "page_content": "real source body",
                "metadata": {
                    "source": "legacy.pdf",
                    "is_catalogue_card": True,
                    "full_card": "stale card",
                    "chunk_index": 0,
                },
            },
        )
        store = FakeStore({DEC: [legacy_card, flagged_chunk]})
        removed = await cat_alog._purge_existing_cards(
            store, DEC, "legacy.pdf", None, "test", "agent"
        )
        assert removed == 1, removed
        remaining = {record.id for record in store.by_collection[DEC]}
        assert remaining == {"flagged-chunk"}, remaining

    async def test_legacy_card_with_chunk_index_still_triggers_diagnostic():
        current_hash["value"] = "H"
        legacy = SimpleNamespace(
            id=cat_alog._catalogue_card_point_id("agent", None, "legacy.pdf", 0),
            payload={
                "page_content": "# CATALOGUE CARD\n\nbody\n",
                "metadata": {
                    "source": "legacy.pdf",
                    "is_catalogue_card": True,
                    "full_card": "# CATALOGUE CARD\n\nbody\n",
                    "chunk_index": 0,
                },
            },
            vector=[0.1],
        )
        store = FakeStore({DEC: [legacy, _chunk_record("legacy.pdf", "H")]})
        cat = FakeCat(store)
        diagnosis = await cat_alog.CatalogCardsPhase().diagnose(
            _source("legacy.pdf"), cat
        )
        assert diagnosis.status == "findings", diagnosis
        assert "catalog.stale_metadata" in [f.code for f in diagnosis.findings], diagnosis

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
        print(f"\ntest_catalog_reuse: {len(TESTS) - failed}/{len(TESTS)} passed")
        return failed

    async def show_happy():
        summary_calls.clear()
        current_hash["value"] = "H"
        store = FakeStore({DEC: [_chunk_record("donor.pdf", "H")]})
        cat = FakeCat(store)
        phase = cat_alog.CatalogCardsPhase()
        donor = _source("donor.pdf")
        await phase.process(donor, cat)
        donor_cards = _cards(store, "donor.pdf")
        copy_source = _source("copy.pdf")
        result = await phase.copy(
            ReuseDonor("agent", None, "donor.pdf"), copy_source, cat
        )
        copy_cards = _cards(store, "copy.pdf")
        print("donor card segments:", len(donor_cards))
        print("summary builds:", len(summary_calls))
        print("copy result:", result)
        print("copy card segments:", len(copy_cards))
        print("copy card sources:", sorted({
            ((record.payload or {}).get("metadata") or {}).get("source")
            for record in copy_cards
        }))
        assert result is not None and result.status == "done"
        assert len(summary_calls) == 1
        assert len(copy_cards) == len(donor_cards)
        return 0

    async def show_failure():
        summary_calls.clear()
        current_hash["value"] = "H"
        store = FakeStore({DEC: [_chunk_record("donor.pdf", "H")]})
        cat = FakeCat(store)
        phase = cat_alog.CatalogCardsPhase()
        donor = _source("donor.pdf")
        await phase.process(donor, cat)
        current_hash["value"] = "OTHER"
        copy_source = _source("copy.pdf")
        try:
            await phase.copy(ReuseDonor("agent", None, "donor.pdf"), copy_source, cat)
            raise AssertionError("expected ReuseStale")
        except ReuseStale as exc:
            print("ReuseStale:", exc)
        store.by_collection[DEC].append(_chunk_record("copy.pdf", "OTHER"))
        result = await phase.process(copy_source, cat)
        print("process result:", result)
        print("summary builds:", len(summary_calls))
        print("copy card segments:", len(_cards(store, "copy.pdf")))
        assert result.status == "done"
        assert len(summary_calls) == 2
        assert _cards(store, "copy.pdf")
        return 0

    original_summary = cat_alog._run_summary_agent
    original_embedder = cat_alog._resolve_embedder
    original_llm_identity = cat_alog._agent_llm_identity
    original_read_chunks = cat_alog.chunks.read_chunks
    cat_alog._run_summary_agent = _fake_summary
    cat_alog._resolve_embedder = _fake_embedder
    cat_alog._agent_llm_identity = _fake_llm_identity
    cat_alog.chunks.read_chunks = _fake_read_chunks
    try:
        if "--case" in sys.argv:
            case = sys.argv[sys.argv.index("--case") + 1]
            if case == "happy":
                sys.exit(asyncio.run(show_happy()))
            if case == "failure":
                sys.exit(asyncio.run(show_failure()))
            raise SystemExit(f"unknown case: {case}")
        sys.exit(1 if asyncio.run(run_all()) else 0)
    finally:
        cat_alog._run_summary_agent = original_summary
        cat_alog._resolve_embedder = original_embedder
        cat_alog._agent_llm_identity = original_llm_identity
        cat_alog.chunks.read_chunks = original_read_chunks
