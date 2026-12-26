"""Standalone regression suite for ``CatalogCardsPhase`` content reuse.

Covers the content-keyed reuse of the catalogue cards:

- ``reuse_key`` excludes the source name and changes with the phase settings
  and the upstream parsing/embedding reuse keys;
- two identical-content sources (different names) produce one card build: the
  second source gets the card/segment points by copy, with deterministic ids
  and no duplicate points when the embedding phase already copied them;
- a stale donor card hash raises ``ReuseStale`` and falls through to ``process``;
- a donor without card points returns ``None`` (the phase processes);
- a donor from another agent is read through that agent's tenant handler,
  copied with source-derived ids/header/tenant_id, and leaves the donor store
  untouched; missing lizard/donor cat/handler and donor read errors return
  ``None`` (the phase processes).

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

        def __init__(self, by_collection=None, agent_id=None):
            self.by_collection = {
                name: list(records) for name, records in (by_collection or {}).items()
            }
            self.agent_id = agent_id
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
            if self.agent_id is not None:
                for point in points:
                    point.payload["tenant_id"] = self.agent_id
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
        def __init__(
            self, store, settings=None, agent_key="agent", lizard=None,
            llm_identity="llm-test",
        ):
            self.agent_key = agent_key
            self.id = "chat"
            self.vector_memory_handler = store
            self.plugin_manager = FakePluginManager(settings or {})
            self.file_manager = None
            self.lizard = lizard
            self.llm_identity = llm_identity

    class FakeLizard:
        """Fake CheshireCat registry: maps agent ids to their FakeCat."""

        def __init__(self, cats=None, error=None):
            self.cats = dict(cats or {})
            self.error = error
            self.requested = []

        async def get_cheshire_cat(self, agent_id):
            self.requested.append(agent_id)
            if self.error is not None:
                raise self.error
            return self.cats.get(agent_id)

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

    def _source(name, chat_id=None, agent_id="agent"):
        return IngestionSource(agent_id, chat_id, name)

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
        return getattr(cat, "llm_identity", "llm-test")

    def _fake_read_chunks_payload(file_manager, agent_id, chat_id, source):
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

    async def test_reuse_key_changes_with_llm_identity():
        phase = cat_alog.CatalogCardsPhase()
        phase.upstream_reuse_keys = {"parsing_chunking": "p1", "embedding": "e1"}
        cat_a = FakeCat(FakeStore(), agent_key="agent-a", llm_identity="LLM:model-a")
        cat_b = FakeCat(FakeStore(), agent_key="agent-a", llm_identity="LLM:model-b")
        key_a = await phase.reuse_key(_source("a.pdf", agent_id="agent-a"), cat_a)
        key_b = await phase.reuse_key(_source("a.pdf", agent_id="agent-a"), cat_b)
        assert key_a is not None and key_b is not None, (key_a, key_b)
        assert key_a != key_b, "a different agent LLM identity must change the reuse key"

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
            expected_page_content = (
                (donor_card.payload or {}).get("page_content") or ""
            ).replace(
                "## Source file or URL: donor.pdf",
                "## Source file or URL: copy.pdf",
            )
            assert (copy_card.payload or {}).get("page_content") == expected_page_content, (
                "the card text must be copied with the source header rewritten"
            )
            expected_full_card = (
                ((donor_card.payload or {}).get("metadata") or {}).get("full_card") or ""
            ).replace(
                "## Source file or URL: donor.pdf",
                "## Source file or URL: copy.pdf",
            )
            assert meta.get("full_card") == expected_full_card, (
                "the full card must be copied with the source header rewritten"
            )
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

    async def test_copy_card_point_rewrites_source_header_and_tenant():
        donor_card = (
            "\n# CATALOGUE CARD\n\n"
            "## Source file or URL: donor.pdf\n\n"
            "## Initial page\n\n"
            "abstract body\n\n"
            "## Summary\n\n"
            "summary body\n"
        )
        legacy_meta = {
            "source": "donor.pdf",
            "hash": "H",
            "tenant_id": "donor-agent",
            "is_catalogue_card": True,
            "full_card": donor_card,
            "start_index": 0,
        }
        record = SimpleNamespace(
            id="donor-id",
            payload={
                "id": "donor-id",
                "tenant_id": "donor-agent",
                "page_content": donor_card,
                "metadata": legacy_meta,
            },
            vector=[0.5],
        )
        point = cat_alog.CatalogCardsPhase._copy_card_point(
            record, _source("copy.pdf", agent_id="source-agent"), 0
        )
        expected_card = donor_card.replace(
            "## Source file or URL: donor.pdf",
            "## Source file or URL: copy.pdf",
        )
        assert point.payload["tenant_id"] == "source-agent", (
            "the copied payload must carry the source tenant_id"
        )
        assert "tenant_id" not in point.payload["metadata"], (
            "the donor metadata tenant_id must not survive the copy"
        )
        assert point.payload["page_content"] == expected_card, (
            "the card text header must be rewritten to the source name"
        )
        assert point.payload["metadata"]["full_card"] == expected_card, (
            "the full_card header must be rewritten to the source name"
        )
        assert "## Summary\n\nsummary body\n" in point.payload["page_content"], (
            "the summary body must be preserved"
        )
        assert "## Summary\n\nsummary body\n" in point.payload["metadata"]["full_card"], (
            "the full_card summary body must be preserved"
        )
        assert point.id == cat_alog._catalogue_card_point_id(
            "source-agent", None, "copy.pdf", 0, start_index=0
        )
        assert legacy_meta["tenant_id"] == "donor-agent", (
            "the donor metadata must not be mutated"
        )
        assert record.payload["tenant_id"] == "donor-agent", (
            "the donor payload must not be mutated"
        )

    async def test_copy_cross_agent_happy_path():
        summary_calls.clear()
        current_hash["value"] = "H"
        donor_store = FakeStore(
            {DEC: [_chunk_record("donor.pdf", "H")]}, agent_id="donor-agent"
        )
        donor_cat = FakeCat(donor_store, agent_key="donor-agent")
        phase = cat_alog.CatalogCardsPhase()
        donor_source = _source("donor.pdf", agent_id="donor-agent")
        assert (await phase.process(donor_source, donor_cat)).status == "done"
        assert len(summary_calls) == 1, "the donor card must be built once"
        donor_cards = _cards(donor_store, "donor.pdf")
        assert len(donor_cards) > 1, "the oversized donor card must be segmented"
        donor_snapshot = copy_mod.deepcopy([
            (record.id, record.payload, record.vector)
            for record in donor_store.by_collection[DEC]
        ])

        source_store = FakeStore(agent_id="source-agent")
        lizard = FakeLizard({"donor-agent": donor_cat})
        source_cat = FakeCat(
            source_store, agent_key="source-agent", lizard=lizard
        )
        copy_source = _source("copy.pdf", agent_id="source-agent")
        result = await phase.copy(
            ReuseDonor("donor-agent", None, "donor.pdf"), copy_source, source_cat
        )
        assert result is not None and result.status == "done", result
        assert result.processed == len(donor_cards), result
        assert len(summary_calls) == 1, "cross-agent copy must not rebuild the card"
        assert lizard.requested == ["donor-agent"], lizard.requested

        copy_cards = _cards(source_store, "copy.pdf")
        assert len(copy_cards) == len(donor_cards), "every segment must be copied"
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
                "source-agent", None, "copy.pdf", index,
                start_index=meta.get("start_index"),
            )
            assert copy_card.id == expected_id, (
                f"copied segment {index} must use the source-agent card id"
            )
            assert (copy_card.payload or {}).get("tenant_id") == "source-agent", (
                "the copied card must carry the source tenant_id"
            )
            assert "tenant_id" not in meta, (
                "the copied card metadata must not carry a tenant_id"
            )
            assert meta.get("source") == "copy.pdf", (
                "the copied card must be renamed for the source"
            )
            full_card = str(meta.get("full_card") or "")
            assert "## Source file or URL: copy.pdf" in full_card, full_card
            assert "## Source file or URL: donor.pdf" not in full_card, full_card
            assert "## Summary" in full_card and "word0" in full_card, (
                "the summary body must be preserved"
            )
            page_content = str((copy_card.payload or {}).get("page_content") or "")
            if "## Source file or URL:" in page_content:
                assert "## Source file or URL: copy.pdf" in page_content, page_content
                assert "## Source file or URL: donor.pdf" not in page_content, page_content
            assert copy_card.vector == donor_card.vector, "the vector must be copied"

        donor_after = [
            (record.id, record.payload, record.vector)
            for record in donor_store.by_collection[DEC]
        ]
        assert donor_after == donor_snapshot, "the donor store must stay untouched"
        assert all(
            (record.payload or {}).get("tenant_id") == "donor-agent"
            for record in donor_cards
        ), "the donor points must keep their tenant_id"
        assert all(
            "## Source file or URL: donor.pdf"
            in str(((record.payload or {}).get("metadata") or {}).get("full_card") or "")
            for record in donor_cards
        ), "the donor card header must stay untouched"

    async def test_copy_cross_agent_missing_lizard_returns_none():
        current_hash["value"] = "H"
        source_store = FakeStore(agent_id="source-agent")
        source_cat = FakeCat(source_store, agent_key="source-agent", lizard=None)
        phase = cat_alog.CatalogCardsPhase()
        result = await phase.copy(
            ReuseDonor("donor-agent", None, "donor.pdf"),
            _source("copy.pdf", agent_id="source-agent"),
            source_cat,
        )
        assert result is None, "a missing lizard must be a dedup miss"
        assert source_store.added == [], "a dedup miss must not write source points"

    async def test_copy_cross_agent_missing_donor_cat_returns_none():
        current_hash["value"] = "H"
        source_store = FakeStore(agent_id="source-agent")
        lizard = FakeLizard({})
        source_cat = FakeCat(source_store, agent_key="source-agent", lizard=lizard)
        phase = cat_alog.CatalogCardsPhase()
        result = await phase.copy(
            ReuseDonor("donor-agent", None, "donor.pdf"),
            _source("copy.pdf", agent_id="source-agent"),
            source_cat,
        )
        assert result is None, "a missing donor agent must be a dedup miss"
        assert lizard.requested == ["donor-agent"], lizard.requested
        assert source_store.added == [], "a dedup miss must not write source points"

    async def test_copy_cross_agent_missing_donor_handler_returns_none():
        current_hash["value"] = "H"
        donor_cat = SimpleNamespace(agent_key="donor-agent")
        lizard = FakeLizard({"donor-agent": donor_cat})
        source_store = FakeStore(agent_id="source-agent")
        source_cat = FakeCat(source_store, agent_key="source-agent", lizard=lizard)
        phase = cat_alog.CatalogCardsPhase()
        result = await phase.copy(
            ReuseDonor("donor-agent", None, "donor.pdf"),
            _source("copy.pdf", agent_id="source-agent"),
            source_cat,
        )
        assert result is None, "a donor without a vector handler must be a dedup miss"
        assert source_store.added == [], "a dedup miss must not write source points"

    async def test_copy_cross_agent_donor_lookup_error_returns_none():
        current_hash["value"] = "H"
        lizard = FakeLizard(error=RuntimeError("agent lookup failed"))
        source_store = FakeStore(agent_id="source-agent")
        source_cat = FakeCat(source_store, agent_key="source-agent", lizard=lizard)
        phase = cat_alog.CatalogCardsPhase()
        result = await phase.copy(
            ReuseDonor("donor-agent", None, "donor.pdf"),
            _source("copy.pdf", agent_id="source-agent"),
            source_cat,
        )
        assert result is None, "a donor lookup failure must be a dedup miss"
        assert source_store.added == [], "a dedup miss must not write source points"

    async def test_copy_cross_agent_donor_read_error_returns_none():
        current_hash["value"] = "H"

        class FailingStore:
            async def get_all_tenant_points(self, *args, **kwargs):
                raise RuntimeError("incompatible handler")

        donor_cat = FakeCat(FailingStore(), agent_key="donor-agent")
        lizard = FakeLizard({"donor-agent": donor_cat})
        source_store = FakeStore(agent_id="source-agent")
        source_cat = FakeCat(source_store, agent_key="source-agent", lizard=lizard)
        phase = cat_alog.CatalogCardsPhase()
        result = await phase.copy(
            ReuseDonor("donor-agent", None, "donor.pdf"),
            _source("copy.pdf", agent_id="source-agent"),
            source_cat,
        )
        assert result is None, "a donor handler read error must be a dedup miss"
        assert source_store.added == [], "a dedup miss must not write source points"

    async def test_copy_cross_agent_stale_hash_raises():
        summary_calls.clear()
        current_hash["value"] = "H"
        donor_store = FakeStore(
            {DEC: [_chunk_record("donor.pdf", "H")]}, agent_id="donor-agent"
        )
        donor_cat = FakeCat(donor_store, agent_key="donor-agent")
        phase = cat_alog.CatalogCardsPhase()
        donor_source = _source("donor.pdf", agent_id="donor-agent")
        assert (await phase.process(donor_source, donor_cat)).status == "done"
        donor_cards = _cards(donor_store, "donor.pdf")
        donor_snapshot = copy_mod.deepcopy([
            (record.id, record.payload, record.vector)
            for record in donor_store.by_collection[DEC]
        ])

        current_hash["value"] = "OTHER"
        source_store = FakeStore(agent_id="source-agent")
        lizard = FakeLizard({"donor-agent": donor_cat})
        source_cat = FakeCat(source_store, agent_key="source-agent", lizard=lizard)
        try:
            await phase.copy(
                ReuseDonor("donor-agent", None, "donor.pdf"),
                _source("copy.pdf", agent_id="source-agent"),
                source_cat,
            )
            raise AssertionError("a stale cross-agent donor card must raise ReuseStale")
        except ReuseStale:
            pass
        assert _cards(source_store, "copy.pdf") == [], (
            "a stale donor must not write any source card point"
        )
        assert source_store.added == [], "a stale donor must not write source points"
        donor_after = [
            (record.id, record.payload, record.vector)
            for record in donor_store.by_collection[DEC]
        ]
        assert donor_after == donor_snapshot, "the donor store must stay untouched"
        assert len(donor_cards) > 1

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

    class PagingSpyStore:
        """In-memory vector store whose reads honor limit/offset and record every call."""

        def __init__(self, by_collection=None, agent_id=None, page_size=2):
            self.by_collection = {
                name: list(records) for name, records in (by_collection or {}).items()
            }
            self.agent_id = agent_id
            self.page_size = page_size
            self.calls = []
            self.added = []
            self.deleted = []

        async def get_all_tenant_points(
            self, collection_name, metadata=None, limit=None, offset=None,
            with_vectors=True,
        ):
            self.calls.append({
                "collection": collection_name,
                "limit": limit,
                "offset": offset,
                "metadata": dict(metadata or {}),
                "with_vectors": with_vectors,
            })
            records = self.by_collection.get(collection_name, [])
            if metadata:
                records = [
                    record for record in records
                    if all(
                        ((record.payload or {}).get("metadata", {}) or {}).get(key) == value
                        for key, value in metadata.items()
                    )
                ]
            if limit is None:
                return list(records), None
            start = int(offset or 0)
            page_limit = min(int(limit), self.page_size)
            page = records[start:start + page_limit]
            next_offset = (
                start + len(page) if start + len(page) < len(records) else None
            )
            return page, next_offset

        async def add_points_to_tenant(self, collection_name, points):
            points = list(points)
            if self.agent_id is not None:
                for point in points:
                    point.payload["tenant_id"] = self.agent_id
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

    async def test_source_content_hash_uses_read_chunks_payload_not_read_chunks():
        calls = {"payload": 0, "full": 0}

        def _payload(file_manager, agent_id, chat_id, source):
            calls["payload"] += 1
            return ([SimpleNamespace(metadata={"hash": "H"})], [])

        def _full(file_manager, agent_id, chat_id, source):
            calls["full"] += 1
            raise AssertionError("read_chunks must not be called (loads image bytes)")

        original_payload = cat_alog.chunks.read_chunks_payload
        original_full = cat_alog.chunks.read_chunks
        cat_alog.chunks.read_chunks_payload = _payload
        cat_alog.chunks.read_chunks = _full
        try:
            cat = FakeCat(FakeStore())
            phase = cat_alog.CatalogCardsPhase()
            content_hash = await phase._source_content_hash(_source("hash.pdf"), cat)
        finally:
            cat_alog.chunks.read_chunks_payload = original_payload
            cat_alog.chunks.read_chunks = original_full
        assert content_hash == "H", content_hash
        assert calls == {"payload": 1, "full": 0}, calls

    async def test_copy_pages_donor_card_points_with_bounded_limit():
        summary_calls.clear()
        current_hash["value"] = "H"
        store = PagingSpyStore({DEC: [_chunk_record("donor.pdf", "H")]})
        cat = FakeCat(store)
        phase = cat_alog.CatalogCardsPhase()
        donor = _source("donor.pdf")
        assert (await phase.process(donor, cat)).status == "done"
        donor_cards = _cards(store, "donor.pdf")
        assert len(donor_cards) > 2, len(donor_cards)
        store.calls.clear()

        copy_source = _source("copy.pdf")
        result = await phase.copy(
            ReuseDonor("agent", None, "donor.pdf"), copy_source, cat
        )
        assert result is not None and result.status == "done", result
        copy_cards = _cards(store, "copy.pdf")
        assert len(copy_cards) == len(donor_cards), (len(copy_cards), len(donor_cards))
        assert store.calls, "expected paged reads"
        for call in store.calls:
            assert call["limit"] is not None, call
            assert call["limit"] <= cat_alog._CHUNK_PAGE_SIZE, call
        donor_calls = [
            call for call in store.calls
            if call["metadata"].get("source") == "donor.pdf"
        ]
        donor_offsets = [call["offset"] for call in donor_calls]
        assert donor_offsets[0] is None and any(
            offset is not None for offset in donor_offsets
        ), ("donor card points must be read across pages", donor_offsets)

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

    async def show_cross_agent_happy():
        summary_calls.clear()
        current_hash["value"] = "H"
        donor_store = FakeStore(
            {DEC: [_chunk_record("donor.pdf", "H")]}, agent_id="donor-agent"
        )
        donor_cat = FakeCat(donor_store, agent_key="donor-agent")
        phase = cat_alog.CatalogCardsPhase()
        donor_source = _source("donor.pdf", agent_id="donor-agent")
        await phase.process(donor_source, donor_cat)
        donor_cards = _cards(donor_store, "donor.pdf")
        donor_snapshot = copy_mod.deepcopy([
            (record.id, record.payload, record.vector)
            for record in donor_store.by_collection[DEC]
        ])

        source_store = FakeStore(agent_id="source-agent")
        lizard = FakeLizard({"donor-agent": donor_cat})
        source_cat = FakeCat(source_store, agent_key="source-agent", lizard=lizard)
        copy_source = _source("copy.pdf", agent_id="source-agent")
        result = await phase.copy(
            ReuseDonor("donor-agent", None, "donor.pdf"), copy_source, source_cat
        )
        copy_cards = _cards(source_store, "copy.pdf")
        print("donor agent:", donor_cat.agent_key)
        print("source agent:", source_cat.agent_key)
        print("donor card segments:", len(donor_cards))
        print("summary builds:", len(summary_calls))
        print("copy result:", result)
        print("copy card segments:", len(copy_cards))
        print("copy card ids:", sorted(record.id for record in copy_cards))
        print("copy card tenant_ids:", sorted({
            (record.payload or {}).get("tenant_id") for record in copy_cards
        }))
        print("copy card headers:", sorted({
            line
            for record in copy_cards
            for line in str(
                ((record.payload or {}).get("metadata") or {}).get("full_card") or ""
            ).splitlines()
            if line.startswith("## Source file or URL:")
        }))
        assert result is not None and result.status == "done"
        assert len(summary_calls) == 1
        assert len(copy_cards) == len(donor_cards)
        assert all(
            (record.payload or {}).get("tenant_id") == "source-agent"
            for record in copy_cards
        )
        assert all(
            "## Source file or URL: copy.pdf"
            in str(((record.payload or {}).get("metadata") or {}).get("full_card") or "")
            for record in copy_cards
        )
        assert all(
            "## Source file or URL: donor.pdf"
            not in str(((record.payload or {}).get("metadata") or {}).get("full_card") or "")
            for record in copy_cards
        )
        donor_after = [
            (record.id, record.payload, record.vector)
            for record in donor_store.by_collection[DEC]
        ]
        assert donor_after == donor_snapshot
        return 0

    async def show_cross_agent_failure():
        summary_calls.clear()
        current_hash["value"] = "H"
        phase = cat_alog.CatalogCardsPhase()
        donor_store = FakeStore(
            {DEC: [_chunk_record("donor.pdf", "H")]}, agent_id="donor-agent"
        )
        donor_cat = FakeCat(donor_store, agent_key="donor-agent")
        await phase.process(_source("donor.pdf", agent_id="donor-agent"), donor_cat)
        donor_cards = _cards(donor_store, "donor.pdf")
        donor_snapshot = copy_mod.deepcopy([
            (record.id, record.payload, record.vector)
            for record in donor_store.by_collection[DEC]
        ])

        source_store = FakeStore(agent_id="source-agent")
        source_cat = FakeCat(source_store, agent_key="source-agent", lizard=None)
        result = await phase.copy(
            ReuseDonor("donor-agent", None, "donor.pdf"),
            _source("copy.pdf", agent_id="source-agent"),
            source_cat,
        )
        print("missing lizard result:", result)
        assert result is None

        lizard = FakeLizard({})
        source_cat = FakeCat(source_store, agent_key="source-agent", lizard=lizard)
        result = await phase.copy(
            ReuseDonor("donor-agent", None, "donor.pdf"),
            _source("copy.pdf", agent_id="source-agent"),
            source_cat,
        )
        print("missing donor cat result:", result)
        assert result is None

        lizard = FakeLizard({"donor-agent": SimpleNamespace(agent_key="donor-agent")})
        source_cat = FakeCat(source_store, agent_key="source-agent", lizard=lizard)
        result = await phase.copy(
            ReuseDonor("donor-agent", None, "donor.pdf"),
            _source("copy.pdf", agent_id="source-agent"),
            source_cat,
        )
        print("missing donor handler result:", result)
        assert result is None

        class FailingStore:
            async def get_all_tenant_points(self, *args, **kwargs):
                raise RuntimeError("incompatible handler")

        lizard = FakeLizard({
            "donor-agent": FakeCat(FailingStore(), agent_key="donor-agent")
        })
        source_cat = FakeCat(source_store, agent_key="source-agent", lizard=lizard)
        result = await phase.copy(
            ReuseDonor("donor-agent", None, "donor.pdf"),
            _source("copy.pdf", agent_id="source-agent"),
            source_cat,
        )
        print("incompatible handler result:", result)
        assert result is None

        current_hash["value"] = "OTHER"
        lizard = FakeLizard({"donor-agent": donor_cat})
        source_cat = FakeCat(source_store, agent_key="source-agent", lizard=lizard)
        try:
            await phase.copy(
                ReuseDonor("donor-agent", None, "donor.pdf"),
                _source("copy.pdf", agent_id="source-agent"),
                source_cat,
            )
            raise AssertionError("expected ReuseStale")
        except ReuseStale as exc:
            print("ReuseStale:", exc)
        assert _cards(source_store, "copy.pdf") == []
        donor_after = [
            (record.id, record.payload, record.vector)
            for record in donor_store.by_collection[DEC]
        ]
        assert donor_after == donor_snapshot
        print("donor card segments:", len(donor_cards))
        print("summary builds:", len(summary_calls))
        return 0

    original_summary = cat_alog._run_summary_agent
    original_embedder = cat_alog._resolve_embedder
    original_llm_identity = cat_alog._agent_llm_identity
    original_read_chunks_payload = cat_alog.chunks.read_chunks_payload
    cat_alog._run_summary_agent = _fake_summary
    cat_alog._resolve_embedder = _fake_embedder
    cat_alog._agent_llm_identity = _fake_llm_identity
    cat_alog.chunks.read_chunks_payload = _fake_read_chunks_payload
    try:
        if "--case" in sys.argv:
            case = sys.argv[sys.argv.index("--case") + 1]
            if case == "happy":
                sys.exit(asyncio.run(show_happy()))
            if case == "failure":
                sys.exit(asyncio.run(show_failure()))
            if case == "cross-agent-happy":
                sys.exit(asyncio.run(show_cross_agent_happy()))
            if case == "cross-agent-failure":
                sys.exit(asyncio.run(show_cross_agent_failure()))
            raise SystemExit(f"unknown case: {case}")
        sys.exit(1 if asyncio.run(run_all()) else 0)
    finally:
        cat_alog._run_summary_agent = original_summary
        cat_alog._resolve_embedder = original_embedder
        cat_alog._agent_llm_identity = original_llm_identity
        cat_alog.chunks.read_chunks_payload = original_read_chunks_payload
