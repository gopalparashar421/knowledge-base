import asyncio
import multiprocessing
from pathlib import Path

import pytest
from tests_support import chunk

from knowledge_base_mcp_server.models import ChunkType
from knowledge_base_mcp_server.storage.lancedb_store import LanceDBStore, build_filter


async def test_upsert_replace_delete_and_persist(tmp_path):
    path = tmp_path / "lancedb"
    store = await LanceDBStore.open(path, "chunks", 3)
    original = chunk("same", doc_id="doc")
    await store.upsert([original], [[1.0, 0.0, 0.0]], ["old tag"])
    await store.upsert([original], [[1.0, 0.0, 0.0]], ["old tag"])
    assert await store.count() == 1

    appended = chunk(
        "appended",
        doc_id="other",
        title="Lance concurrent reads",
        text="LanceDB refreshes indexed fragments across writer processes.",
    )
    await store.upsert([appended], [[0.0, 1.0, 0.0]], ["refresh behavior"])
    hits = await store.hybrid(
        dense=None,
        text_query="Lance concurrent reads",
        tags_query=None,
        branches=("bm25_text",),
    )
    assert hits[0].chunk.chunk_id == "appended"
    reference = appended.model_copy(update={"chunk_id": "reference", "type": ChunkType.REFERENCE})
    await store.upsert([reference], [[0.0, 0.0, 1.0]], ["reference"])
    references = await store.hybrid(
        dense=None,
        text_query="Lance concurrent reads",
        tags_query=None,
        query_filter=build_filter(types=[ChunkType.REFERENCE.value]),
        branches=("bm25_text",),
    )
    assert [hit.chunk.chunk_id for hit in references] == ["reference"]

    updated = original.model_copy(
        update={
            "text": "updated text",
            "title": "Replacement passage",
            "embed_text": "replacement passage\n\nnew searchable content",
        }
    )
    added = chunk("new", doc_id="doc")
    await store.replace_doc(
        "doc",
        [updated, added],
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ["x", "y"],
    )
    assert {item.chunk_id for item in await store.doc_chunks("doc")} == {"same", "new"}
    assert (await store.get(["same"]))[0].text == "updated text"
    hits = await store.hybrid(
        dense=None,
        text_query="replacement passage",
        tags_query=None,
        branches=("bm25_text",),
    )
    assert hits[0].chunk.chunk_id == "same"
    await store.close()

    reopened = await LanceDBStore.open(path, "chunks", 3)
    try:
        assert await reopened.count() == 4
        await reopened.delete_doc("doc")
        assert await reopened.count() == 2
    finally:
        await reopened.close()


def _write_from_process(path: str, index: int, start_event) -> None:
    start_event.wait(30)

    async def write() -> None:
        store = await LanceDBStore.open(Path(path), "chunks", 3)
        try:
            item = chunk(f"chunk-{index}", doc_id=f"doc-{index}")
            await store.upsert([item], [[float(index), 0.0, 1.0]], [f"tag-{index}"])
        finally:
            await store.close()

    asyncio.run(write())


def _read_during_writes(path: str, start_event) -> None:
    start_event.wait(30)

    async def read() -> None:
        store = await LanceDBStore.open(Path(path), "chunks", 3)
        try:
            for _ in range(10):
                await store.count()
                await asyncio.sleep(0.01)
        finally:
            await store.close()

    asyncio.run(read())


def test_concurrent_process_writes_are_serialized(tmp_path):
    path = tmp_path / "shared-lancedb"
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    processes = [
        context.Process(target=_write_from_process, args=(str(path), index, start_event))
        for index in range(2)
    ]
    processes.append(context.Process(target=_read_during_writes, args=(str(path), start_event)))
    for process in processes:
        process.start()
    start_event.set()
    for process in processes:
        process.join(120)
        if process.is_alive():
            process.terminate()
            process.join()

    assert [process.exitcode for process in processes] == [0] * len(processes)

    async def count_rows() -> int:
        store = await LanceDBStore.open(path, "chunks", 3)
        try:
            return await store.count()
        finally:
            await store.close()

    assert asyncio.run(count_rows()) == 2


async def test_rejects_embedding_dimension_mismatch(tmp_path):
    path = tmp_path / "lancedb"
    store = await LanceDBStore.open(path, "chunks", 3)
    await store.close()

    with pytest.raises(RuntimeError, match="vector size"):
        await LanceDBStore.open(path, "chunks", 4)
