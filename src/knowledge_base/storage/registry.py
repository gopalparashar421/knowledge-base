import json
import sqlite3
import threading
import uuid
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from knowledge_base.ingestion.tags import SEED_ALIASES
from knowledge_base.models import JobStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    source_uri TEXT NOT NULL,
    document_name TEXT NOT NULL,
    document_format TEXT NOT NULL,
    title TEXT,
    content_hash TEXT,
    domains TEXT NOT NULL DEFAULT '[]',
    user_tags TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    converter TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    status TEXT NOT NULL,
    progress INTEGER NOT NULL DEFAULT 0,
    total INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    results TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS enrichment_cache (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunk_hashes (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    domains TEXT NOT NULL DEFAULT '[]',
    minhash BLOB
);
CREATE INDEX IF NOT EXISTS ix_chunk_hashes_hash ON chunk_hashes(content_hash);
CREATE INDEX IF NOT EXISTS ix_chunk_hashes_doc ON chunk_hashes(doc_id);
CREATE TABLE IF NOT EXISTS doc_tags (
    doc_id TEXT NOT NULL,
    tag TEXT NOT NULL,
    domain TEXT NOT NULL,
    count INTEGER NOT NULL,
    PRIMARY KEY (doc_id, tag, domain)
);
CREATE TABLE IF NOT EXISTS tag_aliases (
    alias TEXT PRIMARY KEY,
    canonical TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Registry:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
            self._conn.executemany(
                "INSERT OR IGNORE INTO tag_aliases(alias, canonical) VALUES (?, ?)",
                SEED_ALIASES.items(),
            )
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _exec(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._conn.execute(sql, tuple(params))
            rows = cur.fetchall()
            self._conn.commit()
            return rows

    def _execmany(self, sql: str, rows: Iterable[Iterable[Any]]) -> None:
        with self._lock:
            self._conn.executemany(sql, [tuple(r) for r in rows])
            self._conn.commit()

    # documents

    def upsert_document(self, doc_id: str, **fields: Any) -> None:
        for key in ("domains", "user_tags"):
            if key in fields:
                fields[key] = json.dumps(fields[key])
        existing = self._exec("SELECT doc_id FROM documents WHERE doc_id = ?", [doc_id])
        now = _now()
        if existing:
            sets = ", ".join(f"{k} = ?" for k in fields)
            self._exec(
                f"UPDATE documents SET {sets}, updated_at = ? WHERE doc_id = ?",
                [*fields.values(), now, doc_id],
            )
        else:
            cols = ["doc_id", *fields, "created_at", "updated_at"]
            self._exec(
                f"INSERT INTO documents ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [doc_id, *fields.values(), now, now],
            )

    @staticmethod
    def _doc_row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["domains"] = json.loads(d["domains"])
        d["user_tags"] = json.loads(d["user_tags"])
        return d

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        rows = self._exec("SELECT * FROM documents WHERE doc_id = ?", [doc_id])
        return self._doc_row(rows[0]) if rows else None

    def list_documents(self, domain: str | None = None) -> list[dict[str, Any]]:
        rows = self._exec("SELECT * FROM documents ORDER BY updated_at DESC")
        docs = [self._doc_row(r) for r in rows]
        if domain:
            docs = [d for d in docs if domain in d["domains"]]
        return docs

    def delete_document(self, doc_id: str) -> None:
        self._exec("DELETE FROM documents WHERE doc_id = ?", [doc_id])
        self._exec("DELETE FROM chunk_hashes WHERE doc_id = ?", [doc_id])
        self._exec("DELETE FROM doc_tags WHERE doc_id = ?", [doc_id])

    # jobs

    def create_job(self, source: str, total: int = 0) -> str:
        job_id = uuid.uuid4().hex[:12]
        now = _now()
        self._exec(
            "INSERT INTO jobs (job_id, source, status, total, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [job_id, source, JobStatus.QUEUED, total, now, now],
        )
        return job_id

    def update_job(self, job_id: str, **fields: Any) -> None:
        if "results" in fields:
            fields["results"] = json.dumps(fields["results"])
        sets = ", ".join(f"{k} = ?" for k in fields)
        self._exec(
            f"UPDATE jobs SET {sets}, updated_at = ? WHERE job_id = ?",
            [*fields.values(), _now(), job_id],
        )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        rows = self._exec("SELECT * FROM jobs WHERE job_id = ?", [job_id])
        if not rows:
            return None
        job = dict(rows[0])
        job["results"] = json.loads(job["results"])
        return job

    def fail_interrupted_jobs(self) -> None:
        self._exec(
            "UPDATE jobs SET status = ?, message = 'interrupted by server restart' "
            "WHERE status IN (?, ?)",
            [JobStatus.FAILED, JobStatus.QUEUED, JobStatus.RUNNING],
        )

    # enrichment cache

    def get_enrichment(self, key: str) -> dict | None:
        rows = self._exec("SELECT value FROM enrichment_cache WHERE key = ?", [key])
        return json.loads(rows[0]["value"]) if rows else None

    def put_enrichment(self, key: str, value: dict) -> None:
        self._exec(
            "INSERT OR REPLACE INTO enrichment_cache(key, value) VALUES (?, ?)",
            [key, json.dumps(value)],
        )

    # dedup hashes

    def find_exact(self, content_hash: str, exclude_doc: str | None = None) -> str | None:
        rows = self._exec(
            "SELECT chunk_id FROM chunk_hashes WHERE content_hash = ? AND doc_id != ? LIMIT 1",
            [content_hash, exclude_doc or ""],
        )
        return rows[0]["chunk_id"] if rows else None

    def minhashes(self, domains: list[str], exclude_doc: str) -> list[tuple[str, bytes]]:
        rows = self._exec(
            "SELECT chunk_id, domains, minhash FROM chunk_hashes "
            "WHERE doc_id != ? AND minhash IS NOT NULL",
            [exclude_doc],
        )
        wanted = set(domains)
        return [
            (r["chunk_id"], r["minhash"])
            for r in rows
            if not wanted or wanted & set(json.loads(r["domains"]))
        ]

    def replace_chunk_hashes(
        self, doc_id: str, rows: list[tuple[str, str, list[str], bytes | None]]
    ) -> None:
        self._exec("DELETE FROM chunk_hashes WHERE doc_id = ?", [doc_id])
        self._execmany(
            "INSERT OR REPLACE INTO chunk_hashes(chunk_id, doc_id, content_hash, domains, minhash) "
            "VALUES (?, ?, ?, ?, ?)",
            [(cid, doc_id, h, json.dumps(d), mh) for cid, h, d, mh in rows],
        )

    # tags

    def aliases(self) -> dict[str, str]:
        return {r["alias"]: r["canonical"] for r in self._exec("SELECT * FROM tag_aliases")}

    def add_alias(self, alias: str, canonical: str) -> None:
        self._exec(
            "INSERT OR REPLACE INTO tag_aliases(alias, canonical) VALUES (?, ?)",
            [alias.strip().lower(), canonical.strip().lower()],
        )

    def replace_doc_tags(self, doc_id: str, counts: Counter[tuple[str, str]]) -> None:
        self._exec("DELETE FROM doc_tags WHERE doc_id = ?", [doc_id])
        self._execmany(
            "INSERT INTO doc_tags(doc_id, tag, domain, count) VALUES (?, ?, ?, ?)",
            [(doc_id, tag, domain, n) for (tag, domain), n in counts.items()],
        )

    def list_tags(self, domain: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if domain:
            rows = self._exec(
                "SELECT tag, SUM(count) AS count FROM doc_tags WHERE domain = ? "
                "GROUP BY tag ORDER BY count DESC LIMIT ?",
                [domain, limit],
            )
        else:
            rows = self._exec(
                "SELECT tag, SUM(count) AS count FROM doc_tags "
                "GROUP BY tag ORDER BY count DESC LIMIT ?",
                [limit],
            )
        return [dict(r) for r in rows]
