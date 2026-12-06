from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from labelqa.corpus import Label, passages
from labelqa.embedding import embed, terms


@dataclass(frozen=True)
class Hit:
    id: int
    label_id: str
    section: str
    body: str


def configure_connection(connection: Connection[dict[str, Any]]) -> None:
    connection.execute("SET statement_timeout = '10s'")
    connection.commit()


class Store:
    def __init__(self, url: str):
        self.pool = ConnectionPool[Connection[dict[str, Any]]](
            url,
            min_size=1,
            max_size=8,
            timeout=3,
            configure=configure_connection,
            kwargs={"row_factory": dict_row},
            open=False,
        )

    def open(self) -> None:
        try:
            self.pool.open(wait=True)
            with self.pool.connection() as connection:
                connection.execute("SELECT pg_advisory_xact_lock(70123)")
                connection.execute(Path(__file__).with_name("schema.sql").read_text())
                self._upgrade_embeddings(connection)
        except BaseException:
            self.close()
            raise

    def _upgrade_embeddings(self, connection: Connection[dict[str, Any]]) -> None:
        migration = connection.execute(
            """INSERT INTO embedding_migrations VALUES ('independent-hash-sign')
               ON CONFLICT DO NOTHING RETURNING name"""
        ).fetchone()
        if migration is None:
            return
        # Leave the passage IDs and source text alone so existing citations and indexes survive.
        with connection.cursor(name="embedding_upgrade") as reader, connection.cursor() as writer:
            reader.execute("SELECT id, section, body FROM chunks ORDER BY id")
            while rows := reader.fetchmany(500):
                writer.executemany(
                    "UPDATE chunks SET embedding=%s::vector WHERE id=%s",
                    [(embed(row["section"] + " " + row["body"]), row["id"]) for row in rows],
                )

    def close(self) -> None:
        self.pool.close()

    def ingest(self, labels: Iterable[Label]) -> int:
        count = 0
        for label in labels:
            with self.pool.connection() as connection:
                row = connection.execute(
                    """INSERT INTO labels(id, set_id, version, effective, aliases)
                       VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING id""",
                    (label.id, label.set_id, label.version, label.effective, list(label.aliases)),
                ).fetchone()
                if not row:
                    continue
                with connection.cursor() as cursor:
                    for key, body in label.sections.items():
                        cursor.execute(
                            "INSERT INTO sections VALUES (%s,%s,%s)", (label.id, key, body)
                        )
                        cursor.executemany(
                            """INSERT INTO chunks(label_id, section, ordinal, body, embedding)
                               VALUES (%s,%s,%s,%s,%s::vector)""",
                            [
                                (label.id, key, n, text, embed(key + " " + text))
                                for n, text in enumerate(passages(body))
                            ],
                        )
                count += 1
        return count

    def aliases(self) -> list[str]:
        with self.pool.connection() as connection:
            rows = connection.execute(
                "SELECT DISTINCT unnest(aliases) AS alias FROM current_labels",
            ).fetchall()
        return [row["alias"] for row in rows]

    def vector(self, question: str, drug: str, limit: int) -> list[Hit]:
        sql = """SELECT c.id,c.label_id,c.section,c.body FROM chunks c
                 JOIN current_labels l ON l.id=c.label_id WHERE l.aliases @> ARRAY[%s]::text[]
                 ORDER BY c.embedding <=> %s::vector, c.id LIMIT %s"""
        return self._hits(sql, (drug, embed(question), limit))

    def keyword(self, question: str, drug: str, limit: int) -> list[Hit]:
        words = list(dict.fromkeys(terms(question)))
        if not words:
            return []
        sql = """WITH q AS (SELECT to_tsquery('english', %s) AS query)
                 SELECT c.id,c.label_id,c.section,c.body FROM chunks c
                 JOIN current_labels l ON l.id=c.label_id CROSS JOIN q
                 WHERE l.aliases @> ARRAY[%s]::text[] AND q.query @@ c.document
                 ORDER BY ts_rank_cd(c.document,q.query,2) DESC, c.id LIMIT %s"""
        return self._hits(sql, (" | ".join(words), drug, limit))

    def resolve_hits(self, ids: list[int], drug: str) -> list[Hit]:
        sql = """SELECT c.id,c.label_id,c.section,c.body FROM chunks c
                 JOIN current_labels l ON l.id=c.label_id
                 WHERE l.aliases @> ARRAY[%s]::text[] AND c.id=ANY(%s)
                 ORDER BY array_position(%s,c.id)"""
        return self._hits(sql, (drug, ids, ids))

    def index_rows(self) -> list[dict[str, Any]]:
        with self.pool.connection() as connection:
            return connection.execute(
                """SELECT c.id,c.section,c.body,l.aliases FROM chunks c
                   JOIN current_labels l ON l.id=c.label_id ORDER BY c.id""",
            ).fetchall()

    def section(self, label_id: str, section: str) -> dict[str, Any] | None:
        with self.pool.connection() as connection:
            return connection.execute(
                """SELECT l.*, s.body, s.name FROM sections s JOIN labels l ON s.label_id=l.id
                   WHERE s.label_id=%s AND s.name=%s""",
                (label_id, section),
            ).fetchone()

    def _hits(self, sql: str, params: tuple) -> list[Hit]:
        with self.pool.connection() as connection:
            return [Hit(**row) for row in connection.execute(sql, params).fetchall()]
