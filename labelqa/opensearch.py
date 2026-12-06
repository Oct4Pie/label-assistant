"""Build an immutable index then atomically publish it through an alias."""

import json
from uuid import uuid4

import httpx

from labelqa.store import Hit, Store

ALIAS = "labelqa-current"


class OpenSearch:
    def __init__(self, url: str, store: Store):
        self.url = url.rstrip("/")
        self.store = store

    def rebuild(self) -> int:
        rows = self.store.index_rows()
        index = "labelqa-" + uuid4().hex
        mapping = {
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "id": {"type": "long"},
                    "aliases": {"type": "keyword"},
                    "section": {"type": "text", "analyzer": "english"},
                    "body": {"type": "text", "analyzer": "english"},
                }
            },
        }
        with httpx.Client(base_url=self.url, timeout=45, trust_env=False) as client:
            client.put(f"/{index}", json=mapping).raise_for_status()
            try:
                for start in range(0, len(rows), 500):
                    lines: list[str] = []
                    for row in rows[start : start + 500]:
                        lines.extend(
                            (
                                json.dumps({"index": {"_id": row["id"]}}),
                                json.dumps({**row, "section": row["section"].replace("_", " ")}),
                            )
                        )
                    result = (
                        client.post(
                            f"/{index}/_bulk",
                            content="\n".join(lines) + "\n",
                            headers={"Content-Type": "application/x-ndjson"},
                        )
                        .raise_for_status()
                        .json()
                    )
                    if result["errors"]:
                        raise RuntimeError("OpenSearch bulk index rejected a document")
                client.post(f"/{index}/_refresh").raise_for_status()
            except (httpx.HTTPError, RuntimeError):
                client.delete(f"/{index}")
                raise
            # If alias publication times out, outcome is unknown. Keep the index for recovery.
            client.post(
                "/_aliases",
                json={
                    "actions": [
                        {"remove": {"index": "labelqa-*", "alias": ALIAS, "must_exist": False}},
                        {"add": {"index": index, "alias": ALIAS}},
                    ]
                },
            ).raise_for_status()
        return len(rows)

    def keyword(self, question: str, drug: str, limit: int) -> list[Hit]:
        query = {
            "size": limit,
            "_source": False,
            "sort": [{"_score": "desc"}, {"id": "asc"}],
            "query": {
                "bool": {
                    "filter": [{"term": {"aliases": drug}}],
                    "must": [{"multi_match": {"query": question, "fields": ["body", "section^2"]}}],
                }
            },
        }
        response = httpx.post(
            f"{self.url}/{ALIAS}/_search",
            json=query,
            timeout=5,
            trust_env=False,
        ).raise_for_status()
        ids = [int(hit["_id"]) for hit in response.json()["hits"]["hits"]]
        return self.store.resolve_hits(ids, drug)
