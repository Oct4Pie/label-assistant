import argparse
from pathlib import Path

from labelqa.config import Settings
from labelqa.corpus import read_labels
from labelqa.opensearch import OpenSearch
from labelqa.store import Store


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest openFDA JSON or bulk ZIP")
    parser.add_argument("file", type=Path)
    parser.add_argument("--index-opensearch", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    store = Store(settings.database_conninfo())
    store.open()
    try:
        print(f"Imported {store.ingest(read_labels(args.file))} new label revisions")
        if args.index_opensearch:
            count = OpenSearch(settings.opensearch_url, store).rebuild()
            print(f"Published {count} OpenSearch passages")
    finally:
        store.close()


if __name__ == "__main__":
    main()
