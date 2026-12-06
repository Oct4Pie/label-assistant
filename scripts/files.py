from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def atomic_output(destination: Path) -> Iterator[Path]:
    """Publish a complete file, even if another process writes the same destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        pending = Path(directory) / destination.name
        yield pending
        pending.replace(destination)
