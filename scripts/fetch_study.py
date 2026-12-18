"""Cache the ZIP ranges for DRIAMS-A and B. Re-run to resume."""

import concurrent.futures
import io
import time
import zipfile
from pathlib import Path

from scripts.fetch_pilot import BLOCK, RemoteZip


CACHE = Path("data/study/blocks")


def block_path(index):
    return CACHE / f"{index:04d}.bin"


class CachedZip(RemoteZip):
    def __init__(self):
        io.RawIOBase.__init__(self)
        self.size = int((CACHE / "size.txt").read_text())
        self.pos = self.start = 0
        self.data = b""

    def fetch(self):
        self.start = self.pos // BLOCK * BLOCK
        self.data = block_path(self.pos // BLOCK).read_bytes()
        if len(self.data) != min(BLOCK, self.size - self.start):
            raise OSError("Incomplete block. Run python -m scripts.fetch_study again")


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    source = RemoteZip()
    size_file = CACHE / "size.txt"
    if size_file.exists() and int(size_file.read_text()) != source.size:
        raise ValueError("Archive size changed. Use a new cache.")
    size_file.write_text(str(source.size))

    def download(index):
        dest = block_path(index)
        if dest.exists() and dest.stat().st_size == min(BLOCK, source.size - index * BLOCK):
            return
        stream = CachedZip()
        stream.url = source.url
        stream.pos = index * BLOCK
        RemoteZip.fetch(stream)
        part = dest.with_suffix(".part")
        part.write_bytes(stream.data)
        part.replace(dest)

    # The last two blocks contain the central directory of this Kaggle archive.
    last = (source.size - 1) // BLOCK
    tail = {last - 1, last}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(download, tail))
        with zipfile.ZipFile(CachedZip()) as z:
            needed = set()
            metadata = set()
            for entry in z.infolist():
                if entry.filename.startswith(("DRIAMS-A/", "DRIAMS-B/", "README.md")):
                    first = entry.header_offset // BLOCK
                    end = (entry.header_offset + entry.compress_size + 512) // BLOCK
                    needed.update(range(first, end + 1))
                    if "/id/" in entry.filename:
                        metadata.update(range(first, end + 1))
        order = sorted(metadata - tail) + sorted(needed - metadata - tail)
        print(f"Checking {len(order)} blocks", flush=True)
        start = time.monotonic()
        tasks = [pool.submit(download, i) for i in order]
        for n, task in enumerate(concurrent.futures.as_completed(tasks), 1):
            task.result()
            if n % 10 == 0 or n == len(order):
                print(f"{n}/{len(order)} blocks, {time.monotonic()-start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
