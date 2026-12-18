"""Download the DRIAMS-A 2015 pilot from Kaggle without fetching the full ZIP."""

import io
import re
import shutil
import time
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen


URL = "https://www.kaggle.com/api/v1/datasets/download/drscarlat/driams"
DEST = Path("data/pilot")
BLOCK = 16 * 1024**2


class RemoteZip(io.RawIOBase):
    """Seekable ZIP reader backed by one cached block of HTTP range data."""

    def __init__(self):
        self.pos = 0
        self.start = 0
        self.data = b""
        with urlopen(Request(URL, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            if r.status != 206:
                raise OSError("Kaggle did not serve an HTTP range")
            self.url = r.url
            self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0:
            raise OSError("Seek before start")
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos + n)
        out = bytearray()
        while self.pos < end:
            if not self.start <= self.pos < self.start + len(self.data):
                self.fetch()
            offset = self.pos - self.start
            chunk = self.data[offset:offset + end - self.pos]
            out.extend(chunk)
            self.pos += len(chunk)
        return bytes(out)

    def fetch(self):
        start = self.pos // BLOCK * BLOCK
        stop = min(start + BLOCK, self.size)
        req = Request(self.url, headers={"Range": f"bytes={start}-{stop - 1}"})
        for attempt in range(3):
            try:
                with urlopen(req, timeout=90) as response:
                    expected = f"bytes {start}-{stop - 1}/{self.size}"
                    if response.headers.get("Content-Range") != expected:
                        raise OSError("Unexpected ZIP range")
                    data = response.read()
                    if len(data) != stop - start:
                        raise OSError("Truncated ZIP range")
                    self.start, self.data = start, data
                    return
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)


def main():
    pattern = re.compile(r"DRIAMS-A/(id/2015/2015_strat\.csv|binned_6000/2015/[\w-]+\.txt)")
    with zipfile.ZipFile(RemoteZip()) as archive:
        files = [f for f in archive.infolist() if pattern.fullmatch(f.filename)]
        if not any(f.filename.endswith(".csv") for f in files) or len(files) < 2:
            raise ValueError("Unexpected Kaggle archive layout")
        print(f"Found {len(files)} pilot files", flush=True)
        for i, entry in enumerate(files, 1):
            dest = DEST / entry.filename
            if dest.exists():
                if zipfile.crc32(dest.read_bytes()) != entry.CRC:
                    raise ValueError(f"Local file differs from Kaggle: {dest}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            with archive.open(entry) as src, tmp.open("wb") as target:
                shutil.copyfileobj(src, target)
            tmp.replace(dest)
            if i % 500 == 0:
                print(f"Read {i} files", flush=True)
    print(f"Pilot available in {DEST}")


if __name__ == "__main__":
    main()
