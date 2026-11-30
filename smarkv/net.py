"""One robust downloader for everything SmarkV fetches (models, engine).

- Prefers IPv4: broken IPv6 is common (e.g. inside WSL) and makes downloads hang at 0 B/s.
  Falls back to the system default if IPv4 can't connect.
- Resumes interrupted downloads (HTTP Range) from a .part file.
- Verifies SHA-256 before the file gets its final name, so a broken file is never used.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import httpx

CHUNK = 1024 * 1024
TIMEOUT = httpx.Timeout(30.0, read=60.0)


class DownloadError(RuntimeError):
    pass


def _client(ipv4: bool) -> httpx.Client:
    transport = httpx.HTTPTransport(local_address="0.0.0.0" if ipv4 else None, retries=3)
    return httpx.Client(transport=transport, follow_redirects=True, timeout=TIMEOUT,
                        headers={"User-Agent": "SmarkV-downloader"})


def sha256_file(path: Path, progress: Callable[[int], None] | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * CHUNK):
            h.update(chunk)
            if progress:
                progress(len(chunk))
    return h.hexdigest()


def _fetch(client: httpx.Client, url: str, part: Path, size: int,
           progress: Callable[[int], None] | None) -> None:
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if have == size:
        return
    headers = {"Range": f"bytes={have}-"} if have else {}
    with client.stream("GET", url, headers=headers) as r:
        if r.status_code not in (200, 206):
            raise DownloadError(f"HTTP {r.status_code} for {url}")
        mode = "ab" if (have and r.status_code == 206) else "wb"
        with part.open(mode) as f:
            for chunk in r.iter_bytes(CHUNK):
                f.write(chunk)
                if progress:
                    progress(len(chunk))


def download(url: str, dest: Path, size: int, sha256: str,
             progress: Callable[[int], None] | None = None,
             attempts: int = 5) -> Path:
    """Download url to dest (resumable), check size + SHA-256, then rename into place."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    if progress and part.exists() and part.stat().st_size <= size:
        progress(part.stat().st_size)  # resuming: count what we already have
    for i in range(attempts):
        ipv4 = i < attempts - 1  # last attempt: let the system choose (IPv6 allowed)
        try:
            with _client(ipv4) as c:
                _fetch(c, url, part, size, progress)
            break
        except (httpx.HTTPError, DownloadError, OSError) as e:
            last = e
    else:
        raise DownloadError(f"Download failed after {attempts} tries: {last}")

    got = part.stat().st_size
    if got != size:
        raise DownloadError(f"Incomplete download: {got} of {size} bytes (run again to resume)")
    digest = sha256_file(part)
    if digest != sha256:
        part.unlink()
        raise DownloadError(f"SHA-256 mismatch for {dest.name}: file deleted, please try again")
    part.replace(dest)
    return dest
