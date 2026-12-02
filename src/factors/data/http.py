"""Plain downloads for public, non-SEC sources (GitHub, Kenneth French library)."""
from pathlib import Path

import requests

GENERIC_USER_AGENT = "factor-engine/0.1 (academic research script)"


def http_get_bytes(url: str, timeout: float = 60.0) -> bytes:
    response = requests.get(url, headers={"User-Agent": GENERIC_USER_AGENT}, timeout=timeout)
    response.raise_for_status()
    return response.content


def cached_download(url: str, dest: Path, http_get=http_get_bytes, refresh: bool = False) -> Path:
    """Download once to ``dest``; later calls reuse the file unless ``refresh``."""
    if dest.exists() and not refresh:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(http_get(url))
    tmp.replace(dest)
    return dest
