"""Minimal Kaggle REST API helper backed by ``squares.config`` (``.env`` / env / ``~/.kaggle/access_token``)."""
from __future__ import annotations

import gzip
import io
import json
import os
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from squares.config import get_competition, get_kaggle_token

COMPETITION = get_competition()
BASE_URL = "https://www.kaggle.com/api/v1"


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when redirecting off kaggle.com (e.g. GCS signed URLs)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        parsed = urllib.parse.urlparse(newurl)
        if not parsed.netloc.endswith("kaggle.com"):
            for h in list(new_req.headers.keys()):
                if h.lower() == "authorization":
                    del new_req.headers[h]
            for h in list(new_req.unredirected_hdrs.keys()):
                if h.lower() == "authorization":
                    del new_req.unredirected_hdrs[h]
        return new_req


_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


def get_token() -> str:
    return get_kaggle_token()


def api_get_json(path_or_url: str, timeout: int = 30) -> Any:
    url = path_or_url if path_or_url.startswith("http") else f"{BASE_URL}/{path_or_url.lstrip('/')}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {get_token()}"})
    with _OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_url(url: str, dest: Path, auth: bool = True, timeout: int = 120) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {get_token()}"} if auth else {}
    req = urllib.request.Request(url, headers=headers)
    with _OPENER.open(req, timeout=timeout) as resp:
        data = resp.read()

    # Unwrap zip/gzip transparently if the destination is not itself .zip/.gz
    if dest.suffix not in (".zip", ".gz"):
        if data[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = zf.namelist()
                if len(names) == 1:
                    data = zf.read(names[0])
                else:
                    match = [n for n in names if Path(n).name == dest.name]
                    if match:
                        data = zf.read(match[0])
                    else:
                        data = zf.read(names[0])
        elif data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return dest


def fetch_leaderboard(competition: str = COMPETITION, page_size: int = 50) -> dict[str, Any]:
    return api_get_json(f"competitions/{competition}/leaderboard/view?pageSize={page_size}")


def list_submissions(competition: str = COMPETITION) -> list[dict[str, Any]]:
    return api_get_json(f"competitions/submissions/list/{competition}")


def download_kernel_output(user: str, slug: str, filename: str, dest: Path) -> Path:
    info = api_get_json(f"kernels/output?userName={user}&kernelSlug={slug}")
    for f in info.get("files", []):
        if f.get("fileName") == filename and f.get("url"):
            # Signed URLs typically already contain auth query params; strip header safely on redirect.
            return download_url(f["url"], dest, auth=False, timeout=180)
    available = [f.get("fileName") for f in info.get("files", [])]
    raise FileNotFoundError(f"{filename} not found in {user}/{slug} outputs (available: {available})")


def download_dataset_file(owner: str, slug: str, filename: str, dest: Path) -> Path:
    encoded = urllib.parse.quote(filename, safe="")
    url = f"{BASE_URL}/datasets/download/{owner}/{slug}/{encoded}"
    return download_url(url, dest, auth=True, timeout=180)
