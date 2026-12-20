"""Upload every file in sample_docs/ to a running docrag server.

    python scripts/seed.py [http://localhost:8000]
"""

import sys
from pathlib import Path

import httpx

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
for path in sorted(Path(__file__).resolve().parents[1].joinpath("sample_docs").glob("*.md")):
    r = httpx.post(f"{base}/documents/upload", files={"file": (path.name, path.read_bytes(), "text/markdown")})
    r.raise_for_status()
    print(f"{path.name}: {r.json()['chunks']} chunk(s)")
