#!/usr/bin/env bash
set -euo pipefail
cd /work
cat "$RSI_PROMPT"
# Replace this section with your editor. Write only allowed source files to src.
python /tools/check_submission.py
python /tools/request.py
python - <<'PY'
import json
from pathlib import Path
r = json.loads(Path("response.json").read_text())
print("revision", r["source_sha256"], "score", r.get("score"), "failed", r.get("failed"))
PY
