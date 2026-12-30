"""In the Dev sandbox: python /tools/request.py [DEV_SCENE] [--timeout SECONDS]."""

import argparse
import json
import math
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path


def submit(scene, inbox, responses, timeout):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be positive and finite")
    deadline = time.monotonic() + timeout
    identifier = uuid.uuid4().hex
    request = {"id": identifier}
    if scene is not None:
        request["scene"] = scene
    with tempfile.NamedTemporaryFile(mode="w", dir=inbox, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(request, f)
            f.flush()
            os.link(tmp, inbox / (identifier + ".json"))
        finally:
            tmp.unlink(missing_ok=True)
    path = responses / (identifier + ".json")
    while time.monotonic() < deadline:
        if path.exists():
            result = json.loads(path.read_text())
            if result.get("id") != identifier:
                raise ValueError(f"Unmatched response in {path}")
            if result["status"] == "finished":
                return result
        time.sleep(min(0.25, max(0, deadline - time.monotonic())))
    raise TimeoutError(f"Timed out waiting for request {identifier}; check {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?")
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.environ.get("RSI_DEV_WAIT_SECONDS", 21600)),
    )
    args = parser.parse_args()
    try:
        response = submit(
            args.scene, Path("/requests"), Path("/responses"), args.timeout
        )
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
    print(json.dumps(response, indent=2))
    sys.exit(int(bool(response.get("error"))))
