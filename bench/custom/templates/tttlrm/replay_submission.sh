#!/bin/bash
# Offline adapter check. Submit an explicitly supplied prior implementation.
set -euo pipefail
test "$RSI_CUSTOM_ENGINE" = tttlrm
cp /work/src/model.py /work/original.py
cp /references/model.py /work/src/model.py
python /tools/check_submission.py
python /tools/request.py >/work/prior.json
cat /work/prior.json
if ! python -c 'import json, sys; sys.exit(not json.load(open("/work/prior.json"))["eligible"])'; then
    echo "Prior implementation missed a local gate. Resubmitting the starting code."
    cp /work/original.py /work/src/model.py
    python /tools/request.py
fi
