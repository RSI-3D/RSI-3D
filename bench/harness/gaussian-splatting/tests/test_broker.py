"""Exercise queueing, immutable selection and final handoff without a model or GPU."""

import argparse
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import broker
from runtime import read, save
from submission import snapshot

FAKE_EDITOR = """
import json, os,sys,time
from pathlib import Path
r=Path(sys.argv[1])
for n in range(4):
    tag=f'trial{n}'
    f=r/'work/src/model.py'
    f.write_text(f'build = {n}\\n')
    q=r/'requests'/f'{tag}.json'
    args={'id':tag}
    if n==3:args['scene']=sys.argv[2]
    tmp=q.with_suffix('.tmp')
    tmp.write_text(json.dumps(args))
    tmp.rename(q)
    reply=r/'responses'/q.name
    while not reply.exists() or json.loads(reply.read_text())['status']!='finished':time.sleep(.02)
    assert not json.loads(reply.read_text()).get('error')
    # Edits after a response cannot affect the previous nomination.
    f.write_text('build = 1000\\n')
print(json.dumps({'type':'turn.completed','usage':{'input_tokens':103,'output_tokens':12}}))
"""


class BrokerFlow(unittest.TestCase):
    def test_best_revision_only(self):
        task = "tttlrm-inference"

        calls = []

        def reference(task, gpu, uuid):
            self.assertEqual(calls, ["calibrate"])
            calls.append("reference")
            return "frozen-calibration", "calibrated values"

        def editor(task, args, root, uuid, seconds, card):
            self.assertEqual(calls, ["calibrate", "reference"])
            self.assertIn("calibrated values", card.read_text())
            self.assertNotIn("Previous Dev measurements", card.read_text())
            self.assertIn("1 minute.", card.read_text())
            return [
                sys.executable,
                "-B",
                "-c",
                FAKE_EDITOR,
                str(root),
                broker.split(task, "dev")[0],
            ], {}

        def judge(args, log, deadline=None):
            if args[0] == "calibrate":
                calls.append("calibrate")
                return
            repo = Path(args[args.index("--repo") + 1])
            out = Path(args[args.index("--out") + 1])
            n = int((repo / "model.py").read_text().split("=")[-1])
            out.mkdir()
            revision = snapshot(task, repo, out)[1]
            if "--split" in args:
                self.assertEqual(n, 1)
                result = dict(
                    source_sha256=revision,
                    objective=2.0,
                    points=50.0,
                    strict_points=50.0,
                    passed=True,
                    failed=[],
                )
            else:
                result = dict(
                    source_sha256=revision,
                    reference_id="frozen-calibration",
                    eligible=n in (0, 1),
                    score=[1.0, 2.0, None, 10.0][n],
                )
            save(out / "result.json", result)

        a = argparse.Namespace(
            command="run",
            split="replay",
            agent="script",
            effort=None,
            model=None,
            minutes=1,
            gpu=0,
            probe=False,
            offline=True,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(broker, "editor", editor),
            mock.patch.object(broker, "dev_reference", reference),
            mock.patch.object(broker, "judge", judge),
            mock.patch.object(
                broker,
                "require_device",
                return_value={"uuid": "rsi3d-unit-" + Path(tmp).name},
            ),
            mock.patch.dict(os.environ, {}),
        ):
            out = Path(tmp) / "out"
            broker.batch([task], a, out)
            dev = out / task / "dev"
            self.assertEqual((dev / "nomination/model.py").read_text(), "build = 1\n")
            self.assertEqual(
                read(dev / "run.json")["usage"]["tokens"]["output_tokens"], 12
            )
            self.assertEqual(read(dev / "run.json")["requests"], 4)
            self.assertEqual(read(out / "summary.json")["points"], 50.0)
            self.assertTrue(read(out / "summary.json")["complete"])
            self.assertTrue(read(dev / "work/response.json")["snapshot_ready"])
            self.assertEqual(read(dev / "run.json")["reference_id"], "frozen-calibration")
            self.assertEqual(read(dev / "work/DEV_BUDGET.json")["seconds"], 60)
