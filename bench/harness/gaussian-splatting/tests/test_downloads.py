"""Resource acquisition and the track router. Tests run entirely offline."""

from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock
import contextlib, hashlib, io, json, subprocess, sys, tempfile, zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from track_paths import ROOT as P, BASELINES, CARDS_DIR, LAUNCHER, RESOURCES, TOOLS
import downloads as d
import local_inputs as local
import suite
import assets


class Stream(io.BytesIO):
    def __init__(self, buf, status=200, header=""):
        super().__init__(buf)
        self.status = status
        self.headers = {"Content-Range": header}


class ResourceTests(TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.cache = self.root / "downloads"
        self.enter = mock.patch.object(d, "CACHE", self.cache)
        self.enter.start()
        self.addCleanup(self.enter.stop)
        self.opts = SimpleNamespace(
            plan=False,
            only=None,
            verify_only=False,
            offline=True,
            source=None,
            checkpoints=None,
            hf_endpoint="https://huggingface.co",
        )
        self.data = b"research fixture"
        self.name = "n3dv/coffee/init.pt"
        self.record = dict(
            sha256=hashlib.sha256(self.data).hexdigest(),
            size=len(self.data),
            origin="checkpoint",
            tasks=["freetimegs-training"],
        )

    def test_track_entry_from_another_working_directory(self):
        outputs = []
        for command in [
            [P / "rsi"],
            [P / "rsi", "--track", "gaussian-splatting"],
            [LAUNCHER],
        ]:
            outputs.append(
                subprocess.check_output([*command, "list"], cwd=self.root, text=True)
            )
        self.assertEqual(len(set(outputs)), 1)
        self.assertEqual(len(outputs[0].splitlines()), 8)
        bad = subprocess.run(
            [P / "rsi", "--track", "../", "list"], cwd=self.root, capture_output=True
        )
        self.assertNotEqual(bad.returncode, 0)

    def test_source_paths_and_tools_from_other_directories(self):
        for task, card in suite.CARDS.items():
            source = BASELINES / card["source"]
            self.assertTrue(source.exists(), task)
            self.assertEqual(suite.TASKS[task][3], source)
            self.assertTrue((CARDS_DIR / task / "instruction.md").is_file())
        flags = ["--tasks", "tttlrm-inference", "--plan"]
        outputs = [
            subprocess.check_output([*cmd, *flags], cwd=self.root, text=True)
            for cmd in (
                [P / "rsi", "download"],
                [sys.executable, "-B", TOOLS / "download_assets.py"],
            )
        ]
        self.assertEqual(outputs[0], outputs[1])
        self.assertIn("weights/dl3dv_full.pt", outputs[0])

    def test_exact_release_scope(self):
        self.assertEqual(len(d.EXTERNAL), 8)
        self.assertEqual(len(local.BUNDLED), 21)
        self.assertFalse(set(d.EXTERNAL) & set(local.BUNDLED))
        self.assertEqual(len(d.selected(suite.TASKS, "upstream")), 4)
        self.assertEqual(len(d.selected(suite.TASKS, "checkpoints")), 4)
        self.assertEqual(len(d.selected(suite.TASKS, "metrics")), 2)
        self.assertFalse(d.selected(["fastgs-training"]))
        ft = set(d.selected(["freetimegs-training"]))
        omg = set(d.selected(["omg4-pruning"]))
        self.assertEqual(len(ft & omg), 2)
        self.assertEqual(ft - omg, {"n3dv/coffee/init.pt", "n3dv/beef/init.pt"})
        self.assertEqual(
            omg - ft, {"n3dv/coffee/gaussians.pt", "n3dv/beef/gaussians.pt"}
        )
        self.assertEqual(len(d.selected(["tttlrm-inference", "tttlrm-memory"])), 2)
        self.assertFalse(any((RESOURCES / key).exists() for key in d.EXTERNAL))

    def test_plan_verify_offline_no_network(self):
        with (
            mock.patch("urllib.request.build_opener", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.opts.plan = True
            d.run(suite.TASKS, self.opts)
            self.opts.plan = False
            self.opts.verify_only = True
            with self.assertRaisesRegex(ValueError, "8 of 8"):
                d.run(suite.TASKS, self.opts)
            self.assertFalse(self.cache.exists())
            self.opts.verify_only = False
            with self.assertRaisesRegex(ValueError, "8 of 8"):
                d.run(suite.TASKS, self.opts)

    def test_local_zip_and_repeat(self):
        src = self.root / "checkpoints.zip"
        with zipfile.ZipFile(src, "w") as archive:
            archive.writestr(self.name, self.data)
            archive.writestr("../unwanted", b"ignore")
        self.opts.checkpoints = str(src)
        self.assertEqual(d.obtain(self.name, self.record, self.opts), "Ready")
        self.assertEqual((self.cache / self.name).read_bytes(), self.data)
        self.assertFalse((self.root / "unwanted").exists())
        self.opts.checkpoints = None
        self.assertEqual(d.obtain(self.name, self.record, self.opts), "Verified")
        (self.cache / self.name).write_bytes(b"x" * len(self.data))
        with self.assertRaisesRegex(ValueError, "--checkpoints"):
            d.obtain(self.name, self.record, self.opts)

    def test_wrong_digest_never_replaces_existing_file(self):
        self.opts.checkpoints = str(self.root / "inputs")
        f = Path(self.opts.checkpoints) / self.name
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x" * len(self.data))
        dest = self.cache / self.name
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"old")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            d.obtain(self.name, self.record, self.opts)
        self.assertEqual(dest.read_bytes(), b"old")
        f.write_bytes(self.data)
        d.obtain(self.name, self.record, self.opts)
        self.assertEqual(dest.read_bytes(), self.data)

    def test_http_resume_and_range_ignored(self):
        part = self.root / "cached.part"
        for response in (
            Stream(
                self.data[3:], 206, f"bytes 3-{len(self.data) - 1}/{len(self.data)}"
            ),
            Stream(self.data),
        ):
            part.write_bytes(self.data[:3])
            with mock.patch("urllib.request.build_opener") as op:
                op.return_value.open.return_value = response
                d.http_file("https://example.org/file", part, self.record)
                self.assertEqual(
                    op.return_value.open.call_args.args[0].get_header("Range"),
                    "bytes=3-",
                )
            self.assertEqual(part.read_bytes(), self.data)
        part.write_bytes(b"bad")
        with mock.patch("urllib.request.build_opener") as op:
            op.return_value.open.return_value = Stream(self.data, 206, "bytes 7-9/11")
            with self.assertRaisesRegex(ValueError, "Invalid partial"):
                d.http_file("https://example.org/file", part, self.record)

    def test_refuse_unsafe_locations(self):
        with self.assertRaises(ValueError):
            d.path_for("../escape")
        with self.assertRaises(ValueError):
            d.https_base("http://example.org/repo")
        self.cache.mkdir()
        (self.cache / "n3dv").symlink_to(self.root)
        with self.assertRaises(ValueError):
            d.path_for(self.name)
        with mock.patch.object(d, "CACHE", P / "inputs"):
            with self.assertRaises(ValueError):
                d.path_for(self.name)

    def test_incremental_dynamic_models(self):
        src = self.cache / self.name
        src.parent.mkdir(parents=True)
        src.write_bytes(self.data)
        dest = self.root / "scene"
        dest.mkdir()
        (dest / "shared").write_bytes(b"original")
        assets.stamp_local("coffee", dest)
        with mock.patch.dict(d.EXTERNAL, {self.name: self.record}):
            with self.assertRaisesRegex(ValueError, "Missing installed"):
                local.add_models("coffee", ["freetimegs-training"], dest, True)
            local.add_models("coffee", ["freetimegs-training"], dest, False)
            local.add_models("coffee", ["freetimegs-training"], dest, True)
            self.assertEqual((dest / "init.pt").read_bytes(), self.data)
            self.assertEqual(
                assets.local_hash(dest),
                json.loads((dest / ".rsi-artifact.json").read_text())["sha256"],
            )
            (dest / "init.pt").write_bytes(b"y" * len(self.data))
            with self.assertRaisesRegex(ValueError, "Modified"):
                local.add_models("coffee", ["freetimegs-training"], dest, True)

    def test_mirror_keeps_revision(self):
        n = "weights/dl3dv_full.pt"
        self.opts.hf_endpoint = "https://mirror.example"
        url = d.source_for(n, d.EXTERNAL[n], self.opts)
        self.assertEqual(
            url,
            d.EXTERNAL[n]["url"].replace(
                "https://huggingface.co", self.opts.hf_endpoint
            ),
        )
        self.opts.checkpoints = "https://example.org/repo/resolve/abc"
        self.assertEqual(
            d.source_for(self.name, self.record, self.opts),
            self.opts.checkpoints + "/" + self.name,
        )
