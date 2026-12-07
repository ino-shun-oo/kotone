"""Repository hygiene for the public repositories (kotone, kotone-lab).

Self-contained: copy into a public repository as tests/test_repo_hygiene.py. It also passes in
the full development tree.

- .gitignore / .gitattributes behave as intended, checked with `git check-ignore --no-index` /
  `git check-attr` on hypothetical paths (no files created, no Git state changed). Case-sensitive
  mode (Linux / Raspberry Pi) is simulated with core.ignorecase=false.
- No tracked file is a model weight, an audio recording, a dataset body or a credentials file.
- Model hypothesis files (*.hyp.jsonl) are kept private: they must not be tracked in a public
  repository (the full development tree, recognised by its management/ directory, keeps them).
"""

import shutil
import subprocess
import unittest
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]

IGNORED = [
    # credentials / keys
    ".env", ".ENV", ".env.local", "secrets.yaml", "secrets.json", "Credentials.json", "id_rsa",
    "key.pem", "server.KEY", "release.jks", "app.keystore", "local.properties",
    "google-services.json", ".pypirc",
    # personal audio / recordings
    "voice.wav", "VOICE.WAV", "a.flac", "a.mp3", "rec.3gp", "rec.amr", "recordings/a.txt",
    "src/private/a.txt",
    # dataset bodies / archives
    "datasets/jsut/raw/a.txt", "datasets/jsut/processed/x", "datasets/jsut/data.zip",
    # weights
    "models/kotone/weights/a.txt", "models/m.pt", "models/M.SAFETENSORS", "models/m.onnx",
    "models/pytorch_model.bin", "models/k/emb.npy", "checkpoints/a",
    # raw experiment / benchmark output
    "experiments/ml/EXP-1/logs/a.txt", "experiments/ml/EXP-1/outputs/r.json", "train.log",
    "benchmarks/results/raw/x.json",
    # temp / build
    ".tmp/x", "a.tmp", "build/x", "sdk/android/app/build/x", "src/__pycache__/a.pyc", ".venv/x",
]

KEPT = [
    "src/kotone/build/__init__.py", "tools/build/x.ps1", "src/kotone/env/__init__.py",
    "datasets/jsut/README.md", "datasets/jsut/download.py", "datasets/jsut/manifest.jsonl",
    "models/kotone/config.yaml", "models/kotone/kotone_model.json", "experiments/ml/EXP-1/summary.md",
    "experiments/ml/EXP-1/metrics.csv", "benchmarks/results/summary.json",
    "benchmarks/kotone_bench/metrics.py", "tests/test_a.py", "tests/fixtures/audio/public/a.wav",
    "docs/secrets-policy.md", ".env.example", "tools/run.bat", "pyproject.toml",
]

WEIGHT_SUFFIXES = {".pt", ".pth", ".onnx", ".safetensors", ".bin", ".ckpt", ".npy", ".npz", ".h5", ".tflite"}
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".3gp", ".amr"}
SECRET_NAMES = {".env", "id_rsa", "credentials.json", "secrets.json", "secrets.yaml", ".pypirc",
                "google-services.json", "local.properties"}
PUBLIC_AUDIO_DIR = PurePosixPath("tests/fixtures/audio/public")
DATA_BODY_DIRS = {"raw", "processed", "downloads", "cache"}
DEV_TREE = (ROOT / "management").is_dir()


def _git_available() -> bool:
    if shutil.which("git") is None:
        return False
    r = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=ROOT,
                       capture_output=True, text=True)
    return r.returncode == 0


def forbidden_reason(path: str, public: bool = True) -> str | None:
    """Why a tracked path must not be in a public repository, or None if it may be."""
    p = PurePosixPath(path)
    if public and p.name.lower().endswith(".hyp.jsonl"):
        return "model hypotheses (kept private)"
    suffix, name, parts = p.suffix.lower(), p.name.lower(), p.parts
    if suffix in WEIGHT_SUFFIXES or "weights" in parts or "checkpoints" in parts:
        return "model weight"
    if suffix in AUDIO_SUFFIXES and PUBLIC_AUDIO_DIR not in p.parents:
        return "audio outside tests/fixtures/audio/public"
    if parts and parts[0] == "datasets" and DATA_BODY_DIRS & set(parts[1:-1]):
        return "dataset body"
    if name in SECRET_NAMES or suffix in {".pem", ".key", ".jks", ".keystore"}:
        return "credentials"
    if parts and parts[0] in {"recordings", "private"} or "private" in parts[:-1]:
        return "personal recordings / private"
    return None


@unittest.skipUnless(_git_available(), "git repository not available")
class GitIgnoreTest(unittest.TestCase):
    def _ignored(self, paths, ignorecase):
        r = subprocess.run(["git", "-c", f"core.ignorecase={ignorecase}", "check-ignore", "--no-index",
                            "--stdin"], cwd=ROOT, input=("\n".join(paths) + "\n").encode("utf-8"),
                           capture_output=True)  # bytes: avoid Windows CRLF translation on stdin
        return set(r.stdout.decode("utf-8").splitlines())

    def _check(self, ignorecase):
        got = self._ignored(IGNORED + KEPT, ignorecase)
        self.assertEqual(sorted(set(IGNORED) - got), [], "should be ignored but are tracked")
        self.assertEqual(sorted(got & set(KEPT)), [], "should be tracked but are ignored")

    def test_windows_mode(self):
        self._check("true")

    def test_case_sensitive_mode(self):
        self._check("false")


@unittest.skipUnless(_git_available(), "git repository not available")
class GitAttributesTest(unittest.TestCase):
    def _attr(self, path, name):
        r = subprocess.run(["git", "check-attr", name, "--", path], cwd=ROOT,
                           capture_output=True, text=True)
        return r.stdout.strip().rsplit(": ", 1)[-1]

    def test_eol(self):
        self.assertEqual(self._attr("a.py", "eol"), "lf")
        self.assertEqual(self._attr("run.bat", "eol"), "crlf")
        self.assertEqual(self._attr("RUN.CMD", "eol"), "crlf")
        self.assertEqual(self._attr("x.wav", "binary"), "set")
        self.assertEqual(self._attr("m.onnx", "binary"), "set")


class ForbiddenRuleTest(unittest.TestCase):
    def test_rule(self):
        for p in ("models/vad_tiny/model.onnx", "models/x/weights/a.txt", "a/b.WAV",
                  "datasets/fleurs_ja/processed/wav/a.txt", ".env", "k/key.pem", "recordings/a.txt"):
            self.assertIsNotNone(forbidden_reason(p), p)
        self.assertIsNotNone(forbidden_reason("benchmarks/results/x/asr_a.hyp.jsonl"))
        self.assertIsNone(forbidden_reason("benchmarks/results/x/asr_a.hyp.jsonl", public=False))
        for p in ("models/vad_tiny/kotone_model.json", "tests/fixtures/audio/public/a.wav",
                  "datasets/fleurs_ja/README.md", ".env.example", "src/kotone/audio/io.py",
                  "benchmarks/results/x/suite.json"):
            self.assertIsNone(forbidden_reason(p), p)


@unittest.skipUnless(_git_available(), "git repository not available")
class TrackedFilesTest(unittest.TestCase):
    def test_no_forbidden_tracked_files(self):
        r = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)
        files = [f for f in r.stdout.decode("utf-8").split("\0") if f]
        bad = sorted(f"{f}: {why}" for f in files if (why := forbidden_reason(f, public=not DEV_TREE)))
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
