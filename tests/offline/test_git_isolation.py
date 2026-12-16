"""The git-fixture tests must not write into the repository named by an inherited GIT_DIR (a hook exports one)."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from git_isolation import fixture_env, isolate_git_env

HERE = Path(__file__).resolve().parent


def git(*args, **kw):
    return subprocess.run(["git", *args], env=fixture_env(), capture_output=True, text=True, **kw)


def snapshot(root):
    """Digest of every file under `root` (git dirs, refs, packed-refs, hooks, logs, config, index, work trees)."""
    h = hashlib.sha256()
    for path in sorted(p for p in Path(root).rglob("*") if p.is_file()):
        h.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    return h.hexdigest()


@unittest.skipUnless(shutil.which("git"), "Git required")
class GitIsolationTests(unittest.TestCase):
    def test_metadata_query_ignores_invalid_home_config(self):
        with tempfile.TemporaryDirectory() as home:
            (Path(home) / ".gitconfig").write_text("[invalid\n")
            # Only HOME points at the bad file: a query that used the caller's environment would die on it.
            with patch.dict(os.environ, HOME=home):
                os.environ.pop("GIT_CONFIG_GLOBAL", None)
                os.environ.pop("GIT_CONFIG_NOSYSTEM", None)
                env = fixture_env()
            self.assertNotIn("GIT_CONFIG_GLOBAL", env)

    def test_harness_and_direct_fixtures_preserve_config(self):
        policy = dict(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
                      GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="fixture.marker",
                      GIT_CONFIG_VALUE_0="preserved", GIT_CONFIG_PARAMETERS="'fixture.other'='yes'")
        with patch.dict(os.environ, **policy, GIT_DIR="decoy", GIT_INDEX_FILE="decoy-index"):
            self.assertEqual(git("config", "--get", "fixture.marker", check=True).stdout.strip(), "preserved")
            self.assertEqual(git("config", "--get", "fixture.other", check=True).stdout.strip(), "yes")
            case = unittest.TestCase()
            try:
                isolate_git_env(case)
                self.assertNotIn("GIT_DIR", os.environ)
                self.assertNotIn("GIT_INDEX_FILE", os.environ)
                for key, value in policy.items():
                    self.assertEqual(os.environ.get(key), value)
            finally:
                case.doCleanups()
            self.assertEqual(os.environ["GIT_DIR"], "decoy")

    def make_repo(self, tmp, name, linked=False):
        """A throwaway repo standing in for the real one. Returns (gitdir, extra env the caller would export)."""
        work = Path(tmp) / name
        self.assertEqual(git("init", "-q", str(work)).returncode, 0)
        if not linked:
            gitdir = work / ".git"
            return gitdir, dict(GIT_DIR=str(gitdir), GIT_WORK_TREE=str(work), GIT_INDEX_FILE=str(gitdir / "index"))
        # Only the linked gitdir matters here. Avoid a seed commit and checkout
        # (both can invoke host hooks); verify Git recognizes the common dir.
        common = work / ".git"
        gitdir = common / "worktrees" / "decoy"
        gitdir.mkdir(parents=True)
        linked_work = Path(tmp) / (name + "-wt")
        linked_work.mkdir()
        pointer = linked_work / ".git"
        pointer.write_text(f"gitdir: {gitdir}\n")
        (gitdir / "gitdir").write_text(f"{pointer}\n")
        (gitdir / "commondir").write_text("../..\n")
        (gitdir / "HEAD").write_text("ref: refs/heads/decoy-linked\n")
        actual = git("-C", str(linked_work), "rev-parse", "--git-common-dir", check=True)
        self.assertTrue((linked_work / actual.stdout.strip()).samefile(common))
        return gitdir, dict(GIT_DIR=str(gitdir))

    def run_under(self, args, exported):
        env = dict(fixture_env(), **exported, GIT_AUTHOR_NAME="x", GIT_AUTHOR_EMAIL="x@example.invalid",
                   GIT_COMMITTER_NAME="x", GIT_COMMITTER_EMAIL="x@example.invalid")
        return subprocess.run([sys.executable, *args], cwd=HERE, env=env, capture_output=True, text=True, timeout=600)

    def check_module(self, module, linked):
        with tempfile.TemporaryDirectory() as tmp:
            gitdir, exported = self.make_repo(tmp, "decoy", linked)
            before = snapshot(tmp)
            bare = git("--git-dir", str(gitdir), "config", "core.bare").stdout.strip()
            run = self.run_under(["-m", "unittest", "-v", module], exported)
            # the state of the inherited repository is judged first, then the child's result
            self.assertEqual(snapshot(tmp), before, f"{module} changed the inherited repository ({'linked' if linked else 'plain'})")
            self.assertEqual(git("--git-dir", str(gitdir), "config", "core.bare").stdout.strip(), bare)
            self.assertEqual(run.returncode, 0, f"{module} failed:\n{run.stdout}\n{run.stderr}")
            return run

    def test_build_receipt(self):
        for linked in (False, True):
            with self.subTest(linked=linked):
                self.assertNotIn("skipped", self.check_module("test_build_receipt", linked).stderr)

    def test_qualification_cargo(self):
        for linked in (False, True):
            with self.subTest(linked=linked):
                if "skipped" in self.check_module("test_qualification_cargo", linked).stderr:
                    self.skipTest("Cargo, rustc or Git missing: the fixture repos were not exercised")

    def test_harness_leaves_the_callers_repository_alone(self):
        """One inner test (test_build_receipt), run with the caller's GIT_DIR/GIT_WORK_TREE/GIT_INDEX_FILE naming a
        throwaway repo, through this same harness code path."""
        with tempfile.TemporaryDirectory() as tmp:
            gitdir, exported = self.make_repo(tmp, "caller")
            before = snapshot(tmp)
            run = self.run_under(["-m", "unittest", "-q", "test_git_isolation.GitIsolationTests.test_build_receipt"], exported)
            self.assertEqual(snapshot(tmp), before, "the harness touched the caller's repository")
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
