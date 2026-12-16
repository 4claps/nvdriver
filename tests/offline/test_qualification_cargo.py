"""Exercise cache isolation with real tiny Rust checkouts, no hardware."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
from qualification_cargo import prepare, run
from git_isolation import isolate_git_env

_saved_toolchain = None


def setUpModule():
    # The fixtures run cargo in temporary checkouts outside the repository, where its
    # rust-toolchain.toml does not apply. On a rustup host without a default toolchain cargo
    # then refuses to run, so pin the repository's channel unless the caller already chose one.
    global _saved_toolchain
    _saved_toolchain = os.environ.get("RUSTUP_TOOLCHAIN")
    if _saved_toolchain is None:
        import tomllib  # Python 3.11+; only needed when the caller has not pinned a toolchain
        channel = tomllib.loads((REPO / "rust-toolchain.toml").read_text())["toolchain"]["channel"]
        os.environ["RUSTUP_TOOLCHAIN"] = channel


def tearDownModule():
    if _saved_toolchain is None:
        os.environ.pop("RUSTUP_TOOLCHAIN", None)


@unittest.skipUnless(all(shutil.which(t) for t in ("cargo", "rustc", "git")),
                     "Cargo, rustc and Git required")
class QualificationCargoTests(unittest.TestCase):
    def setUp(self):
        isolate_git_env(self)  # a hook-exported GIT_DIR must not redirect the fixture repos
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.cache = self.root / "cache"
        self.a = self.fixture("alpha")
        self.b = self.fixture("beta")

    def fixture(self, name):
        p = self.root / name
        (p / "src").mkdir(parents=True)
        (p / "Cargo.toml").write_text(
            '[package]\nname = "cache-isolation-fixture"\nversion = "0.1.0"\nedition = "2021"\n')
        (p / "src/lib.rs").write_text(f"#[test] fn checkout_{name}() {{}}\n")
        env = dict(os.environ, RUSTC_WRAPPER="", RUSTC_WORKSPACE_WRAPPER="",
                   CARGO_NET_OFFLINE="true")
        subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=p, env=env,
                       check=True, capture_output=True)
        self.git(p, "init", "-q")
        self.git(p, "add", ".")
        self.git(p, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "commit", "-qm", "fixture")
        return p

    def git(self, p, *args):
        return subprocess.check_output(["git", "-C", str(p), *args], text=True).strip()

    def prep(self, p):
        return prepare(p, self.cache, self.git(p, "rev-parse", "HEAD"),
                       dict(os.environ, CARGO_NET_OFFLINE="true",
                            CARGO_TARGET_DIR="/untrusted/shared",
                            CARGO_BUILD_BUILD_DIR="/untrusted/shared/build"))

    def test_real_distinct_checkouts_and_warm_reuse(self):
        paths = {}
        for name, repo in (("alpha", self.a), ("beta", self.b), ("alpha", self.a)):
            p, env, identity, target = self.prep(repo)
            self.assertEqual(env["RUSTC_WRAPPER"], "")
            self.assertEqual(env["CARGO_TARGET_DIR"], str(target))
            self.assertEqual(env["CARGO_BUILD_BUILD_DIR"], str(target / "build"))
            if name in paths:
                self.assertEqual(target, paths[name])
            paths[name] = target
            r = subprocess.run(["cargo", "test", "--workspace", "--locked", "--", "--list"],
                               cwd=p, env=env, check=True, capture_output=True, text=True)
            self.assertIn(f"checkout_{name}: test", r.stdout)
            self.assertNotIn("checkout_beta: test" if name == "alpha" else "checkout_alpha: test", r.stdout)
        self.assertNotEqual(paths["alpha"], paths["beta"])

    def test_identical_commit_in_another_checkout_has_own_namespace(self):
        other = self.root / "clone"
        subprocess.run(["git", "clone", "--quiet", "--local", str(self.a), str(other)],
                       check=True, capture_output=True)
        a, b = self.prep(self.a), self.prep(other)
        self.assertEqual(a[2]["commit"], b[2]["commit"])
        self.assertEqual(a[2]["tree"], b[2]["tree"])
        self.assertNotEqual(a[3], b[3])

    def test_same_checkout_new_commit_and_dirty_refusal(self):
        _, _, _, old = self.prep(self.a)
        commit = self.git(self.a, "rev-parse", "HEAD")
        (self.a / "src/lib.rs").write_text("#[test] fn changed() {}\n")
        with self.assertRaisesRegex(ValueError, "clean checkout"):
            self.prep(self.a)
        self.git(self.a, "add", ".")
        self.git(self.a, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "commit", "-qm", "changed")
        with self.assertRaisesRegex(ValueError, "revision mismatch"):
            prepare(self.a, self.cache, commit)
        self.assertNotEqual(old, self.prep(self.a)[3])

    def test_refuses_inside_checkout_and_symlink_target(self):
        commit = self.git(self.a, "rev-parse", "HEAD")
        with self.assertRaisesRegex(ValueError, "outside checkout"):
            prepare(self.a, self.a / "target", commit)
        _, _, _, target = self.prep(self.a)
        target.rmdir()
        outside = self.root / "outside"
        outside.mkdir()
        target.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.prep(self.a)

    def test_run_propagates_test_failure_and_detects_checkout_change(self):
        commit = self.git(self.a, "rev-parse", "HEAD")
        real_run = subprocess.run
        def test_failure(command, *args, **kwargs):
            if command[:2] == ["cargo", "test"]:
                return subprocess.CompletedProcess(command, 7)
            return real_run(command, *args, **kwargs)
        with patch("qualification_cargo.subprocess.run", side_effect=test_failure):
            self.assertEqual(run(self.a, self.cache, commit), 7)
        def change(command, *args, **kwargs):
            if command[:2] == ["cargo", "test"]:
                (self.a / "src/lib.rs").write_text("dirty")
                return subprocess.CompletedProcess(command, 0)
            return real_run(command, *args, **kwargs)
        with patch("qualification_cargo.subprocess.run", side_effect=change):
            with self.assertRaisesRegex(ValueError, "clean checkout"):
                run(self.a, self.cache, commit)


if __name__ == "__main__":
    unittest.main()
