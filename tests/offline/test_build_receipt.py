"""Build receipt negative controls; synthetic binaries, never physical evidence."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import test_qualify_composable_hardware as fixtures
from git_isolation import isolate_git_env
from capture_build_receipt import CHECKS, capture, pin, validate, module_metadata as ORIGINAL_METADATA
from qualify_composable_hardware import qualify
from assemble_qualification_evidence import assemble_row, combine


class BuildReceiptTests(unittest.TestCase):
    def setUp(self):
        isolate_git_env(self)  # a hook-exported GIT_DIR must not redirect the fixture repo
        # Binary bytes here are synthetic. Real module metadata is exercised
        # separately with modinfo on retained kernel artifacts.
        self.metadata = {"name":"nvidia_rs","vermagic":"fixture SMP","alias":""}
        mock = patch("capture_build_receipt.module_metadata", side_effect=lambda _: dict(self.metadata))
        mock.start()
        self.addCleanup(mock.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        def git(*args):
            return subprocess.check_output(["git","-C",str(self.repo),*args],text=True).strip()
        self.git = git
        git("init","-q")
        (self.repo/"source").write_text("fixture")
        git("add","source")
        git("-c","user.name=Fixture","-c","user.email=fixture@example.invalid","commit","-qm","fixture")
        self.commit = git("rev-parse","HEAD")
        self.names = {k:k for k in ("module","rust_object","audit","build_log","kernel_config")}
        for k in ("module","rust_object","build_log","kernel_config"):
            (self.root/k).write_text("fixture "+k)
        self.audit = {"passed":True,"module_checks_run":True,"checks":{k:True for k in CHECKS},
                      "module_sha256":pin(self.root,"module")["sha256"],
                      "object_sha256":pin(self.root,"rust_object")["sha256"]}
        (self.root/"audit").write_text(json.dumps(self.audit))

    def capture(self):
        return capture(self.repo,self.root,self.commit,"fixture",self.names)

    def test_digest_streaming_without_python311_helper(self):
        import hashlib
        from unittest.mock import patch
        from capture_build_receipt import digest
        data = bytes(range(256)) * 10001
        path = self.root / "large"
        path.write_bytes(data)
        with patch.object(hashlib, "file_digest", None, create=True):
            self.assertEqual(digest(path), hashlib.sha256(data).hexdigest())

    def test_clean_source_and_pinned_binaries(self):
        receipt = self.capture()
        validate(receipt,self.root,self.commit,self.audit["module_sha256"],"fixture")
        self.assertFalse(receipt["activation_allowed"])
        (self.repo/"source").write_text("dirty")
        with self.assertRaisesRegex(ValueError,"checkout must be clean"):
            self.capture()
        self.git("restore","source")
        with self.assertRaisesRegex(ValueError,"revision mismatch"):
            capture(self.repo,self.root,"c"*40,"fixture",self.names)

    def test_altered_artifacts_and_failed_audit(self):
        r = self.capture()
        for name in ("module","rust_object","audit","build_log","kernel_config"):
            p = self.root/name
            original = p.read_bytes()
            p.write_bytes(original+b" ")
            with self.assertRaisesRegex(ValueError,"digest mismatch"):
                validate(r,self.root,self.commit,self.audit["module_sha256"],"fixture")
            p.write_bytes(original)
        for changes in ({"checks":{}},{"module_checks_run":False},{"object_sha256":"f"*64}):
            (self.root/"audit").write_text(json.dumps(dict(self.audit,**changes)))
            with self.assertRaises(ValueError):
                self.capture()

    def test_actual_metadata_must_agree_with_receipt(self):
        receipt = self.capture()
        for field, value, error in (
            ("name","nvidia","module name"),
            ("vermagic","different SMP","vermagic kernel mismatch"),
            ("vermagic","","vermagic kernel mismatch"),
            ("alias","pci:v000010DEd*","PCI aliases"),
        ):
            with self.subTest(field=field,value=value):
                before = self.metadata[field]
                self.metadata[field] = value
                with self.assertRaisesRegex(ValueError,error):
                    validate(receipt,self.root,self.commit,self.audit["module_sha256"],"fixture")
                self.metadata[field] = before

    def test_metadata_reader_rejects_unreadable_module(self):
        # Exercise real command construction and error translation without
        # requiring kmod on every offline CI worker.
        with patch("capture_build_receipt.shutil.which",return_value="/fixture/modinfo"), \
             patch("capture_build_receipt.subprocess.check_output",side_effect=subprocess.CalledProcessError(1,"modinfo")):
            with self.assertRaisesRegex(ValueError,"unable to read module metadata"):
                ORIGINAL_METADATA(self.root/"module")

    def test_distinct_artifact_names_cannot_share_a_file(self):
        config = self.root / "kernel_config"
        log = self.root / "build_log"
        config.unlink()
        config.hardlink_to(log)
        with self.assertRaisesRegex(ValueError, "build artifact paths reused"):
            self.capture()
        config.unlink()
        config.write_bytes(log.read_bytes())
        self.capture()

    def test_wrong_module_or_kernel_and_paths(self):
        r = self.capture()
        for commit,module,kernel in (("a"*40,self.audit["module_sha256"],"fixture"),
                                     (self.commit,"f"*64,"fixture"),
                                     (self.commit,self.audit["module_sha256"],"other")):
            with self.assertRaises(ValueError):
                validate(r,self.root,commit,module,kernel)
        bad = copy.deepcopy(r)
        bad["artifacts"]["module"]["path"] = "../elsewhere"
        with self.assertRaises((ValueError,OSError)):
            validate(bad,self.root,self.commit,self.audit["module_sha256"],"fixture")

    def test_matrix_requires_receipt_for_each_schema2_row(self):
        fixture = fixtures.MatrixTests("test_two_architectures_required")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.root = self.root
        module = self.audit["module_sha256"]
        receipt = self.capture()
        receipt["candidate_commit"] = fixtures.COMMIT  # synthetic lineage only
        ref = fixture.report("receipt.json",receipt)
        rows = []
        for arch in (0x17,0x19):
            row = fixture.row(arch)
            first = json.loads((self.root/row["first_open"]["path"]).read_text())
            first["module_sha256"] = module
            row["first_open"] = fixture.report(row["first_open"]["path"],first)
            perf = json.loads((self.root/row["performance"]["path"]).read_text())
            for pair in perf["pairs"]:
                pair["candidate"]["module_sha256"] = module
            row["performance"] = fixture.report(row["performance"]["path"],perf)
            row["parity_module_sha256"] = module
            row["build_receipt"] = ref
            rows.append(row)
        matrix = {"schema":2,"candidate_commit":fixtures.COMMIT,"architectures":rows}
        verdict = qualify(matrix,self.root)
        self.assertTrue(verdict["passes_declared_checks"],verdict)
        self.assertTrue(verdict["all_build_receipts_checked"])
        self.assertFalse(verdict["passes_content_checked_gate"])
        self.assertEqual(verdict["content_checked_gate_blockers"],
                         ["structured performance contents not checked for every architecture"])
        # Assembly and combination preserve receipt requirements.
        fragments = []
        for row in rows:
            m,v = assemble_row(self.root,fixtures.COMMIT,row["arch"],row["implementation"],
                **{k:row[k]["path"] for k in ("first_open","parity","performance","build_receipt")},
                host_id=row["first_open_host_id"],firmware=row["first_open_firmware"],parity_module_sha256=module)
            self.assertEqual(m["schema"],2)
            self.assertFalse(v["rows"][0]["blockers"])
            name = str(row["arch"])+".json"
            fixture.report(name,m)
            fragments.append(name)
        self.assertTrue(combine(self.root,fixtures.COMMIT,fragments)[1]["passes_declared_checks"])
        missing = copy.deepcopy(matrix)
        missing["architectures"][0].pop("build_receipt")
        self.assertFalse(qualify(missing,self.root)["passes_declared_checks"])
        # No silent downgrade of rows carrying build receipts.
        with self.assertRaisesRegex(ValueError,"schema 2"):
            qualify(dict(matrix,schema=1),self.root)
        for row in rows:
            name = row["performance"]["path"]
            perf = json.loads((self.root / name).read_text())
            row["performance"] = fixture.report(name, fixtures.structured_captures(perf, self.root))
        complete = qualify(matrix, self.root)
        self.assertTrue(complete["passes_content_checked_gate"], complete)
        self.assertEqual(complete["content_checked_gate_blockers"], [])
        (self.root/"build_log").write_text("modified")
        tampered = qualify(matrix,self.root)
        self.assertFalse(tampered["passes_declared_checks"])
        self.assertFalse(tampered["passes_content_checked_gate"])


if __name__ == "__main__":
    unittest.main()
