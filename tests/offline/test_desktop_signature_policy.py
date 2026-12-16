"""Signature policy of the desktop scripts (tools/desktop_release.sh): signing is required unless the operator sets
NV_RS_ALLOW_UNSIGNED=1 on a running kernel that loads unsigned modules and no boot entry that loads them enforces
signatures on its command line."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_uninstall_unbind_order import sandbox_works

ROOT = Path(__file__).resolve().parents[2]


def run_policy(function, lockdown=None, allow_unsigned=None, securityfs_mounted=False, files=None):
    """Runs FUNCTION from tools/desktop_release.sh in a sandbox whose /sys/kernel/security/lockdown holds LOCKDOWN
    (absent when None), with no sig_enforce parameter and no Secure Boot (mokutil fails, no EFI variables).
    SECURITYFS_MOUNTED lists securityfs at /sys/kernel/security in /proc/mounts; the sandbox cannot mount one.
    FILES maps absolute sandbox paths to their contents, or to (contents, mode)."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "hooks.sh").write_text("mokutil() { return 1; }\n")
        mounts = "securityfs /sys/kernel/security securityfs rw 0 0\n" if securityfs_mounted else ""
        (work / "mounts").write_text(mounts)
        args = [shutil.which("bwrap"), "--unshare-all", "--die-with-parent",
                "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                "--dev", "/dev", "--dir", "/sys/kernel/security", "--dir", "/proc",
                "--ro-bind", str(work / "mounts"), "/proc/mounts"]
        if lockdown is not None:
            (work / "lockdown").write_text(lockdown + "\n")
            args += ["--ro-bind", str(work / "lockdown"), "/sys/kernel/security/lockdown"]
        for index, (path, text) in enumerate((files or {}).items()):
            text, mode = text if isinstance(text, tuple) else (text, 0o644)
            (work / f"file{index}").write_text(text)
            (work / f"file{index}").chmod(mode)
            args += ["--ro-bind", str(work / f"file{index}"), path]
        args += ["--ro-bind", str(ROOT / "tools/desktop_release.sh"), "/work/desktop_release.sh",
                 "--ro-bind", str(work / "hooks.sh"), "/work/hooks.sh",
                 "--clearenv", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "BASH_ENV", "/work/hooks.sh"]
        if allow_unsigned is not None:
            args += ["--setenv", "NV_RS_ALLOW_UNSIGNED", allow_unsigned]
        args += ["/bin/bash", "-c", f". /work/desktop_release.sh; {function}"]
        return subprocess.run(args, capture_output=True, timeout=10).returncode == 0


def evaluate(arguments):
    """The status and output of nv_rs_cmdline_enforces_signatures for a linux line with the GRUB text ARGUMENTS after
    its image (a pure function: no sandbox needed). ARGUMENTS as bytes reach the script as they are, whatever the
    locale's encoding (a lone Latin-1 byte such as 0xa0); as text they are encoded with it."""
    line = b"/vmlinuz-6.8 " + arguments if isinstance(arguments, bytes) else "/vmlinuz-6.8 " + arguments
    result = subprocess.run(["bash", "-c", '. "$1"; nv_rs_cmdline_enforces_signatures "$2"', "policy",
                             str(ROOT / "tools/desktop_release.sh"), line],
                            capture_output=True, text=True, timeout=10)
    return result.returncode, result.stdout.strip()


def enforcing_argument(arguments):
    """The enforcing kernel parameter nv_rs_cmdline_enforces_signatures prints for ARGUMENTS, None when it finds
    nothing."""
    status, output = evaluate(arguments)
    if status not in (0, 1):
        raise AssertionError(f"{arguments!r} not evaluated: {output}")
    return output if status == 0 else None


class CommandLinePolicyTests(unittest.TestCase):
    def test_module_sig_enforce(self):
        # A bare bool parameter is true (param_set_bool); values as kstrtobool reads them; - and _ are alike.
        for cmdline in ("ro module.sig_enforce", "ro module.sig_enforce=1", "module.sig_enforce=Y quiet",
                        "module.sig-enforce=on", 'module.sig_enforce="y"', "module.sig_enforce=true"):
            with self.subTest(cmdline=cmdline):
                self.assertIsNotNone(enforcing_argument(cmdline))
        for cmdline in ("ro quiet", "module.sig_enforce=0", "module.sig_enforce=n", "module.sig_enforce=off",
                        "module.sig_enforce=", "xmodule.sig_enforce=1", "'*'"):
            with self.subTest(cmdline=cmdline):
                self.assertIsNone(enforcing_argument(cmdline))

    def test_enforcement_cannot_be_cleared_later_on_the_line(self):
        # sig_enforce is bool_enable_only: a later false is refused (-EROFS), the first true stays.
        self.assertEqual(enforcing_argument("module.sig_enforce=1 module.sig_enforce=0"), "module.sig_enforce=1")
        self.assertEqual(enforcing_argument("module.sig_enforce=0 module.sig_enforce=1"), "module.sig_enforce=1")

    def test_lockdown(self):
        self.assertEqual(enforcing_argument("ro lockdown=integrity"), "lockdown=integrity")
        self.assertEqual(enforcing_argument("lockdown=confidentiality"), "lockdown=confidentiality")
        self.assertIsNone(enforcing_argument("lockdown=none"))
        self.assertIsNone(enforcing_argument("lockdown"))


class GrubCommandLineTests(unittest.TestCase):
    """The linux line is GRUB script text: GRUB evaluates its words (grub-core/script/yylex.l, script/execute.c),
    builds the kernel command line from them (lib/cmdline.c grub_create_loader_cmdline: BOOT_IMAGE=, \\ ' " escaped,
    a word with a space in double quotes), and the kernel splits that (lib/cmdline.c next_arg)."""

    def test_grub_quotes_are_removed_before_the_kernel_reads_the_line(self):
        for arguments, enforcing in (("'module.sig_enforce=1'", "module.sig_enforce=1"),
                                     ("module.sig_enforce='1'", "module.sig_enforce=1"),
                                     ("module.sig_enforce=\"on\"", "module.sig_enforce=on"),
                                     ("'lockdown'=integrity", "lockdown=integrity"),
                                     ("lockdown=\"confidentiality\"", "lockdown=confidentiality"),
                                     ("module.sig\\_enforce=1", "module.sig_enforce=1"),
                                     ("quiet '' module.sig_enforce", "module.sig_enforce")):
            with self.subTest(arguments=arguments):
                self.assertEqual(enforcing_argument(arguments), enforcing)

    def test_a_word_with_a_space_is_one_kernel_argument(self):
        # GRUB puts it in double quotes; the kernel drops them and reads the value up to the closing quote.
        self.assertEqual(enforcing_argument("'module.sig_enforce=1 x'"), "module.sig_enforce=1 x")
        self.assertIsNone(enforcing_argument("'x module.sig_enforce=1'"))

    def test_the_kernel_splits_where_grub_does_not(self):
        # GRUB quotes only words with a space: a tab or Latin-1 0xa0 in a word separates kernel arguments, and so
        # does a space after an escaped quote, which ends the kernel's quoting.
        for arguments in ("'a\tmodule.sig_enforce=1'", b"a\xa0module.sig_enforce=1",
                          "'a\" module.sig_enforce=1 \"b'"):
            with self.subTest(arguments=arguments):
                self.assertEqual(enforcing_argument(arguments), "module.sig_enforce=1")

    def test_quotes_grub_passes_on_are_part_of_the_argument(self):
        # A quote GRUB keeps is escaped with a backslash, which the kernel keeps: neither name nor value matches.
        for arguments in ("'\"module.sig_enforce=1\"'", "\\\"module.sig_enforce=1", "lockdown=\"\\\"integrity\\\"\"",
                          "module.sig_enforce=\\'1\\'"):
            with self.subTest(arguments=arguments):
                self.assertIsNone(enforcing_argument(arguments))
        # An escaped quote opens a kernel quote that takes the arguments after it into the same argument.
        self.assertIsNone(enforcing_argument("'x\"' module.sig_enforce=1"))

    def test_comments_and_init_arguments(self):
        self.assertIsNone(enforcing_argument("quiet # module.sig_enforce=1"))
        self.assertEqual(enforcing_argument("a#b module.sig_enforce=1"), "module.sig_enforce=1")
        self.assertIsNone(enforcing_argument("quiet -- module.sig_enforce=1"))
        self.assertEqual(enforcing_argument("quiet x=-- module.sig_enforce=1"), "module.sig_enforce=1")

    def test_text_whose_words_depend_on_grub_at_boot_is_not_evaluated(self):
        for arguments in ("quiet $extra", "\"${extra}\"", "$\"text\"", "'unterminated", "\"unterminated",
                          "quiet\nmodule.sig_enforce=1", "a;b", "a|b", "{", "trailing\\", "/x/*.cfg", "*", "(hd0)/a\\b"):
            with self.subTest(arguments=arguments):
                status, output = evaluate(arguments)
                self.assertEqual(status, 2, output)
                self.assertTrue(output)
        # quoted, these characters are text
        self.assertIsNone(enforcing_argument("'$extra' \"a;b\" '*'"))


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class RunningKernelPolicyTests(unittest.TestCase):
    def test_active_lockdown_level(self):
        # securityfs brackets the active level (security/lockdown/lockdown.c).
        self.assertTrue(run_policy("nv_rs_signature_required", "none [integrity] confidentiality"))
        self.assertTrue(run_policy("nv_rs_signature_required", "none integrity [confidentiality]"))
        self.assertFalse(run_policy("nv_rs_signature_required", "[none] integrity confidentiality"))

    def test_unreadable_lockdown_counts_as_enforcing(self):
        # securityfs neither mounted nor mountable (the sandbox has no /run for the private mount): fail safe.
        self.assertTrue(run_policy("nv_rs_signature_required", None))
        self.assertFalse(run_policy("nv_rs_unsigned_allowed", None, allow_unsigned="1"))

    def test_securityfs_without_lockdown_lsm(self):
        self.assertFalse(run_policy("nv_rs_signature_required", None, securityfs_mounted=True))
        self.assertTrue(run_policy("nv_rs_unsigned_allowed", None, allow_unsigned="1", securityfs_mounted=True))


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class UnsignedOptOutTests(unittest.TestCase):
    def test_signing_is_required_without_the_opt_out(self):
        self.assertFalse(run_policy("nv_rs_unsigned_allowed", "[none] integrity confidentiality"))
        self.assertFalse(run_policy("nv_rs_unsigned_allowed", "[none] integrity confidentiality", allow_unsigned="0"))

    def test_opt_out_on_a_permissive_kernel(self):
        self.assertTrue(run_policy("nv_rs_unsigned_allowed", "[none] integrity confidentiality", allow_unsigned="1"))

    def test_opt_out_refused_on_an_enforcing_kernel(self):
        self.assertFalse(run_policy("nv_rs_unsigned_allowed", "none [integrity] confidentiality", allow_unsigned="1"))

    def test_opt_out_refused_for_an_enforcing_boot_entry(self):
        # The running kernel is permissive, an entry that loads the modules is not.
        permissive = "[none] integrity confidentiality"
        self.assertFalse(run_policy('NV_RS_ENTRY_CMDLINES=("/vmlinuz ro quiet" "/vmlinuz ro module.sig_enforce=1"); '
                                    "nv_rs_unsigned_allowed", permissive, allow_unsigned="1"))
        self.assertFalse(run_policy("NV_RS_ENTRY_CMDLINES=(\"/vmlinuz ro 'module.sig_enforce=1'\"); "
                                    "nv_rs_unsigned_allowed", permissive, allow_unsigned="1"))
        self.assertTrue(run_policy('NV_RS_ENTRY_CMDLINES=("/vmlinuz ro quiet" "/vmlinuz ro module.sig_enforce=0"); '
                                   "nv_rs_unsigned_allowed", permissive, allow_unsigned="1"))

    def test_opt_out_refused_for_an_entry_grub_evaluates_at_boot(self):
        permissive = "[none] integrity confidentiality"
        self.assertFalse(run_policy("NV_RS_ENTRY_CMDLINES=('/vmlinuz ro $extra_cmdline'); "
                                    "nv_rs_unsigned_allowed", permissive, allow_unsigned="1"))


# As the scripts collect the list: a failed scan stops them (status 3 here) before the opt-out is decided.
PUBLISHED = "nv_rs_add_published_cmdlines || exit 3; "
STAGE1_ENTRY = ("menuentry 'Ubuntu — nvidia_rs Desktop (Stage 1)' {\n"
                "\tlinux\t/vmlinuz-6.8 root=UUID=r ro lockdown=integrity nv_rs_desktop=stage1\n}\n")
STOCK_ENTRY = "menuentry 'Ubuntu' {\n\tlinux\t/vmlinuz-6.8 root=UUID=r ro module.sig_enforce=1\n}\n"


@unittest.skipUnless(sandbox_works(), "requires bubblewrap and a usable namespace")
class PublishedEntryTests(unittest.TestCase):
    def test_published_menu_and_source_entries(self):
        # Only nvidia_rs entries (nv_rs_desktop=) count: the stock entry loads none of these modules.
        permissive = "[none] integrity confidentiality"
        for path in ("/boot/grub/grub.cfg", "/boot/grub2/grub.cfg", "/etc/grub.d/42_nvidia_rs"):
            with self.subTest(path=path):
                self.assertFalse(run_policy(PUBLISHED +
                                            "nv_rs_unsigned_allowed", permissive, allow_unsigned="1",
                                            files={path: STOCK_ENTRY + STAGE1_ENTRY}))
        self.assertTrue(run_policy(PUBLISHED +
                                   "nv_rs_unsigned_allowed", permissive, allow_unsigned="1",
                                   files={"/boot/grub/grub.cfg": STOCK_ENTRY}))

    def test_a_command_continued_over_lines_counts_as_one(self):
        # GRUB reads a line that ends in a backslash on into the next: the entry's marker is on the second line.
        permissive = "[none] integrity confidentiality"
        continued = ("menuentry 'Ubuntu — nvidia_rs Desktop (Stage 1)' {\n"
                     "\tlinux\t/vmlinuz-6.8 root=UUID=r ro module.sig_enforce=1 \\\n"
                     "\t\tnv_rs_desktop=stage1\n}\n")
        self.assertFalse(run_policy(PUBLISHED + "nv_rs_unsigned_allowed", permissive, allow_unsigned="1",
                                    files={"/boot/grub/grub.cfg": STOCK_ENTRY + continued}))
        # an escaped backslash at the end of a line continues nothing: the entry below is permissive
        escaped = ("menuentry 'Ubuntu — nvidia_rs Desktop (Stage 1)' {\n"
                   "\tlinux\t/vmlinuz-6.8 root=UUID=r ro nv_rs_desktop=stage1 a\\\\\n}\n")
        self.assertTrue(run_policy(PUBLISHED + "nv_rs_unsigned_allowed", permissive, allow_unsigned="1",
                                   files={"/boot/grub/grub.cfg": escaped}))

    def test_a_comment_ending_in_a_backslash_continues_nothing(self):
        # GRUB ends a comment at its line break: the linux line below it is a command of its own, which enforces.
        permissive = "[none] integrity confidentiality"
        commented = ("menuentry 'Ubuntu — nvidia_rs Desktop (Stage 1)' {\n"
                     "\t# path ends with \\\n"
                     "\tlinux\t/vmlinuz-6.8 root=UUID=r ro module.sig_enforce=1 nv_rs_desktop=stage1\n}\n")
        self.assertFalse(run_policy(PUBLISHED + "nv_rs_unsigned_allowed", permissive, allow_unsigned="1",
                                    files={"/boot/grub/grub.cfg": STOCK_ENTRY + commented}))

    @unittest.skipIf(os.geteuid() == 0, "root reads a file whatever its mode")
    def test_an_unreadable_menu_stops_the_scan(self):
        # A menu the scan cannot read may hold the only enforcing entry: the scan fails instead of finding none.
        self.assertFalse(run_policy(PUBLISHED + "exit 0", files={"/boot/grub/grub.cfg": (STAGE1_ENTRY, 0)}))
        self.assertTrue(run_policy(PUBLISHED + "exit 0", files={"/boot/grub/grub.cfg": (STAGE1_ENTRY, 0o644)}))


if __name__ == "__main__":
    unittest.main()
