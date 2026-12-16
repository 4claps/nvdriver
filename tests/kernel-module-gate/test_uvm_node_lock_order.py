"""Check node lock ordering in the UVM interface entry points."""

import os
import re
import unittest
from pathlib import Path


ROOT = Path(os.environ.get("NV_RS_TEST_ROOT", Path(__file__).resolve().parents[2])).resolve()
SOURCE = ROOT / "src/nvidia/kernel/uvm_interface_ffi.rs"
DISPATCH = ROOT / "src/nvidia/src/uvm/interface_dispatch.rs"
RMAPI_C = ROOT / "kernel-open/nvidia/rmapi_node.c"
PIN = "nv_rs_rmapi_os_lock_user_pages"
PIN_CALL = re.compile(rf"\b{PIN}\s*\(")
NODE_MUTEX = re.compile(
    r"\b(?:mutex_lock_interruptible\s*\(\s*&nv_rs_rmapi_lock\s*\)"
    r"|nv_rs_rmapi_lock_acquire_interruptible\s*\(\s*\))"
)
NODE_UNLOCK = re.compile(r"\bmutex_unlock\s*\(\s*&nv_rs_rmapi_lock\s*\)")
CALLER_HOLDS_NODE = ("uvm_bind_channel_resources", "uvm_hw_set_page_directory")
NATIVE_CALL = re.compile(
    r"\b(?:uvm_hw_(?!set_page_directory\b)\w+|(?:setup|teardown)_p2p_mailbox_pair)\s*\("
)
NODE_UNLOCK = re.compile(r"\bmutex_unlock\s*\(\s*&nv_rs_rmapi_lock\s*\)\s*;")
UNPIN_TOKEN = r"\bnv_rs_rmapi_os_unlock_user_pages\s*\(\s*pp\s*\.\s*token\s*\)\s*;"
SIGNATURE = re.compile(
    r'\bpub\s+unsafe\s+extern\s+"C"\s+fn\s+nv_rs_uvm_iface_(\w+)\s*'
    r'\([^{}]*\)\s*(?:->\s*[^{}]+)?\{'
)
RM_READ = re.compile("|".join(map(re.escape, (
    "rmapi_node::uvm_bridge_", "retained_channel_checked(", "duped_handle_checked(",
    "rmapi_node::set_vaspace_page_directory_full(", "rmapi_node::bind_channel_context(",
    "rmapi_node::stop_channel_context(", "rmapi_node::lookup_memory(",
    "rmapi_node::uvm_check_pin_backing(",
))))
BUSY_GUARD = re.compile(
    r"NodeTryGuard::(acquire|try_once)\(\)\s*else\s*\{\s*"
    r"return\s+nv_rs_core::uvm::status::BUSY_RETRY\.0;?\s*\}"
)
SETUP = {
    "dup_address_space": ".dup_address_space(",
    "set_page_directory": "iface.set_page_directory(",
    "bind_channel_resources": "iface.bind_channel_resources(",
}
RM_STEP = {
    "unset_page_directory": "set_vaspace_page_directory_full",
    "stop_channel": "stop_channel_context",
}


def without_comments(source):
    return re.sub(r"/\*.*?\*/|//[^\n]*", " ", source, flags=re.S)


def block_body(source, start):
    """Read a brace-delimited block starting just after its opening brace."""
    depth = 1
    for token in re.finditer(r'"(?:\\.|[^"\\])*"|[{}]', source[start:]):
        if token[0] == "{":
            depth += 1
        elif token[0] == "}":
            depth -= 1
            if depth == 0:
                return source[start:start + token.start()]
    raise AssertionError("Unclosed block")


def function_bodies(source):
    return {m[1]: block_body(source, m.end()) for m in SIGNATURE.finditer(source)}


def guard_covers(body, binding, call):
    """An unused named guard lives until the end of its enclosing block."""
    for guard in re.finditer(binding, body):
        if guard[1] == "_" or guard.end() > call.start():
            continue
        scope = block_body(body + "}", guard.end())
        before_call = body[guard.end():call.start()]
        if (call.end() <= guard.end() + len(scope)
                and not re.search(rf"\b{re.escape(guard[1])}\b", before_call)):
            return True
    return False


def c_body(source, name):
    definition = re.search(rf"\b{name}\s*\([^();{{}}]*\)\s*\{{", source)
    if not definition:
        raise AssertionError(f"Missing C function {name}")
    return block_body(source, definition.end())


def rust_functions(source):
    # Array types in the parameter list can contain a semicolon.
    signature = (r"\bfn\s+(\w+)\s*(?:<[^;{}]*?>\s*)?\((?:\[[^{}\]]*\]|[^;{}\[])*?\)"
                 r"\s*(?:->\s*[^;{}]+)?\s*\{")
    for match in re.finditer(signature, source):
        yield match[1], block_body(source, match.end())


def pin_calls(source):
    # Omit the helper's prototype and definition when counting actual calls.
    return PIN_CALL.findall(re.sub(rf"\bu32\s+{PIN}\s*\(", "", source))


def pin_window(body):
    prepares = list(re.finditer(r"\bnv_rs_rmapi_prepare\s*\(", body))
    if prepares:
        release = NODE_UNLOCK.search(body, prepares[-1].end())
        if release:
            lock = NODE_MUTEX.search(body, release.end())
            if lock:
                return release.end(), lock
    raise AssertionError("Missing prepare unlock or execute lock in nv_rs_rmapi_ioctl")


def pin_call_error(source):
    body = c_body(source, "nv_rs_rmapi_ioctl")
    if len(pin_calls(source)) != 1 or len(PIN_CALL.findall(body)) != 1:
        return f"Expected exactly one call to {PIN}, in nv_rs_rmapi_ioctl"
    start, lock = pin_window(body)
    if not start <= PIN_CALL.search(body).start() < lock.start():
        return "The page pin must follow the prepare unlock and precede the execute lock"


def pin_sources(files):
    name = re.compile(rb"\b" + PIN.encode() + rb"\b")
    return [str(path.relative_to(ROOT)) for path, data in files if name.search(data)]


def cleanup_error(body):
    label = re.search(r"^\s*out\s*:", body, re.M)
    if not label:
        return "Missing out label"
    cleanup = re.split(r"\breturn\b|^\s*\w+\s*:(?!:)", body[label.end():], maxsplit=1, flags=re.M)[0]
    guard = r"\bif\s*\(\s*pp\s*\.\s*token\s*&&\s*!\s*pp\s*\.\s*taken\s*\)\s*"
    if len(re.findall(UNPIN_TOKEN, body)) != 1 or not re.search(guard + r"(?:\{\s*)?" + UNPIN_TOKEN, cleanup):
        return "Missing guarded unpin of pp.token under out"


def has_skip_condition(body):
    return any(re.search(r"\b(node|can_revoke|is_some)\b", cond)
               for cond in re.findall(r"\b(?:if|match)\s+([^{}]+)\{", body))


def check_read_order(source):
    checked, offenders = set(), []
    for name, body in function_bodies(source).items():
        if name in RM_STEP:
            continue  # The RM closure has its own locking checks.
        read = RM_READ.search(body)
        if read:
            checked.add(name)
            if not 0 <= body.find("NodeTryGuard::") < read.start():
                offenders.append(name)
    return checked, offenders


NODE_GUARDS = (
    r"\blet\s+Some\((\w+)\)\s*=\s*" + BUSY_GUARD.pattern + r"\s*;",
    r"\blet\s+(\w+)\s*=\s*(?:unsafe\s*\{\s*)?(?:crate::rmapi_node::)?RmapiNodeLockGuard::acquire\(\)\s*\}?\s*;",
)


def node_locked_functions(source):
    """Functions whose every call site runs under the node mutex: a live node guard in the caller,
    the RM closure of a teardown entry point, or a caller that is itself locked at every site."""
    functions = dict(rust_functions(source))
    rm_closures = {}
    for name, body in function_bodies(source).items():
        if name in RM_STEP:
            args = teardown_arguments(body)
            if len(args) == 4 and body.find(args[2]) >= 0:
                start = body.find(args[2])
                rm_closures[f"nv_rs_uvm_iface_{name}"] = (start, start + len(args[2]))
    locked = set()
    while True:
        added = False
        for helper in set(functions) - locked:
            sites = [(caller, site) for caller, body in functions.items() if caller != helper
                     for site in re.finditer(rf"\b{helper}\s*\(", body)]
            if not sites:
                continue
            if all(caller in locked
                   or any(guard_covers(functions[caller], guard, site) for guard in NODE_GUARDS)
                   or (caller in rm_closures and rm_closures[caller][0] <= site.start() < rm_closures[caller][1])
                   for caller, site in sites):
                locked.add(helper)
                added = True
        if not added:
            return {name: functions[name] for name in locked}


def teardown_arguments(body):
    """Split the helper arguments at commas outside nested calls, blocks and closure parameters."""
    calls = list(re.finditer(r"\brun_teardown\s*\(", body))
    if len(calls) != 1:
        return []
    args = []
    start = calls[0].end()
    stack = []
    parameters = False
    for match in re.compile(r'"(?:\\.|[^"\\])*"|[()\[\]{},|]').finditer(body, start):
        char = match[0]
        if char in ("(", "{", "["):
            stack.append({"(": ")", "{": "}", "[": "]"}[char])
        elif stack and char == stack[-1]:
            stack.pop()
        elif not stack:
            if char == "|" and (parameters or body[start:match.start()].strip() in ("", "move")):
                parameters = not parameters
            elif not parameters and char in (",", ")"):
                arg = body[start:match.start()].strip()
                if arg:
                    args.append(arg)
                if char == ")":
                    return args
                start = match.end()
    return []


def teardown_errors(name, body):
    errors = []
    for pattern, message in (
        (r"\bLockGuard\s*::\s*acquire\b", "API guard in teardown"),
        (r"\bNodeTryGuard\b", "Node try guard in teardown"),
        (r"\bdrain_pending_unpins\b", "Pending unpin drain in teardown"),
    ):
        if re.search(pattern, body):
            errors.append(message)
    if has_skip_condition(body):
        errors.append("Conditional node skip")
    args = teardown_arguments(body)
    if len(args) != 4 or not all(re.match(r"(?:move\s+)?\|[^|]*\|", arg) for arg in args[1:]):
        errors.append("Expected snapshot, RM and bridge closures in run_teardown")
        return errors
    call = re.compile(rf"\b{RM_STEP[name]}\s*\(")
    if not call.search(args[2]) or len(call.findall(body)) != len(call.findall(args[2])):
        errors.append("RM operation must be inside the RM closure")
    if len(RM_READ.findall(body)) != len(RM_READ.findall(args[2])):
        errors.append("RM access outside the RM closure")
    bridge = re.compile(rf"\.\s*{name}\s*\(")
    if not bridge.search(args[3]) or len(bridge.findall(body)) != len(bridge.findall(args[3])):
        errors.append("Bridge operation must be inside the bridge closure")
    return errors


def snapshot_error(snapshot):
    """The snapshot must hand the captured handles to the RM step, not None."""
    names = re.findall(r"\b(\w+)\s*=\s*Some\s*\(\s*\(\s*owner\s*,\s*client\s*,\s*handle\s*,\s*gpu\s*\)\s*\)",
                       snapshot)
    if len(names) != 1:
        return "Snapshot must capture Some((owner, client, handle, gpu)) once"
    name = names[0]
    if re.search(r"\breturn\b", snapshot):
        return "Return in snapshot"
    if not re.search(rf"\b{name}\s*\}}\s*$", snapshot):
        return f"Snapshot must end with {name}"
    if len(re.findall(r"\bNone\b", snapshot)) != len(re.findall(rf"\blet\s+mut\s+{name}\s*=\s*None\b", snapshot)):
        return "None outside the snapshot initializer"


def identity_error(name, rm):
    """The RM step runs only when the identity check under the node mutex is OK."""
    check = re.search(
        r"\bif\s+crate::rmapi_node::uvm_bridge_same_object\s*\(\s*owner\s*,\s*client\s*,\s*handle\s*,\s*gpu\s*\)"
        r"\s*==\s*NvStatus::OK\s*\{", rm)
    if not check:
        return "Missing identity check"
    call = re.compile(rf"\b{RM_STEP[name]}\s*\(")
    if not call.search(block_body(rm, check.end())) or len(call.findall(rm)) != 1:
        return "RM operation outside the identity check"


def pin_status_error(body):
    if not re.search(rf"\bpp\s*\.\s*status\s*=\s*{PIN}\s*\(", body):
        return "The pin result must go to pp.status"


def lockdep_guard_error(body):
    guarded = (r"#\s*if(?:def\s+lockdep_assert_not_held|\s+defined\s*\(?\s*lockdep_assert_not_held\b)[^\n]*\n"
               r"\s*lockdep_assert_not_held\s*\(\s*&nv_rs_rmapi_lock\s*\)\s*;\s*#\s*endif")
    if not re.search(guarded, body):
        return "lockdep_assert_not_held must be guarded by its own macro"


def teardown_impl(source):
    definition = re.search(r"\bimpl\s+(?:\w+\s*::\s*)*TeardownLocks\s+for\s+(\w+)\s*\{", source)
    if definition:
        return definition[1], block_body(source, definition.end())


def blocking_lock_errors(source):
    implementation = teardown_impl(source)
    if not implementation:
        return ["Missing TeardownLocks implementation"]
    lock_type, impl = implementation
    node = dict(rust_functions(impl)).get("node_lock", "")
    errors = []
    if not re.search(r"\bnv_rs_rmapi_node_lock\s*\(", node):
        errors.append("Missing blocking node acquisition")
    if re.search(r"\bdrain_pending_unpins\s*\(", node):
        errors.append("Pending unpin drain in node_lock")

    use = re.compile(rf"\b{lock_type}\b|\b(?:node_lock|run_teardown)\s*\(")
    allowed = {f"nv_rs_uvm_iface_{name}" for name in RM_STEP}
    for name, body in rust_functions(source):
        if name in allowed:
            if not re.search(rf"\b{lock_type}\b", body):
                errors.append(f"Missing blocking teardown lock in {name}")
        elif use.search(body):
            errors.append(f"Blocking teardown lock used in {name}")
    return errors


class TestNodeLockOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = without_comments(SOURCE.read_text(encoding="utf-8"))
        cls.bodies = function_bodies(cls.source)
        cls.rmapi = without_comments(RMAPI_C.read_text(encoding="utf-8"))

    def test_modeset_irq_dispatch_does_not_block_on_rm_api(self):
        kernel = ROOT / "src/nvidia/kernel"
        functions = {}
        for path in ("ga10x_events.rs", "modeset_ffi.rs"):
            functions.update(rust_functions(without_comments((kernel / path).read_text(encoding="utf-8"))))
        reached = set()
        pending = ["ga10x_thread"]
        while pending:
            name = pending.pop()
            if name in reached:
                continue
            reached.add(name)
            body = functions[name]
            blocking = re.search(r"\b(?:LockGuard::acquire|nv_rs_rm_api_lock)\s*\(", body)
            self.assertIsNone(blocking, f"IRQ-thread modeset dispatch must not block on rm_api ({name})")
            pending.extend(call for call in re.findall(r"\b(\w+)\s*\(", body) if call in functions)
        self.assertIn("dispatch_modeset_pending", reached)

    def test_modeset_stop_clears_pending_masks_after_irq_close(self):
        path = ROOT / "src/nvidia/kernel/ga10x_events.rs"
        source = without_comments(path.read_text(encoding="utf-8"))
        stop = dict(rust_functions(source))["stop"]
        # The close may sit in an `if hardware_live` choice with nv_rs_irq_close_lost (upstream #777).
        close = re.search(r"\bnv_rs_irq_close\(irq\)", stop)
        self.assertIsNotNone(close, "stop() must close the IRQ")
        closed = re.search(r"\bif\s+closed\s*\{", stop[close.end():])
        self.assertIsNotNone(closed, "stop() must check that IRQ teardown succeeded")
        cleanup = block_body(stop, close.end() + closed.end())
        masks = ("vblank_pending", "hotplug_plug_pending", "hotplug_unplug_pending")
        missing = [mask for mask in masks if not re.search(
            rf"\be\.{mask}\s*\.store\(\s*0\s*,\s*Ordering::\w+\s*\)\s*;", cleanup
        )]
        self.assertFalse(missing, "stop() must clear after successful nv_rs_irq_close: " + ", ".join(missing))

    def test_bridge_rpc_holds_node_mutex(self):
        paths = {"set_page_directory": RM_STEP["unset_page_directory"], **RM_STEP}
        covered = 0
        for name, operation in paths.items():
            with self.subTest(path=name):
                body = self.bodies[name]
                call = re.compile(rf"\b{operation}\s*\(")
                calls = list(call.finditer(body))
                covered += len(calls)
                self.assertTrue(calls, f"Missing {operation} in {name}")
                if name == "set_page_directory":
                    binding = r"\blet\s+Some\((\w+)\)\s*=\s*" + BUSY_GUARD.pattern + r"\s*;"
                    for site in calls:
                        self.assertTrue(guard_covers(body, binding, site),
                                        f"{name} calls {operation} without a live node guard")
                else:
                    args = teardown_arguments(body)
                    self.assertTrue(len(args) == 4 and len(call.findall(args[2])) == len(calls),
                                    f"{name} must call {operation} in the node-locked RM closure")
        operation = re.compile(r"\b(?:" + "|".join(RM_STEP.values()) + r")\s*\(")
        # Helpers that make the RM call for callers holding the node mutex at every call site.
        locked = node_locked_functions(self.source)
        covered += sum(len(operation.findall(body)) for name, body in locked.items() if name not in self.bodies)
        self.assertEqual(covered, len(operation.findall(self.source)), "Unchecked bridge call site")

    def test_unguarded_helper_call_is_detected(self):
        helper = "set_duplicated_page_directory"
        self.assertIn(helper, node_locked_functions(self.source))
        body = self.bodies["set_page_directory"]
        statement = r"let\s+Some\(\w+\)\s*=\s*NodeTryGuard::acquire\(\)\s*else\s*\{[^{}]*\};"
        mutated, count = re.subn(statement, "", body, count=1)
        self.assertEqual(count, 1)
        self.assertNotIn(helper, node_locked_functions(self.source.replace(body, mutated, 1)))

    def test_access_bits_buffer_holds_node_mutex(self):
        source = without_comments((ROOT / "src/nvidia/kernel/gsp_bringup.rs").read_text(encoding="utf-8"))
        names = {"access_bits_buf_alloc", "access_bits_buf_free_for_session", "access_bits_buf_dump"}
        checked = set()
        for name, body in rust_functions(source):
            if name not in names:
                continue
            # The free sends its RPC through `session.free_access_bits(.., send_access_bits_free)`.
            call = re.search(r"\bengine\s*\.\s*rm_\w+\s*\("
                             r"|\bsession\s*\.\s*free_access_bits\s*\([^()]*\bsend_access_bits_free\s*\)", body)
            if call:
                checked.add(name)
                binding = r"\blet\s+(\w+)\s*=\s*NodeLockGuard::acquire\(\)\s*;"
                self.assertTrue(guard_covers(body, binding, call),
                                f"{name} needs a live node guard at its first engine RM call")
        self.assertEqual(checked, names)

    def test_release_holds_node_mutex(self):
        body = c_body(self.rmapi, "nv_rs_rmapi_release")
        events = re.findall(
            r"\b(?:(mutex_lock|mutex_unlock)\s*\(\s*&nv_rs_rmapi_lock\s*\)"
            r"|nv_rs_rmapi_lock_(acquire)\s*\(\s*\))"
            r"|\bnv_rs_rmapi_(close|gpu_release)\s*\(",
            body,
        )
        self.assertEqual(
            [("mutex_lock" if acq else lock) or call for lock, acq, call in events],
            ["mutex_lock", "close", "gpu_release", "mutex_unlock"],
        )

    def test_a_guard_before_rm_read(self):
        checked, offenders = check_read_order(self.source)
        required = set(SETUP) | {
            "dup_memory", "retain_channel", "get_external_alloc_ptes",
            "get_external_alloc_phys_addrs",
        }
        self.assertFalse(required - checked, f"Missing RM reads in {sorted(required - checked)}")
        self.assertFalse(offenders, f"RM read before node guard in {', '.join(offenders)}")

    def test_b_setup_retries_before_mutation(self):
        offenders = []
        for name, mutation in SETUP.items():
            body = self.bodies.get(name, "")
            guard = BUSY_GUARD.search(body)
            if not guard or guard.end() > body.find(mutation):
                offenders.append(name)
        self.assertFalse(offenders, f"Missing retry guard before mutation in {', '.join(offenders)}")

    def test_c_teardown_reaches_bridge(self):
        offenders = []
        for name in RM_STEP:
            body = self.bodies.get(name, "")
            early_return = re.search(r"NodeTryGuard::\w+\([^()]*\)\s*else\s*\{\s*return\b", body)
            if "BUSY_RETRY" in body or early_return or not re.search(rf"\.\s*{name}\s*\(", body):
                offenders.append(name)
        self.assertFalse(offenders, f"Teardown can skip bridge in {', '.join(offenders)}")

    def test_d_no_blocking_locks(self):
        blocking = re.compile(r"\bnv_rs_rmapi_(?:node_)?lock\s*\(|\bRmapiNodeLockGuard\b")
        offenders = [name for name, body in self.bodies.items() if blocking.search(body)]
        self.assertFalse(offenders, f"Blocking lock in {', '.join(offenders)}")

    def test_e_removing_dup_memory_guard_is_detected(self):
        self.assertIn("dup_memory", self.bodies)
        body = self.bodies["dup_memory"]
        statement = r"let\s+Some\(\w+\)\s*=\s*NodeTryGuard::acquire\(\)\s*else\s*\{[^{}]*\};"
        mutated, count = re.subn(statement, "", body, count=1)
        self.assertEqual(count, 1)
        _, offenders = check_read_order(self.source.replace(body, mutated, 1))
        self.assertIn("dup_memory", offenders)

    def test_ioctl_pins_before_first_node_lock(self):
        self.assertIsNone(pin_call_error(self.rmapi))
        exempt = ROOT / "tests/vm/edu_adapter_test.c"
        for directory in (ROOT / "kernel-open", ROOT / "tests"):
            for path in directory.rglob("*"):
                if path.suffix in (".c", ".h") and path not in (RMAPI_C, exempt):
                    source = path.read_text(encoding="utf-8", errors="replace")
                    if PIN in source:
                        self.assertFalse(pin_calls(without_comments(source)), str(path.relative_to(ROOT)))

    def test_pin_helper_checks_node_lock(self):
        body = c_body(self.rmapi, PIN)
        self.assertRegex(body, r"\blockdep_assert_not_held\s*\(\s*&nv_rs_rmapi_lock\s*\)")

    def test_no_pin_entry_in_src(self):
        offenders = pin_sources((p, p.read_bytes()) for p in (ROOT / "src").rglob("*") if p.is_file())
        self.assertFalse(offenders, f"Page pin entry under src: {', '.join(offenders)}")

    def test_ioctl_unpins_unclaimed_token_at_exit(self):
        self.assertIsNone(cleanup_error(c_body(self.rmapi, "nv_rs_rmapi_ioctl")))

    def test_moving_pin_after_mutex_is_detected(self):
        self.assertIsNone(pin_call_error(self.rmapi))
        body = c_body(self.rmapi, "nv_rs_rmapi_ioctl")
        call = re.search(rf"\b{PIN}\s*\([^;]*?\);", body)
        self.assertIsNotNone(call, "Missing ioctl pre-pin")
        moved = body[:call.start()] + "0;" + body[call.end():]
        _, lock = pin_window(moved)
        start = moved.index("{", lock.end()) + 1
        end = start + len(block_body(moved, start)) + 1
        mutated = moved[:end] + "\n" + call[0] + moved[end:]
        self.assertIn("precede the execute lock", pin_call_error(self.rmapi.replace(body, mutated, 1)) or "")

    def test_reintroducing_pin_extern_is_detected(self):
        path = ROOT / "src/nvidia/kernel/rmapi_memory.rs"
        memory = path.read_bytes()
        self.assertEqual(pin_sources([(path, memory)]), [])
        mutated = memory + f'\nunsafe extern "C" {{ fn {PIN}(); }}\n'.encode()
        self.assertEqual(pin_sources([(path, mutated)]), [str(path.relative_to(ROOT))])

    def test_removing_exit_unpin_is_detected(self):
        body = c_body(self.rmapi, "nv_rs_rmapi_ioctl")
        self.assertIsNone(cleanup_error(body))
        mutated, count = re.subn(UNPIN_TOKEN, ";", body)
        self.assertEqual(count, 1)
        self.assertEqual(cleanup_error(mutated), "Missing guarded unpin of pp.token under out")

    def test_s2_teardown_uses_rm_and_bridge_closures(self):
        for name in RM_STEP:
            with self.subTest(name=name):
                self.assertEqual(teardown_errors(name, self.bodies[name]), [])

    def test_s2_blocking_lock_is_private_to_teardown(self):
        self.assertEqual(blocking_lock_errors(self.source), [])

    def test_s2_snapshot_returns_handles(self):
        for name in RM_STEP:
            with self.subTest(name=name):
                args = teardown_arguments(self.bodies[name])
                self.assertEqual(len(args), 4)
                self.assertIsNone(snapshot_error(args[1]))

    def test_s2_rm_step_needs_identity_ok(self):
        for name in RM_STEP:
            with self.subTest(name=name):
                args = teardown_arguments(self.bodies[name])
                self.assertEqual(len(args), 4)
                self.assertIsNone(identity_error(name, args[2]))

    def test_ioctl_keeps_pin_status(self):
        self.assertIsNone(pin_status_error(c_body(self.rmapi, "nv_rs_rmapi_ioctl")))

    def test_pin_helper_assert_builds_without_macro(self):
        self.assertIsNone(lockdep_guard_error(c_body(self.rmapi, PIN)))

    def test_s2_teardown_helper_splits_locks(self):
        dispatch = without_comments(DISPATCH.read_text(encoding="utf-8"))
        helper = dict(rust_functions(dispatch)).get("run_teardown", "")
        self.assertRegex(helper, r"\bl\.node_lock\(\);\s*rm\(handles\);\s*l\.node_unlock\(\);")
        self.assertNotRegex(helper, r"\bnode_try_lock\b")
        operations = re.findall(r"\b(api_lock|api_unlock|node_lock|node_unlock)\s*\(", helper)
        self.assertEqual(operations, ["api_lock", "api_unlock", "node_lock", "node_unlock",
                                      "api_lock", "api_unlock"])

    def test_s2_conditional_stop_is_detected(self):
        name = "stop_channel"
        body = self.bodies[name]
        self.assertEqual(teardown_errors(name, body), [])
        rm = teardown_arguments(body)[2]
        # Keep the original closure parameters and put its whole operation under the guard.
        params = re.match(r"(?:move\s+)?\|[^|]*\|", rm)
        guarded = rm[:params.end()] + " { let node = Some(()); if node.is_some() { " + rm[params.end():] + " } }"
        self.assertEqual(teardown_errors(name, body.replace(rm, guarded, 1)), ["Conditional node skip"])

    def test_s2_acquiring_api_in_stop_is_detected(self):
        name = "stop_channel"
        body = self.bodies[name]
        self.assertEqual(teardown_errors(name, body), [])
        mutated = "let _guard = unsafe { LockGuard::acquire() };\n" + body
        self.assertEqual(teardown_errors(name, mutated), ["API guard in teardown"])

    def test_s2_draining_unpins_in_node_lock_is_detected(self):
        self.assertEqual(blocking_lock_errors(self.source), [])
        _, impl = teardown_impl(self.source)
        node = dict(rust_functions(impl))["node_lock"]
        mutated = impl.replace(node, node + "\nunsafe { drain_pending_unpins() };", 1)
        self.assertEqual(blocking_lock_errors(self.source.replace(impl, mutated, 1)),
                         ["Pending unpin drain in node_lock"])

    def test_s2_blocking_lock_in_dup_memory_is_detected(self):
        self.assertEqual(blocking_lock_errors(self.source), [])
        lock_type, _ = teardown_impl(self.source)
        body = self.bodies["dup_memory"]
        mutated = f"{lock_type}.node_lock();\n" + body
        self.assertEqual(blocking_lock_errors(self.source.replace(body, mutated, 1)),
                         ["Blocking teardown lock used in nv_rs_uvm_iface_dup_memory"])

    def test_gsprace_rm_ioctl_holds_node_mutex_during_dispatch(self):
        body = c_body(self.rmapi, "nv_rs_rmapi_ioctl")
        _, lock = pin_window(body)
        execute = re.search(r"\bnv_rs_rmapi_execute\s*\(", body)
        release = NODE_UNLOCK.search(body, lock.end())
        self.assertTrue(
            lock.end() < execute.start() < release.start(),
            "RM dispatch must use the same node mutex as the bridge RPCs",
        )

    def test_isrlock_pending_query_uses_atomic_device_snapshot(self):
        body = self.bodies["has_pending_non_replayable_faults"]
        self.assertNotRegex(
            body,
            r"\b(?:LockGuard|NodeTryGuard|iface_mut)\b",
            "Pending-fault query must not lock or borrow the registry in IRQ context",
        )
        self.assertIn("FAULT_DEVICE_HANDLES.contains(device)", body)
        for name in ("device_create", "device_destroy", "session_destroy"):
            self.assertIn(
                "FAULT_DEVICE_HANDLES.refresh(",
                self.bodies[name],
                f"{name} must publish the device table change",
            )

    def test_nativepramin_bridge_calls_hold_node_mutex(self):
        rmapi = without_comments((ROOT / "src/nvidia/kernel/rmapi_node.rs").read_text(encoding="utf-8"))
        helper = re.compile(r"uvm_hw_\w+|(?:setup|teardown)_p2p_mailbox_pair|with_uvm_backing")
        engine = re.compile(r"\bLIVE_ENGINES\b")
        node_guard = re.compile(r"\blet\s+_\w+\s*=\s*RmapiNodeLockGuard::acquire\(\)\s*;")
        helpers, missing = set(), set()
        for name, body in rust_functions(rmapi):
            use = engine.search(body)
            if not use or not (helper.fullmatch(name) or name in CALLER_HOLDS_NODE):
                continue
            helpers.add(name)
            lock = node_guard.search(body)
            if name in CALLER_HOLDS_NODE:
                if lock:
                    missing.add(f"{name} (second acquisition)")
            elif not lock or lock.end() > use.start():
                missing.add(name)
        self.assertGreater(len(helpers), 8, "Missing engine helpers")
        self.assertFalse(missing, f"Engine access without the node mutex: {', '.join(sorted(missing))}")
        try_guard = r"\blet\s+Some\((\w+)\)\s*=\s*" + BUSY_GUARD.pattern + r"\s*;"
        caller_holds = re.compile(r"\b(?:" + "|".join(CALLER_HOLDS_NODE) + r")\s*\(")
        checked, held = 0, set()
        for name, body in rust_functions(self.source):
            self.assertNotRegex(body, r"\bNativeEngineLocks\b", f"{name}: the bridge holds rm_api only")
            for call in NATIVE_CALL.finditer(body):
                checked += 1
                if guard_covers(body, try_guard, call):
                    missing.add(f"{name}: {call[0]}")
            for call in caller_holds.finditer(body):
                held.add(name)
                if not guard_covers(body, try_guard, call):
                    missing.add(f"{name}: {call[0]} without the node try guard")
        self.assertGreater(checked, 0, "Missing native engine call sites")
        self.assertEqual(
            held,
            {"nv_rs_uvm_iface_bind_channel_resources", "nv_rs_uvm_iface_set_page_directory"},
        )
        self.assertFalse(missing, f"Node mutex taken twice: {', '.join(sorted(missing))}")

    def test_x3_rm_ioctl_keeps_user_access_outside_node_mutex(self):
        body = c_body(self.rmapi, "nv_rs_rmapi_ioctl")
        user_access = re.compile(
            rf"\b(?:copy_(?:from|to)_user|mmap_\w+_lock\w*|vm_mmap|"
            rf"(?:nv_rs_)?(?:get|pin)_user_pages\w*|{PIN})\s*\("
        )
        for lock in NODE_MUTEX.finditer(body):
            release = NODE_UNLOCK.search(body, lock.end())
            self.assertIsNotNone(release, "Missing node mutex release")
            self.assertIsNone(
                user_access.search(body, lock.end(), release.start()),
                "User memory access may take mmap_lock under the node mutex",
            )


if __name__ == "__main__":
    unittest.main()
