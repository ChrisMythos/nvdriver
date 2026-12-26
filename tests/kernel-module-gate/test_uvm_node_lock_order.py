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
        masks = ("hotplug_plug_pending", "hotplug_unplug_pending")
        missing = [mask for mask in masks if not re.search(
            rf"\be\.{mask}\s*\.store\(\s*0\s*,\s*Ordering::\w+\s*\)\s*;", cleanup
        )]
        if not re.search(
            r"\bfor\s+(\w+)\s+in\s+(?:&?\s*e\.vblank_pending_seq|e\.vblank_pending_seq\.iter\(\s*\))\s*\{\s*\1\s*\.store\(\s*0\s*,\s*Ordering::\w+\s*\)\s*;\s*\}",
            cleanup,
        ):
            missing.append("vblank_pending_seq")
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

    def test_every_wait_for_the_node_and_uvm_mutexes_is_counted(self):
        # nv_rs_rmapi_lock_is_contended() ends the spin for a GSP-RM reply after 50 us, and nv_rs_lock_yield() lets a
        # waiter go first; both see only the waits of nv_rs_lock_counted() and nv_rs_lock_try_bounded()
        uvm = without_comments((ROOT / "kernel-open/nvidia/uvm_node.c").read_text(encoding="utf-8"))
        for source, lock, waits in ((self.rmapi, "nv_rs_rmapi_lock", 2), (uvm, "nv_rs_uvm_lock", 1)):
            self.assertNotRegex(source, rf"\bmutex_lock\w*\s*\(\s*&{lock}\s*\)")
            counted = re.findall(rf"\bnv_rs_lock_counted\s*\(\s*&{lock}\s*,\s*&{lock}_waiters\s*,", source)
            self.assertEqual(len(counted), waits)

    def test_no_wait_for_the_uvm_mutex_holds_up_rm_calls(self):
        # A pass of a migrate holds nv_rs_uvm_lock for more than 1 ms. All RM calls would wait for it behind a caller
        # that waits with the node mutex, so callers that need both take them with nv_rs_uvm_lock_with_rm(). This sees
        # what a function takes itself. nv_rs_uvm_vid_area_ending() and nv_rs_uvm_retire_pci_dma() wait too, with the
        # node mutex of their callers, but only when a GPU ends or is removed.
        uvm = without_comments((ROOT / "kernel-open/nvidia/uvm_node.c").read_text(encoding="utf-8"))
        step = re.compile(r"\b(?:(nv_rs_rmapi_node_(?:try)?lock\w*|nv_rs_uvm_rm_lock|nv_rs_uvm_lock_with_rm)"
                          r"|(nv_rs_rmapi_node_unlock)|nv_rs_uvm_lock_(?:acquire\w*|wait))\s*\(")
        waits_with_node = set()
        for function in re.finditer(r"^\w[\w *]*?\b(\w+)\s*\([^(){};]*\)\s*\{", uvm, re.M):
            node = False
            for op in step.finditer(block_body(uvm, function.end())):
                if op[1] or op[2]:
                    node = bool(op[1])
                elif node:
                    waits_with_node.add(function[1])
        self.assertEqual(waits_with_node, {
            "nv_rs_uvm_lock_with_rm",  # its last step, after the node mutex stayed busy
            "nv_rs_uvm_ioctl_lock",  # mmap_lock comes between the two, and only if a thread writes it
            "nv_rs_uvm_node_exit",  # module exit
        })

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

    def test_uvm_ioctl_next_pass_drops_uvm_lock_before_rm_lock(self):
        uvm_c = without_comments((ROOT / "kernel-open/nvidia/uvm_node.c").read_text(encoding="utf-8"))
        body = c_body(uvm_c, "nv_rs_uvm_ioctl")
        self.assertNotRegex(
            body,
            r"\bnv_rs_rmapi_node_lock\s*\(",
            "nv_rs_uvm_ioctl must use nv_rs_rmapi_node_lock_interruptible()",
        )
        esc = re.search(
            r"\bif\s*\(\s*rc\s*==\s*2\s*\|\|\s*\(\s*rc\s*==\s*1\s*&&\s*!\s*need_rm_lock\s*\)\s*\)\s*\{", body)
        self.assertIsNotNone(esc, "Missing next-pass block in nv_rs_uvm_ioctl")

        def lock_ops(text):
            ops = re.findall(
                r"\b(mutex_(?:try|un)lock\s*\(\s*&nv_rs_uvm_lock\s*\)|nv_rs_uvm_lock_(?:acquire\w*|wait|with_rm)\s*\("
                r"|nv_rs_uvm_ioctl_lock\s*\(\s*locked_mm\s*,\s*need_rm_lock\s*,"
                r"|nv_rs_lock_yield\s*\(\s*&nv_rs_uvm_lock\s*,"
                r"|mmap_read_(?:lock|trylock|unlock)\s*\(\s*\w+\s*\)"
                r"|if\s*\(\s*(?:need_rm_lock|rm)\s*\)\s*nv_rs_rmapi_node_unlock\s*\(\s*\)"
                r"|nv_rs_rmapi_node_(?:unlock|(?:try)?lock\w*)\s*\(\s*\)|nv_rs_uvm_rm_lock\s*\("
                r"|need_rm_lock\s*=\s*rc\s*==\s*1|goto\s+next_pass)",
                text,
            )
            return [re.sub(r"\s+", "", op) for op in ops]

        # All locks go before the next pass takes them again, and a call that waits for the UVM lock goes first.
        self.assertEqual(
            lock_ops(block_body(body, esc.end())),
            [
                "mutex_unlock(&nv_rs_uvm_lock)",
                "mmap_read_unlock(locked_mm)",
                "if(need_rm_lock)nv_rs_rmapi_node_unlock()",
                "nv_rs_lock_yield(&nv_rs_uvm_lock,",
                "need_rm_lock=rc==1",
                "gotonext_pass",
            ],
        )
        self.assertEqual(
            lock_ops(body[body.index("next_pass:"):esc.start()]),
            ["nv_rs_uvm_ioctl_lock(locked_mm,need_rm_lock,"],
        )
        # mmap_lock is only tried under the UVM lock. The wait for it comes after the UVM lock is given back.
        self.assertEqual(
            lock_ops(c_body(uvm_c, "nv_rs_uvm_ioctl_lock")),
            [
                "nv_rs_uvm_lock_with_rm(",
                "nv_rs_uvm_lock_wait(",
                "mmap_read_trylock(mm)",
                "mutex_unlock(&nv_rs_uvm_lock)",
                "mmap_read_lock(mm)",
                "nv_rs_uvm_lock_wait(",
                "mmap_read_unlock(mm)",
                "if(rm)nv_rs_rmapi_node_unlock()",
            ],
        )
        # The RM lock is only tried under the UVM lock too, for a bounded time (test_uvm_lock_with_rm.py runs this).
        self.assertEqual(
            lock_ops(c_body(uvm_c, "nv_rs_uvm_lock_with_rm")),
            [
                "nv_rs_uvm_rm_lock(",
                "mutex_trylock(&nv_rs_uvm_lock)",
                "nv_rs_rmapi_node_unlock()",
                "nv_rs_uvm_lock_wait(",
                "nv_rs_rmapi_node_trylock_bounded()",
                "mutex_unlock(&nv_rs_uvm_lock)",
                "nv_rs_uvm_rm_lock(",
                "nv_rs_uvm_lock_acquire_state(",
                "nv_rs_rmapi_node_unlock()",
            ],
        )
        # Runtime diagnostic pr_info_ratelimited must run strictly after unlocking both locks.
        last_uvm_unlock = list(re.finditer(r"\bmutex_unlock\s*\(\s*&nv_rs_uvm_lock\s*\)", body))[-1]
        last_rm_unlock = list(re.finditer(r"\bnv_rs_rmapi_node_unlock\s*\(\s*\)", body))[-1]
        for log_call in re.finditer(r"\bpr_info_ratelimited\s*\(", body):
            self.assertGreater(log_call.start(), last_uvm_unlock.end())
            self.assertGreater(log_call.start(), last_rm_unlock.end())

    def test_uvm_cmd_needs_rm_lock_guards_rm_and_two_phase_opcodes(self):
        uvm_c = without_comments((ROOT / "kernel-open/nvidia/uvm_node.c").read_text(encoding="utf-8"))
        fn = c_body(uvm_c, "nv_rs_uvm_cmd_needs_rm_lock")
        # RM/GPU/page-table opcodes must never appear in the unconditional return-false list.
        false_block = fn.split("return false;", 1)[0]
        for rm_op in (
            "0x19", "0x1a", "0x1b", "0x1c", "0x1d", "0x1e",
            "0x21", "0x25", "0x26", "0x2e", "0x35", "0x41",
            "0x44", "0x4e", "0x52", "0x53", "0x54", "0x55",
        ):
            self.assertNotRegex(
                false_block,
                rf"\bcase\s+{rm_op}\b",
                f"RM/GPU opcode {rm_op} must require nv_rs_rmapi_node_lock",
            )
        # Conditional opcodes must inspect their payload.
        self.assertRegex(fn, r"(?s)\bcase\s+0x50\s*:.*?flags\s*==\s*1", "UVM_DISCARD flags==1 must hold RM lock")
        self.assertRegex(
            fn,
            r"(?s)\bcase\s+NV_RS_UVM_MIGRATE\s*:\s*return[^;]*uvm_managed\s*<\s*3\s*&&\s*nv_rs_uvm_migrate_is_cpu\(",
            "UVM_MIGRATE to the CPU with uvm_managed < 3 must hold RM lock",
        )
        # Otherwise it starts without it: 1 when a pass needs it, 2 when the next one goes on without it.
        funcs = dict(rust_functions(without_comments(
            (ROOT / "src/nvidia/kernel/uvm_node.rs").read_text(encoding="utf-8"))))
        self.assertRegex(
            funcs["managed_prefetch_gpu"],
            r"self\.next_pass\s*=\s*if\s+st\s*==\s*status::MORE_PROCESSING_REQUIRED\s*\{\s*2\s*\}\s*else\s*\{"
            r"\s*i32::from\(st\s*!=\s*status::OK\s*&&\s*!rmapi_lock_held\(\)\)",
        )
        self.assertRegex(
            funcs["nv_rs_uvm_file_ioctl"], r"if\s+backend\.next_pass\s*!=\s*0\s*\{\s*backend\.next_pass\s*\}")
        # r620_gpu() reads the GPU's state, which goes under the RM lock: a pass without that lock returns before it.
        without_rm, needs_rm = funcs["managed_unmap_gpu"].split("self.migrate = None;")
        self.assertRegex(without_rm, r"if\s+!rmapi_lock_held\(\)\s*\{\s*self\.next_pass\s*=\s*1;\s*return\b")
        self.assertIn("r620_gpu(", needs_rm)
        for body in (without_rm, funcs["moves_to_cpu_without_rm"], funcs["managed_populate_cpu"]):
            self.assertNotIn("r620_gpu(", body)
        # Two-phase opcodes in C must match KernelFile::try_ioctl_without_rm in Rust.
        va_space = (ROOT / "src/nvidia/src/uvm/va_space.rs").read_text(encoding="utf-8")
        try_fn = dict(rust_functions(without_comments(va_space))).get("try_ioctl_without_rm", "")
        for sym in ("UVM_FREE", "UVM_UNMAP_EXTERNAL", "UVM_SET_RANGE_GROUP"):
            self.assertIn(sym, try_fn, f"Missing two-phase handler for {sym}")

    def test_release_drops_node_mutex_before_alloc_put(self):
        body = c_body(self.rmapi, "nv_rs_rmapi_release")
        unlock = NODE_UNLOCK.search(body)
        put = re.search(r"\bnv_rs_rmapi_alloc_put\s*\(", body)
        self.assertIsNotNone(unlock)
        self.assertIsNotNone(put)
        self.assertGreater(
            put.start(),
            unlock.end(),
            "nv_rs_rmapi_alloc_put must run after unlocking nv_rs_rmapi_lock",
        )

    def test_drain_deferred_tlb_fast_path_checks_atomics_before_managed_write(self):
        uvm_rs = without_comments((ROOT / "src/nvidia/kernel/uvm_node.rs").read_text(encoding="utf-8"))
        funcs = dict(rust_functions(uvm_rs))
        drain = funcs["drain_deferred_tlb_and_frees"]
        write_lock = drain.index("ManagedWrite::lock()")
        self.assertLess(drain.index("TLB_FLUSH_PENDING.load("), write_lock)
        self.assertLess(drain.index("TRACKED_TLB_FLUSH_PENDING.load("), write_lock)
        free_slot = funcs["free_managed_range_slot"]
        self.assertLess(
            free_slot.index("slot.pending_free = true;"),
            free_slot.index("TLB_FLUSH_PENDING.store(true"),
            "slot.pending_free must be stored before releasing TLB_FLUSH_PENDING",
        )
        helper = funcs["drain_deferred_tlb_or_escalate"]
        self.assertRegex(
            helper,
            r"(?s)drain_deferred_tlb_and_frees\s*\(\s*rm_lock_held\s*\)\s*;.*?"
            r"!rm_lock_held\s*&&\s*\(?\s*TLB_FLUSH_PENDING\.load\(",
            "drain_deferred_tlb_or_escalate must check TLB_FLUSH_PENDING after trylock drain",
        )
        file_ioctl = funcs["nv_rs_uvm_file_ioctl"]
        self.assertRegex(
            file_ioctl,
            r"(?s)if\s+drain_deferred_tlb_or_escalate\s*\(\s*rm_lock_held\s*\)\s*\{\s*return\s+1\s*;\s*\}.*?try_ioctl_without_rm",
            "nv_rs_uvm_file_ioctl must escalate (return 1) before try_ioctl_without_rm when TLB_FLUSH_PENDING remains set",
        )

    def test_kms_close_device_locked_open_lock_balance(self):
        modeset_path = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"
        raw = modeset_path.read_text(encoding="utf-8")
        src = without_comments(raw)

        def open_lock_errors(text):
            errs = []
            locked_body = c_body(text, "kms_close_device_locked")
            if re.search(r"\bmutex_(?:lock|unlock)\s*\(\s*&nv_rs_kms_open_lock\s*\)", locked_body):
                errs.append("kms_close_device_locked must not lock or unlock nv_rs_kms_open_lock")
            if not re.search(
                r"#\s*ifdef\s+lockdep_assert_held\s*\n\s*lockdep_assert_held\s*\(\s*&nv_rs_kms_open_lock\s*\)\s*;\s*\n\s*#\s*endif",
                locked_body,
            ):
                errs.append("kms_close_device_locked must assert lockdep_assert_held(&nv_rs_kms_open_lock)")
            return errs

        self.assertEqual(open_lock_errors(src), [])

        # Every caller of kms_close_device_locked() must hold nv_rs_kms_open_lock across
        # the call and unlock it on return.
        call_sites = list(re.finditer(r"\bkms_close_device_locked\s*\(", src))
        # Prototype + definition + callers (kms_open_device error path, kms_close_device).
        self.assertEqual(
            len(call_sites),
            4,
            "Unexpected caller of kms_close_device_locked(); audit its nv_rs_kms_open_lock balance",
        )

        close_body = c_body(src, "kms_close_device")
        close_events = re.findall(
            r"\b(mutex_lock|mutex_unlock)\s*\(\s*&nv_rs_kms_open_lock\s*\)"
            r"|\b(kms_close_device_locked)\s*\(",
            close_body,
        )
        self.assertEqual(
            [a or b for a, b in close_events],
            ["mutex_lock", "kms_close_device_locked", "mutex_unlock"],
        )

        open_body = c_body(src, "kms_open_device")
        self.assertRegex(
            open_body,
            r"\bkms_close_device_locked\s*\(\s*dev\s*\)\s*;\s*mutex_unlock\s*\(\s*&nv_rs_kms_open_lock\s*\)\s*;",
        )

        # Negative check: reintroducing a stray unlock inside kms_close_device_locked fails.
        locked_body = c_body(src, "kms_close_device_locked")
        mutated = src.replace(
            locked_body,
            locked_body + "\nmutex_unlock(&nv_rs_kms_open_lock);\n",
            1,
        )
        self.assertIn(
            "kms_close_device_locked must not lock or unlock nv_rs_kms_open_lock",
            open_lock_errors(mutated),
        )

    def test_uvm_mmap_ffi_pgprot_and_vma_ops_hardening(self):
        uvm_c = without_comments((ROOT / "kernel-open/nvidia/uvm_node.c").read_text(encoding="utf-8"))
        uvm_rs = without_comments((ROOT / "src/nvidia/kernel/uvm_node.rs").read_text(encoding="utf-8"))

        # 1. C/Rust FFI ABI match for nv_rs_uvm_file_mmap tracked_out: u8 * <-> *mut u8.
        self.assertRegex(
            uvm_c,
            r"\bextern\s+int\s+nv_rs_uvm_file_mmap\s*\([^;]*\bu8\s*\*\s*tracked_out\s*\)\s*;",
            "uvm_node.c must declare nv_rs_uvm_file_mmap(..., u8 *tracked_out)",
        )
        self.assertRegex(
            uvm_rs,
            r"\bfn\s+nv_rs_uvm_file_mmap\s*\([^{]*\btracked_out\s*:\s*\*mut\s+u8\b",
            "uvm_node.rs must define nv_rs_uvm_file_mmap(..., tracked_out: *mut u8)",
        )

        # 2. Fault / page-insert helpers must never inject _PAGE_DIRTY into vma->vm_page_prot
        #    (CET hazard on mprotect(PROT_READ)) and must synchronize pure vm_get_page_prot(vma->vm_flags)
        #    updates through nv_rs_uvm_vma_prot_read_lock() (matching stock uvm_va_block_map rwsem).
        prot_helper = c_body(uvm_c, "nv_rs_uvm_vma_prot_read_lock")
        self.assertNotRegex(prot_helper, r"_PAGE_DIRTY", "must never store _PAGE_DIRTY in vm_page_prot")
        self.assertRegex(
            prot_helper,
            r"(?s)vm_get_page_prot\s*\(\s*vma->vm_flags\s*\).*down_read\s*\(\s*lock\s*\).*"
            r"up_read\s*\(\s*lock\s*\).*down_write\s*\(\s*lock\s*\).*"
            r"vma->vm_page_prot\s*=\s*target_prot\s*;.*downgrade_write\s*\(\s*lock\s*\)",
            "nv_rs_uvm_vma_prot_read_lock must serialize vm_page_prot updates under down_write/downgrade_write",
        )
        for fn_name in ("nv_rs_uvm_insert_pages", "nv_rs_uvm_insert_page"):
            body = c_body(uvm_c, fn_name)
            self.assertNotRegex(
                body,
                r"vm_page_prot|_PAGE_DIRTY",
                f"{fn_name} must not mutate vma->vm_page_prot directly or set _PAGE_DIRTY",
            )
            self.assertIn("nv_rs_uvm_vma_prot_read_lock", body, f"{fn_name} must acquire vma_prot_lock")
            self.assertIn("up_read(prot_lock)", body, f"{fn_name} must release vma_prot_lock")
        ins_pages_body = c_body(uvm_c, "nv_rs_uvm_insert_pages")
        self.assertLess(
            ins_pages_body.index("unmap_mapping_range"),
            ins_pages_body.index("nv_rs_uvm_vma_prot_read_lock"),
            "unmap_mapping_range must run before acquiring vma_prot_lock",
        )

        # 3. Every active UVM vm_operations_struct must handle .open, .close, and .fault.
        for ops_name in (
            "nv_rs_uvm_vm_ops",
            "nv_rs_uvm_vm_ops_eager",
            "nv_rs_uvm_vm_ops_managed",
        ):
            m = re.search(rf"\b{ops_name}\s*=\s*\{{", uvm_c)
            self.assertIsNotNone(m, f"Missing {ops_name}")
            ops_body = block_body(uvm_c, m.end())
            for hook in (".open", ".close", ".fault"):
                self.assertIn(hook, ops_body, f"{ops_name} must define {hook}")

        # 4. Per-file address_space and vma_prot_lock must be initialized unconditionally in nv_rs_uvm_open.
        open_body = c_body(uvm_c, "nv_rs_uvm_open")
        self.assertNotRegex(open_body, r"\bif\s*\(\s*uvm_managed\s*\)")
        self.assertRegex(open_body, r"\binit_rwsem\s*\(\s*&handle->vma_prot_lock\s*\)\s*;")
        self.assertRegex(open_body, r"\bfile->f_mapping\s*=\s*handle->mapping\s*;")

    def test_version_lock_is_leaf_outside_firmware_probe(self):
        rmapi = without_comments((ROOT / "src/nvidia/kernel/rmapi_node.rs").read_text(encoding="utf-8"))
        funcs = dict(rust_functions(rmapi))
        for fn_name in ("auto_default_version_for_abi", "nv_rs_profile_select"):
            self.assertNotIn("VersionLockGuard", funcs[fn_name], f"{fn_name} must never take VersionLockGuard")
            self.assertNotIn("nv_rs_version_lock", funcs[fn_name], f"{fn_name} must never take nv_rs_version_lock")
        for fn_name in ("nv_rs_rmapi_set_driver_version", "nv_rs_rmapi_set_gsp_abi"):
            body = funcs[fn_name]
            probe = body.find("auto_default_version_for_abi")
            self.assertNotEqual(probe, -1, f"{fn_name} missing auto_default_version_for_abi")
            prefix = body[:probe]
            if fn_name == "nv_rs_rmapi_set_driver_version":
                self.assertNotIn(
                    "VersionLockGuard",
                    prefix,
                    f"{fn_name} must resolve auto_default_version_for_abi before VersionLockGuard::acquire",
                )
            else:
                # Every VersionLockGuard::acquire before the probe must live in its own
                # closed `{ ... }` block so the guard has dropped before probing.
                self.assertEqual(prefix.count("VersionLockGuard::acquire"), 1)
                self.assertRegex(
                    prefix,
                    r"(?s)\{\s*let\s+_\w+\s*=\s*VersionLockGuard::acquire\s*\(\s*\)\s*;[^}]*\}\s*;",
                    "set_gsp_abi must drop initial VersionLockGuard before auto_default_version_for_abi",
                )
        # Also verify no function holds VersionLockGuard across nv_rs_firmware_installed.
        for fn_name, body in funcs.items():
            if "nv_rs_firmware_installed" in body and fn_name != "version_lock_tests":
                self.assertNotIn("VersionLockGuard", body, f"{fn_name} mixes VersionLockGuard and firmware probe")


if __name__ == "__main__":
    unittest.main()
