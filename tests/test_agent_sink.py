import hashlib
import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from kvshadow.agent_sink import Forecast, Sink, serve, tokenize
from kvshadow.local import Writer, frame


class Agent(unittest.TestCase):
    def test_timeout_keeps_the_pending_set_used_for_the_drain_decision(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            with Writer(Path(folder).resolve()) as owner, Sink(owner, None, "r", "m") as sink:
                sink.state = "draining"
                sink.drain_at = 1
                sink.forecast.issue("a"*32, 32, 16, 100)
                with patch("kvshadow.agent_sink.time.monotonic", side_effect=[700, 701, 701]):
                    self.assertFalse(sink.draining(None))
                summary = json.loads(sink.summary.read_bytes())
                self.assertEqual((summary["state"], summary["pending"], len(sink.forecast.pending)),
                                 ("timed_out", 1, 1))

    def test_ticket_pressure_preserves_old_receipts_and_scope_until_drain(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp).resolve()
            with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                f = sink.forecast
                for i in range(512):
                    f.issue(f"{i:032x}", 32, 16, time.monotonic())
                event = dict(ticket="z"*32, model="m", scope="a"*64,
                             count=32, request=dict(model="m"))
                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(2)
                    client.connect(sink.server_address)
                    client.sendall(json.dumps(event).encode()+b"\n")
                    with patch("kvshadow.agent_sink.tokenize") as tokenize:
                        sink.handle_request()
                        tokenize.assert_not_called()
                self.assertEqual((f.stats["issued"], f.stats["ticket_limit"], f.stats["skipped"],
                                  f.stats["evicted"], len(f.pending)), (512, 1, 1, 0, 512))
                self.assertFalse(f.scopes)
                sink.drain_at = time.monotonic()
                self.assertTrue(sink.draining(None))
                for i in range(512):
                    f.feedback(dict(ticket=f"{i:032x}", count=32, cached=16))
                self.assertFalse(sink.draining(None))
                summary = json.loads(sink.summary.read_bytes())
                self.assertEqual((summary["state"], summary["scored"], summary["pending"]),
                                 ("drained", 512, 0))
            with Writer(root):
                self.assertFalse((root / "publish.sock").exists())

    def test_late_receipt_or_expiry_refreshes_replay_protection(self):
        from unittest.mock import patch
        for reason in ("scored", "unknown", "expired", "swept"):
            with self.subTest(reason=reason), patch("kvshadow.agent_sink.MAX_TICKETS", 2):
                f = Forecast("rev", "m")
                now = time.monotonic()
                f.issue("a"*32, 32, 16, now)
                for digit in "bc":
                    f.issue(digit*32, 32, 16, now)
                    f.feedback(dict(ticket=digit*32, count=32, cached=0))
                self.assertNotIn("a"*32, f.recent)
                with patch("time.monotonic", return_value=now+(601 if reason in ("expired", "swept") else 1)):
                    if reason == "swept":
                        f.expire()
                    else:
                        f.feedback(dict(ticket="a"*32, count=32, cached=None if reason == "unknown" else 16))
                self.assertFalse(f.pending)
                self.assertEqual(len(f.recent), 2)
                with self.assertRaises(ValueError):
                    f.issue("a"*32, 32, 0, now+602)

    def test_ticket_admission_resumes_after_expiry_or_receipt(self):
        from unittest.mock import patch
        with patch("kvshadow.agent_sink.MAX_TICKETS", 1):
            f = Forecast("r", "m")
            f.issue("z"*32, 32, 16, time.monotonic()-601)
            event = dict(ticket="y"*32, model="m", scope="a"*64, count=32, request=dict(model="m"))
            self.assertEqual(f.accept(event, [1]*32), 0)
            self.assertEqual(f.stats["expired"], 1)
            f.feedback(dict(ticket="y"*32, count=32, cached=16))
            self.assertEqual(f.accept(dict(event, ticket="x"*32), [1]*32), 16)
            self.assertEqual(f.stats["ticket_limit"], 0)

    def test_failed_readiness_releases_writer_and_marks_only_owned_summary(self):
        self.addCleanup(os.umask, os.umask(0o077))
        for phase, replaced in (("ready", False), ("ready", True), ("draining", False)):
            with self.subTest(phase=phase, replaced=replaced), tempfile.TemporaryDirectory(dir="/tmp") as tmp:
                root = Path(tmp).resolve()
                summary = root / "summary.json"
                tokenizer = root / "vocab"
                tokenizer.write_bytes(b"fixture")
                binary = root / "tokenizer"
                binary.write_text(f"#!{sys.executable}\nimport sys\nsys.stdin.readline()\n")
                binary.chmod(0o700)

                def notify(state, **fields):
                    if state == "ready" and phase == "draining":
                        # Call the handler registered by LocalServer.run.
                        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
                        return
                    self.assertEqual(state, phase)
                    self.assertEqual(json.loads(summary.read_bytes())["state"],
                                     "running" if state == "ready" else "draining")
                    if replaced:
                        summary.unlink()
                        summary.write_text("operator")
                    raise BrokenPipeError("Nexus closed")

                with self.assertRaisesRegex(BrokenPipeError, "Nexus closed"):
                    serve(root, binary, tokenizer, hashlib.sha256(b"fixture").hexdigest(),
                          "model", notify=notify)
                with Writer(root):
                    self.assertFalse((root / "publish.sock").exists())
                    if replaced:
                        self.assertEqual(summary.read_text(), "operator")
                    else:
                        self.assertEqual(json.loads(summary.read_bytes())["state"], "failed")

    def test_complete_frame_must_arrive_before_deadline(self):
        from unittest.mock import Mock, patch
        for limit in (.03, .5):
            for finished in (limit - .001, limit, limit + .001):
                sock = Mock()
                sock.recv.return_value = b"{}\n"
                with patch("kvshadow.local.time.monotonic", side_effect=[0, .01, finished]):
                    if finished < limit:
                        self.assertEqual(frame(sock, 1024, limit), b"{}\n")
                    else:
                        with self.assertRaises(TimeoutError):
                            frame(sock, 1024, limit)

    def test_partial_writes_do_not_reset_frame_deadline(self):
        from unittest.mock import Mock, patch
        sock = Mock()
        sock.recv.side_effect = [b"{", b"}", b"\n"]
        with patch("kvshadow.local.time.monotonic", side_effect=[1, 1.1, 1.3, 1.6]):
            with self.assertRaises(TimeoutError):
                frame(sock, 1024, .5)
        self.assertEqual(sock.recv.call_count, 2)
        self.assertAlmostEqual(sock.settimeout.call_args.args[0], .2)

    def test_tokens(self):
        f = Forecast("rev","m")
        e = dict(scope="a"*64,model="m",request=dict(model="m"),count=49)
        ids = list(range(49))
        self.assertEqual(f.accept(e,ids),0)
        self.assertEqual(f.accept(e,ids),48)
        self.assertEqual(f.accept(e,ids[:17]+[1]*32),16)
        self.assertEqual(f.accept(dict(e,scope="b"*64),ids),0)
        for bad in [ids[:-1],None,[True]*49]:
            with self.assertRaises(ValueError):
                f.accept(e,bad)
        self.assertEqual(f.stats["verified"],4)

    def test_feedback(self):
        f=Forecast("r","m")
        e=dict(scope="a"*64,model="m",request=dict(model="m"),count=49,ticket="x"*32)
        f.accept(e,list(range(49)))
        f.feedback(dict(ticket=e["ticket"],count=49,cached=0))
        f.feedback(dict(ticket=e["ticket"],count=49,cached=0))
        e["ticket"]="y"*32
        f.accept(e,list(range(49)))
        f.feedback(dict(ticket=e["ticket"],count=49,cached=32))
        self.assertEqual(f.report()["token_exact_pct"],50)
        self.assertEqual(f.report()["hit_accuracy_pct"],100)
        self.assertEqual(f.report()["unmatched"],1)
        self.assertEqual(f.report()["absolute_error"],16)

    def test_mixed_request_and_feedback_keeps_ticket(self):
        f = Forecast("rev", "m")
        f.issue("x"*32, 49, 16, time.monotonic())
        reply = dict(ticket="x"*32, count=49, cached=16)
        f.feedback(dict(reply, request={"model": "other"}))
        self.assertEqual(f.report()["pending"], 1)
        self.assertEqual(f.report().get("scored", 0), 0)
        f.feedback(reply)
        self.assertEqual(f.report()["scored"], 1)

    def test_no_poll_needed_to_expire_last_ticket(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                sink.forecast.issue("x"*32, 49, 16, time.monotonic() - 601)
                sink.handle_timeout()
                self.assertEqual(json.loads(sink.summary.read_text())["pending"], 0)
                self.assertEqual(json.loads(sink.summary.read_text())["expired"], 1)
                initial = sink.summary.stat()
                sink.handle_timeout()
                self.assertEqual(initial, sink.summary.stat())

    def test_inflight_drain_feedback_must_still_own_listener_and_summary(self):
        from unittest.mock import patch
        for target in ("listener", "summary"):
            with self.subTest(target=target), tempfile.TemporaryDirectory(dir="/tmp") as folder:
                root = Path(folder).resolve()
                with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                    sink.forecast.issue("x"*32, 32, 16, time.monotonic())
                    sink.drain_at = time.monotonic()
                    self.assertTrue(sink.draining(None))
                    path = sink.summary if target == "summary" else Path(sink.server_address)

                    def detach(*args):
                        data = frame(*args)
                        path.unlink()
                        path.write_bytes(b"operator")
                        return data

                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(2)
                        client.connect(sink.server_address)
                        reply = dict(ticket="x"*32, count=32, cached=16)
                        client.sendall(json.dumps(reply).encode()+b"\n")
                        with patch("kvshadow.agent_sink.frame", side_effect=detach):
                            sink.handle_request()
                        self.assertEqual(client.recv(1), b"")
                    self.assertTrue(sink.failed and sink.stopping)
                    self.assertEqual(sink.forecast.stats["scored"], 0)
                    self.assertEqual(len(sink.forecast.pending), 1)
                    if target == "listener":
                        summary = json.loads(sink.summary.read_bytes())
                        self.assertEqual((summary["state"], summary["pending"]), ("failed", 1))
                self.assertEqual(path.read_bytes(), b"operator")
                with Writer(root):
                    pass

    def test_lost_owner_during_validation_cannot_start_tokenization(self):
        from unittest.mock import patch
        for victim in ("summary", "listener"):
            with self.subTest(victim=victim), tempfile.TemporaryDirectory(dir="/tmp") as folder:
                root = Path(folder).resolve()
                with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                    sink.save_summary()
                    path = sink.summary if victim == "summary" else Path(sink.server_address)
                    validate = sink.forecast.validate_event
                    def replace(event):
                        validate(event)
                        path.unlink()
                        path.write_text("operator")
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(2)
                        client.connect(sink.server_address)
                        event = dict(ticket="a"*32, scope="b"*64, model="m", count=3,
                                     request=dict(model="m"))
                        client.sendall(json.dumps(event).encode()+b"\n")
                        with (patch.object(sink.forecast, "validate_event", side_effect=replace),
                              patch("kvshadow.agent_sink.tokenize") as tokenizer):
                            sink.handle_request()
                            tokenizer.assert_not_called()
                    self.assertTrue(sink.failed and sink.stopping)
                    self.assertFalse(sink.forecast.pending or sink.forecast.scopes)
                self.assertEqual(path.read_text(), "operator")

    def test_drain_during_validation_does_not_start_tokenization(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                validate = sink.forecast.validate_event

                def stop(event):
                    validate(event)
                    sink.drain_at = time.monotonic()

                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(2)
                    client.connect(sink.server_address)
                    event = dict(ticket="x"*32, scope="a"*64, model="m", count=3,
                                 request=dict(model="m"))
                    client.sendall(json.dumps(event).encode()+b"\n")
                    with patch.object(sink.forecast, "validate_event", side_effect=stop), \
                            patch("kvshadow.agent_sink.tokenize") as tokenize:
                        sink.handle_request()
                        tokenize.assert_not_called()
                self.assertEqual(sink.forecast.stats["rejected_during_drain"], 1)
                self.assertFalse(sink.forecast.pending)

    def test_tokenizer_finishing_past_deadline_cannot_issue_unsettleable_prediction(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            with Writer(root) as owner, Sink(owner, None, "r", "m", drain_seconds=1) as sink:
                def late(*args):
                    sink.drain_at = time.monotonic() - 2
                    return [1, 2, 3]

                event = dict(ticket="z"*32, scope="a"*64, model="m", count=3, request=dict(model="m"))
                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(2)
                    client.connect(sink.server_address)
                    client.sendall(json.dumps(event).encode()+b"\n")
                    with patch("kvshadow.agent_sink.tokenize", side_effect=late):
                        sink.handle_request()
                self.assertFalse(sink.forecast.pending or sink.forecast.scopes)
                self.assertFalse(sink.draining(None))
                summary = json.loads(sink.summary.read_text())
                self.assertEqual((summary["state"], summary["late_during_drain"], summary["skipped"]),
                                 ("drained", 1, 1))

    def test_commit_at_session_expiry_restarts_scope_and_ticket_age(self):
        from unittest.mock import patch
        forecast = Forecast("r", "m")
        event = dict(scope="a"*64, model="m", count=33, request=dict(model="m"))
        with patch("kvshadow.agent_sink.time.monotonic", return_value=100) as clock:
            forecast.accept(event, list(range(33)))
            clock.return_value = 1899

            def commit():
                clock.return_value = 1900
                return True

            self.assertEqual(forecast.accept(dict(event, ticket="x"*32), list(range(33)), can_commit=commit), 0)
            self.assertEqual(forecast.stats["repeat_scope"], 0)
            self.assertEqual(forecast.pending["x"*32], (1900, 33, 0))

    def test_last_child_poll_cannot_commit_after_listener_replacement(self):
        from unittest.mock import Mock
        for draining in (True, False):
            with self.subTest(draining=draining), tempfile.TemporaryDirectory(dir="/tmp") as folder:
                root = Path(folder).resolve()
                with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                    listener = Path(sink.server_address)
                    if draining:
                        sink.drain_at = time.monotonic()

                    def replace():
                        if listener.is_socket():
                            listener.unlink()
                            listener.write_bytes(b"operator")

                    sink.child = Mock()
                    sink.child.poll.side_effect = replace
                    self.assertFalse(sink.can_commit())
                    self.assertTrue(sink.failed and sink.stopping)
                self.assertEqual(listener.read_bytes(), b"operator")

    def test_commit_checks_drain_deadline_after_tokenizer_poll(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            with Writer(root) as owner, Sink(owner, None, "r", "m", drain_seconds=1) as sink:
                event = dict(scope="a"*64, model="m", count=33, request=dict(model="m"), ticket="x"*32)
                sink.drain_at = time.monotonic()

                def delayed():
                    sink.drain_at -= 2

                sink.child = Mock()
                sink.child.poll.side_effect = delayed
                result = sink.forecast.accept(event, list(range(33)), can_commit=sink.can_commit)
                self.assertIsNone(result)
                self.assertFalse(sink.forecast.pending or sink.forecast.scopes)
                for stat in ("late_during_drain", "skipped"):
                    self.assertEqual(sink.forecast.stats[stat], 1)

    def test_commit_rechecks_drain_and_owner_after_long_prefix_hashing(self):
        from unittest.mock import patch
        from kvshadow.blocks import chain
        for lost in ("deadline", "listener"):
            with self.subTest(lost=lost), tempfile.TemporaryDirectory(dir="/tmp") as folder:
                root = Path(folder).resolve()
                with Writer(root) as owner, Sink(owner, None, "r", "m", drain_seconds=1) as sink:
                    scope = "a"*64
                    event = dict(scope=scope, model="m", count=33, request=dict(model="m"))
                    sink.forecast.accept(event, list(range(33)))
                    before = sink.forecast.scopes[scope]

                    def interrupt(*args):
                        yield from chain(*args)
                        sink.drain_at = time.monotonic()
                        if lost == "deadline":
                            sink.drain_at -= 2
                        else:
                            Path(sink.server_address).unlink()

                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(2)
                        client.connect(sink.server_address)
                        client.sendall(json.dumps(dict(event, ticket="x"*32)).encode()+b"\n")
                        with patch("kvshadow.agent_sink.chain", side_effect=interrupt), \
                                patch("kvshadow.agent_sink.tokenize", return_value=[7]*33):
                            sink.handle_request()
                    self.assertFalse(sink.forecast.pending)
                    self.assertIs(sink.forecast.scopes[scope], before)
                    self.assertEqual(sink.forecast.stats["verified"], 1)
                    self.assertEqual(sink.forecast.stats["repeat_scope"], 0)
                    self.assertEqual(sink.failed, lost == "listener")
                    if lost == "deadline":
                        self.assertEqual(sink.forecast.stats["late_during_drain"], 1)

    def test_ready_callback_losing_listener_stops_before_accept(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                with patch.object(sink, "handle_request", side_effect=AssertionError):
                    with self.assertRaisesRegex(RuntimeError, "listener"):
                        sink.run(lambda state: Path(sink.server_address).unlink())
                self.assertTrue(sink.failed and sink.stopping)

    def test_drain_before_or_during_ready_check_skips_ready(self):
        from unittest.mock import patch
        for phase in ("before", "during"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory(dir="/tmp") as folder:
                root = Path(folder).resolve()
                states = []
                with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                    sink.save_summary()
                    def drain():
                        sink.drain_at = time.monotonic()
                        return True
                    if phase == "before":
                        drain()
                    with (patch.object(sink, "handle_request", side_effect=AssertionError),
                          patch.object(sink, "ready_to_serve", side_effect=drain) as check):
                        sink.run(lambda state, **kw: states.append((state, kw)))
                    self.assertEqual(check.call_count, int(phase == "during"))
                    self.assertEqual(states, [("draining", {"pending": 0})])
                    self.assertEqual(json.loads(sink.summary.read_text())["state"], "drained")
                with Writer(root):
                    self.assertFalse((root/"publish.sock").exists())

    def test_ready_rechecks_summary_before_notifying_and_accepting(self):
        from unittest.mock import patch
        for phase in ("before", "during"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory(dir="/tmp") as folder:
                root = Path(folder).resolve()
                states = []
                with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                    sink.save_summary()
                    def replace():
                        sink.summary.unlink()
                        sink.summary.write_text("operator")
                    def notify(state):
                        states.append(state)
                        if phase == "during":
                            replace()
                    if phase == "before":
                        replace()
                    with patch.object(sink, "handle_request", side_effect=AssertionError):
                        sink.run(notify)
                    self.assertTrue(sink.failed and sink.stopping)
                    self.assertEqual(states, [] if phase == "before" else ["ready"])
                with Writer(root):
                    self.assertEqual((root / "summary.json").read_text(), "operator")
                    self.assertFalse((root / "publish.sock").exists())

    def test_drain_never_notifies_after_detach_during_summary_write(self):
        from unittest.mock import Mock, patch
        for name in ("summary.json", "publish.sock"):
            with self.subTest(name=name), tempfile.TemporaryDirectory(dir="/tmp") as tmp:
                root = Path(tmp).resolve()
                path = root / name
                notify = Mock()
                with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                    save = sink.save_summary
                    def detach():
                        save()
                        if not sink.failed:
                            path.unlink()
                            path.write_text("operator")

                    sink.drain_at = time.monotonic()
                    with patch.object(sink, "save_summary", side_effect=detach):
                        self.assertFalse(sink.draining(notify))
                    notify.assert_not_called()
                    self.assertTrue(sink.failed and sink.stopping)
                with Writer(root):
                    self.assertEqual(path.read_text(), "operator")

    def test_final_drain_publication_rechecks_both_owners(self):
        from unittest.mock import patch
        for name in ("publish.sock", "summary.json"):
            with self.subTest(name=name), tempfile.TemporaryDirectory(dir="/tmp") as folder:
                root = Path(folder).resolve()
                replacement = root / name
                with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                    save = sink.save_summary

                    def swap():
                        save()
                        if sink.state == "drained" and not sink.failed:
                            replacement.unlink()
                            replacement.write_text("operator")

                    sink.drain_at = time.monotonic()
                    with patch.object(sink, "save_summary", side_effect=swap):
                        self.assertFalse(sink.draining(None))
                    self.assertTrue(sink.failed and sink.stopping)
                    if name == "publish.sock":
                        self.assertEqual(json.loads(sink.summary.read_text())["state"], "failed")
                with Writer(root):
                    self.assertEqual(replacement.read_text(), "operator")

    def test_drain_rechecks_ticket_expiry_after_notification(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                ticket = "a" * 32
                sink.forecast.issue(ticket, 32, 16, time.monotonic())
                def notify(state, **fields):
                    self.assertEqual(fields["pending"], 1)
                    sink.forecast.pending[ticket] = (time.monotonic() - 601, 32, 16)
                sink.drain_at = time.monotonic()
                self.assertFalse(sink.draining(notify))
                self.assertEqual(sink.state, "drained")
                self.assertEqual(sink.forecast.stats["expired"], 1)
                self.assertEqual(sink.forecast.stats["scored"], 0)

    def test_drain_notification_cannot_mask_lost_listener(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                listener = Path(sink.server_address)

                def notify(state, **fields):
                    listener.unlink()
                    listener.write_bytes(b"operator")

                sink.drain_at = time.monotonic()
                self.assertFalse(sink.draining(notify))
                self.assertTrue(sink.failed and sink.stopping)
                self.assertIn("listener", sink.failure_reason)
                self.assertEqual(json.loads(sink.summary.read_bytes())["state"], "failed")
            with Writer(root):
                self.assertEqual(listener.read_bytes(), b"operator")

    def test_exited_tokenizer_cannot_issue_ticket_while_serving(self):
        from unittest.mock import Mock, patch
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            child = Mock()
            child.poll.return_value = None
            with Writer(root) as owner, Sink(owner, child, "r", "m") as sink:
                def exit_during_tokenization(*args):
                    child.poll.return_value = 1
                    return [1, 2, 3]

                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(2)
                    client.connect(sink.server_address)
                    event = dict(ticket="x"*32, scope="a"*64, model="m", count=3,
                                 request=dict(model="m"))
                    client.sendall(json.dumps(event).encode()+b"\n")
                    with patch("kvshadow.agent_sink.tokenize", side_effect=exit_during_tokenization):
                        sink.handle_request()
                self.assertTrue(sink.failed and sink.stopping)
                self.assertEqual(json.loads(sink.summary.read_bytes())["state"], "failed")
                self.assertFalse(sink.forecast.scopes or sink.forecast.pending)

    def test_exit_during_drain_drops_new_tokenizer_reply_but_scores_old_feedback(self):
        from unittest.mock import Mock, patch
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            child = Mock()
            child.poll.return_value = None
            with Writer(root) as owner, Sink(owner, child, "r", "m") as sink:
                def send(event):
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(2)
                        client.connect(sink.server_address)
                        client.sendall(json.dumps(event).encode()+b"\n")
                        sink.handle_request()

                def finish(*args):
                    sink.drain_at = time.monotonic()
                    child.poll.return_value = 1
                    return [1, 2, 3]

                sink.forecast.issue("x"*32, 49, 16, time.monotonic())
                with patch("kvshadow.agent_sink.tokenize", side_effect=finish):
                    send(dict(ticket="y"*32, scope="a"*64, model="m", count=3, request=dict(model="m")))
                self.assertEqual(list(sink.forecast.pending), ["x"*32])
                self.assertFalse(sink.forecast.scopes)
                self.assertTrue(sink.draining(None))
                send(dict(ticket="x"*32, count=49, cached=16))
                self.assertFalse(sink.draining(None))
                report = json.loads(sink.summary.read_bytes())
                self.assertEqual((report["state"], report["scored"], report["skipped"]),
                                 ("drained", 1, 1))

    def test_tokenizer_pipe_closed_in_drain_still_allows_earlier_feedback(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                def disconnect(*args):
                    sink.drain_at = time.monotonic()
                    raise BrokenPipeError()

                def send(event):
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(2)
                        client.connect(sink.server_address)
                        client.sendall(json.dumps(event).encode()+b"\n")
                        sink.handle_request()

                sink.forecast.issue("x"*32, 32, 16, time.monotonic())
                with patch("kvshadow.agent_sink.tokenize", side_effect=disconnect):
                    send(dict(ticket="y"*32, scope="a"*64, model="m", count=3,
                              request=dict(model="m")))
                self.assertFalse(sink.failed or sink.stopping or sink.forecast.scopes)
                self.assertTrue(sink.draining(None))
                send(dict(ticket="x"*32, count=32, cached=16))
                self.assertFalse(sink.draining(None))
                summary = json.loads(sink.summary.read_text())
                self.assertEqual((summary["state"], summary["issued"], summary["scored"],
                                  summary["tokenizer_lost_during_drain"], summary["skipped"]),
                                 ("drained", 1, 1, 1, 1))

    def test_tokenizer_response_after_detach_cannot_issue_ticket(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                def detach(*args):
                    Path(sink.server_address).unlink()
                    return [1, 2, 3]

                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(2)
                    client.connect(sink.server_address)
                    event = dict(ticket="x"*32, scope="a"*64, model="m", count=3,
                                 request=dict(model="m"))
                    client.sendall(json.dumps(event).encode()+b"\n")
                    with patch("kvshadow.agent_sink.tokenize", side_effect=detach):
                        sink.handle_request()
                self.assertTrue(sink.failed and sink.stopping)
                self.assertFalse(sink.forecast.scopes)
                self.assertFalse(sink.forecast.pending)

    def test_writer_never_publishes_or_unlinks_a_replaced_staging_file(self):
        from unittest.mock import patch
        for exists in (False, True):
            with self.subTest(exists=exists), tempfile.TemporaryDirectory(dir="/tmp") as folder:
                root = Path(folder).resolve()
                with Writer(root) as writer:
                    target = root / "summary.json"
                    old = writer.replace(target.name, b"initial", expected=None) if exists else None
                    check = writer.check

                    def swap():
                        check()
                        for stage in root.glob(".kv-*"):
                            stage.rename(root / "old")
                            stage.write_bytes(b"operator")

                    with patch.object(writer, "check", side_effect=swap):
                        with self.assertRaisesRegex(ValueError, "staging"):
                            writer.replace(target.name, b"owned", expected=old)
                    self.assertEqual(target.exists(), exists)
                    if exists:
                        self.assertEqual(target.read_bytes(), b"initial")
                    self.assertEqual([p.read_bytes() for p in root.glob(".kv-*")], [b"operator"])

    def test_summary_creation_race_and_missing_file(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            with Writer(root) as owner, Sink(owner, None, "r", "m") as sink:
                sink.summary.write_bytes(b"operator")
                with self.assertRaises(FileExistsError):
                    owner.replace("summary.json", b"unexpected", expected=None)
                self.assertEqual(sink.summary.read_bytes(), b"operator")
                sink.summary.unlink()
                sink.save_summary()
                sink.summary.unlink()
                with self.assertRaises(FileNotFoundError):
                    sink.save_summary()
                self.assertFalse(sink.summary.exists())

    def test_rejected_events_preserve_tickets_and_verified_history(self):
        f = Forecast("r", "m")
        event = dict(scope="a"*64, model="m", request=dict(model="m"), count=49, ticket="x"*32)
        ids = list(range(49))
        f.accept(event, ids)
        with self.assertRaises(ValueError):
            f.accept(event, ids[::-1])
        self.assertEqual(f.stats["verified"], 1)
        self.assertEqual(f.accept(dict(event, ticket="y"*32), ids), 48)
        for count, cached in ((48, 32), (49, True), (49, 50)):
            f.feedback(dict(ticket=event["ticket"], count=count, cached=cached))
        self.assertEqual(f.report()["pending"], 2)
        f.feedback(dict(ticket=event["ticket"], count=49, cached=0))
        self.assertEqual(f.report()["scored"], 1)
        self.assertEqual(f.report()["unmatched"], 3)
        self.assertEqual(f.report()["pending"], 1)
        with self.assertRaises(ValueError):
            f.accept(event, ids)
        self.assertEqual(f.report()["verified"], 2)

    def test_owned_summary_and_listener(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            summary = root / "summary.json"
            with Writer(root) as owner:
                with Sink(owner, None, "r", "m") as sink:
                    sink.save_summary()
                    sink.save_summary()
                    summary.write_bytes(b"edited by operator")
                    with self.assertRaises(ValueError):
                        sink.save_summary()
                self.assertFalse((root / "publish.sock").exists())
                with self.assertRaises(ValueError):
                    Sink(owner, None, "r", "m")
            self.assertEqual(summary.read_bytes(), b"edited by operator")

    def test_closed_tokenizer_before_write_is_not_an_unsolicited_reply(self):
        with subprocess.Popen([sys.executable, "-c", "pass"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as child:
            child.wait(timeout=4)
            with self.assertRaises(BrokenPipeError):
                tokenize(child, b"{}", drain_remaining=lambda: 1)

    def test_unsolicited_tokenizer_frame_cannot_seed_next_request(self):
        script = ("import sys; print('[7]', flush=True); sys.stdin.readline(); "
                  "sys.stdin.readline()")
        with subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as child:
            try:
                self.assertTrue(select.select([child.stdout], [], [], 3)[0])
                with self.assertRaisesRegex(EOFError, "unsolicited"):
                    tokenize(child, b"{}")
            finally:
                child.terminate()

    def test_tokenizer_budget_includes_decoding_and_drain(self):
        from unittest.mock import patch
        from kvshadow.agent_sink import DrainExpired
        script = "import sys; sys.stdin.readline(); print('[7]', flush=True)"
        for draining in (False, True):
            expired = False
            clock = time.monotonic

            def decode(data):
                nonlocal expired
                ids = json.loads(data)
                expired = True
                return ids

            def remaining():
                return 0 if expired and draining else None

            with self.subTest(draining=draining), subprocess.Popen(
                    [sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
                with patch("kvshadow.agent_sink.parse", side_effect=decode), \
                     patch("time.monotonic", side_effect=lambda: clock() + (6 if expired else 0)):
                    with self.assertRaises(DrainExpired if draining else TimeoutError) as caught:
                        tokenize(child, b"{}", drain_remaining=remaining)
                    self.assertTrue(expired)
                    self.assertEqual(isinstance(caught.exception, DrainExpired), draining)

    def test_stalled_tokenizer_is_bounded(self):
        with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            try:
                with self.assertRaises(TimeoutError):
                    tokenize(child, b"x" * (2 << 20), timeout=.05)
            finally:
                child.terminate()

    def test_short_drain_interrupts_stalled_tokenizer_and_releases_writer(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            binary = root / "blocked"
            binary.write_text(f"#!{sys.executable}\n"
                              "import pathlib, sys, time\n"
                              "pathlib.Path(__file__).with_name('started').touch()\n"
                              "sys.stdin.readline()\n"
                              "pathlib.Path(__file__).with_name('busy').touch()\n"
                              "time.sleep(20)\n")
            binary.chmod(0o700)
            tokenizer = root / "vocab"
            tokenizer.write_bytes(b"fixture")
            digest = hashlib.sha256(b"fixture").hexdigest()
            cmd = [sys.executable, "-B", "manage.py", "agent-sink", root, "--binary", binary,
                   "--tokenizer", tokenizer, "--sha256", digest, "--model", "m", "--drain-seconds", "1"]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
                try:
                    self.assertTrue(select.select([proc.stdout], [], [], 5)[0])
                    self.assertEqual(json.loads(proc.stdout.readline())["state"], "ready")
                    # Listener readiness is independent of the synthetic
                    # interpreter's startup. Keep startup outside both the
                    # request and drain budgets, and still require real I/O.
                    startup = time.monotonic() + 7
                    while (not (root / "started").exists() and proc.poll() is None
                           and time.monotonic() < startup):
                        time.sleep(.01)
                    self.assertTrue((root / "started").exists(), "fixture tokenizer did not start")
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(2)
                        client.connect(str(root / "publish.sock"))
                        event = dict(model="m", request=dict(model="m"), scope="a"*64,
                                     count=3, ticket="x"*32)
                        client.sendall(json.dumps(event).encode() + b"\n")
                        end = time.monotonic() + 3
                        while not (root / "busy").exists() and time.monotonic() < end:
                            time.sleep(.01)
                        self.assertTrue((root / "busy").exists())
                        start = time.monotonic()
                        proc.terminate()
                        out, err = proc.communicate(timeout=8)
                        self.assertLess(time.monotonic() - start, 3)
                    self.assertEqual(proc.returncode, 0, err)
                    self.assertEqual([json.loads(line)["state"] for line in out.splitlines()],
                                     ["draining", "drained"])
                finally:
                    if proc.poll() is None:
                        proc.kill()
            summary = json.loads((root / "summary.json").read_bytes())
            self.assertEqual((summary["late_during_drain"], summary["skipped"], summary["pending"]),
                             (1, 1, 0))
            self.assertNotIn("verified", summary)
            with Writer(root):
                self.assertFalse((root / "publish.sock").exists())

    def test_v6_sigterm_finishes_current_request_and_releases_owner(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            root = Path(folder).resolve()
            binary = root / "fake"
            binary.write_text(f"#!{sys.executable}\n"
                              "import pathlib, sys, time\n"
                              "for line in sys.stdin:\n"
                              "    marker = pathlib.Path(__file__).with_name('processing')\n"
                              "    marker.touch()\n"
                              "    while not marker.with_name('finish').exists(): time.sleep(.01)\n"
                              "    print([1, 2, 3], flush=True)\n")
            binary.chmod(0o700)
            lexicon = root / "synthetic"
            lexicon.write_bytes(b"fixture")
            digest = hashlib.sha256(lexicon.read_bytes()).hexdigest()
            address = root / "publish.sock"
            cmd = [sys.executable, "-B", "-m", "kvshadow.agent_sink", root, binary, lexicon, digest, "m"]
            with subprocess.Popen(cmd, stderr=subprocess.PIPE) as proc:
                def wait_for(path):
                    deadline = time.monotonic() + 7
                    while not path.exists() and proc.poll() is None and time.monotonic() < deadline:
                        time.sleep(.01)
                    self.assertTrue(path.exists(), path)

                try:
                    wait_for(address)
                    with self.assertRaisesRegex(ValueError, "writer"):
                        Writer(root)
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(2)
                        client.connect(str(address))
                        event = dict(model="m", request=dict(model="m"), scope="a"*64, count=3)
                        client.sendall(json.dumps(event).encode() + b"\n")
                        wait_for(root / "processing")
                        proc.terminate()
                        (root / "finish").touch()
                    _, stderr = proc.communicate(timeout=9)
                    self.assertEqual(proc.returncode, 0, stderr)
                finally:
                    (root / "finish").touch()
                    if proc.poll() is None:
                        proc.kill()
            self.assertFalse(address.exists())
            self.assertEqual(json.loads((root / "summary.json").read_text())["verified"], 1)
            with Writer(root):
                pass

    def test_unavailable_feedback_and_expiry(self):
        from unittest.mock import patch
        f=Forecast("r","m")
        with patch("kvshadow.agent_sink.time.monotonic",return_value=1000):
            f.issue("z"*32,49,32,100)
            f.issue("a"*32,49,32,900)
            f.issue("b"*32,49,32,900)
            f.feedback(dict(ticket="a"*32,count=49,cached=None))
            f.feedback(dict(ticket="a"*32,count=49,cached=0))
            f.feedback(dict(ticket="b"*32,count=49,cached=32))
            r=f.report()
        self.assertEqual((r["expired"],r["unknown_cache"],r["unmatched"],r["scored"]),(1,1,1,1))
        self.assertEqual(r["pending"],0)
        self.assertEqual(r["precision_pct"],100)
        self.assertAlmostEqual(r["scored_per_issued_pct"],100/3)
