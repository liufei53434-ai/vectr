"""A session-start delivery must fit the hook channel, in characters.

The agent client drops an oversized hook output and keeps a short preview,
while the hook reports success. Measured before this bound existed: 39 of 39
substantive session-start deliveries on one workspace were lost that way. These
tests drive both real hook entry points over a loopback socket into a real
VectrService, so the string they measure is the string a client would receive.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import main as m
from agent import hook_cli, hook_limits
from agent.config import (
    HOOKS_SESSION_START_MAX_CHARS,
    MEMORY_TRIGGER_PER_SESSION_TOKEN_CAP,
    validate_session_start_max_chars,
)
from agent.hook_limits import (
    HOOK_CLAMP_LINE,
    HOOK_CONTEXT_CHAR_LIMIT,
    clamp_hook_text,
    hook_chars,
    hook_prefix,
)
from agent.instance_registry import InstanceRegistry, workspace_hash
from agent.trigger_engine import TriggerFireLedger, TurnInjectionLedger, token_estimate, total_order_key
from app.models import RecallRequest
from tests.conftest import allow_loopback_port
from tests.hook_payload_seeds import SCENARIOS, body, make_service, seed_large, seed_three_short_tasks

GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures" / "hook_payload_golden_726e798.json").read_text(encoding="utf-8"))

ENTRY_POINTS = ("hook_cli", "main")
POINTER_RE = re.compile(
    r"^(\d+) more notes? not shown\. Call vectr_recall\(boot=true\) for the full set\.$")

# Notes are seeded ten days before "now", so the rendered creation date moves
# with the day the suite runs. Everything else must match to the byte.
CREATED_DATE_RE = re.compile(r"\b20\d\d-\d\d-\d\d\b")


def _without_dates(text: str) -> str:
    return CREATED_DATE_RE.sub("<date>", text)


def _pointer_count(text: str) -> int | None:
    match = POINTER_RE.match(text.rsplit("\n", 1)[-1])
    return int(match.group(1)) if match else None


def _header_count(text: str) -> int:
    return int(re.match(r"# Triggered Memory \((\d+) fired\)\n", text).group(1))


def _delivered_ids(text: str) -> list[int]:
    """Note ids in render order: `[12] ...` full blocks and `[#12] ...` index lines."""
    return [int(i) for i in re.findall(r"^\[#?(\d+)\] ", text, flags=re.M)]


# --- a loopback daemon that packs for real ---------------------------------


class _Server(ThreadingHTTPServer):
    def server_bind(self):  # skip HTTPServer's reverse-DNS lookup
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class _ForwardingHandler(BaseHTTPRequestHandler):
    """/v1/recall, validated by the real request model and answered by the
    real service, as app/routes.py does."""

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.server.requests.append(json.loads(raw))
        notes = self.server.svc.recall(**RecallRequest.model_validate_json(raw).model_dump())
        out = json.dumps({"notes": notes, "processing_ms": 0}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


@pytest.fixture
def serve(tmp_path, monkeypatch):
    """serve(svc) -> deliver(entry_point, **stdin_fields) -> additionalContext."""
    running = []

    def _serve(svc):
        server = _Server(("127.0.0.1", 0), _ForwardingHandler)
        server.svc, server.requests = svc, []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        guard = allow_loopback_port(port)
        guard.__enter__()
        running.append((server, thread, guard))

        def registry():
            reg = InstanceRegistry(registry_path=tmp_path / "instances.json")
            reg.register(workspace_hash("/p"), "/p", port, 12345)
            return reg

        def deliver(entry_point: str, **fields) -> str:
            stdin = io.StringIO(json.dumps({"cwd": "/p", **fields}))
            out = io.StringIO()
            with patch("sys.stdin", stdin), patch("sys.stdout", out):
                if entry_point == "main":
                    monkeypatch.setattr(m, "InstanceRegistry", registry)
                    m.cmd_hook(argparse.Namespace(hook_event="session-start"))
                else:
                    monkeypatch.setattr(hook_cli, "InstanceRegistry", registry)
                    hook_cli.run_hook("session-start")
            printed = out.getvalue()
            if not printed:
                return ""
            return json.loads(printed)["hookSpecificOutput"]["additionalContext"]

        deliver.requests = server.requests
        return deliver

    yield _serve
    for server, thread, guard in running:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        guard.__exit__(None, None, None)


@pytest.fixture(scope="module")
def large_svc(tmp_path_factory):
    svc = make_service(tmp_path_factory.mktemp("large") / "ws")
    seed_large(svc)
    return svc


def _eligible(svc) -> list[int]:
    """Every note a session start would deliver with no budget, in order."""
    fired = svc._context_store.fire(svc._workspace_root, event="session-start", record_fires=False)
    notes = [svc._context_store.get_note(svc._workspace_root, r.note_id) for r in fired]
    return [n.note_id for n in sorted(notes, key=total_order_key)]


# --- the delivery itself ----------------------------------------------------


class TestLargeStoreFits:
    @pytest.mark.parametrize("entry_point", ENTRY_POINTS)
    @pytest.mark.parametrize("source", ["startup", "compact"])
    def test_delivery_fits_and_accounts_for_every_note(self, serve, large_svc, entry_point, source):
        deliver = serve(large_svc)
        context = deliver(entry_point, source=source, session_id=f"{entry_point}-{source}")

        assert context.startswith(hook_prefix())
        assert hook_chars(context) <= HOOK_CONTEXT_CHAR_LIMIT
        rendered = context[len(hook_prefix()):]
        assert hook_chars(rendered) <= HOOKS_SESSION_START_MAX_CHARS
        assert HOOK_CLAMP_LINE not in context

        delivered = _delivered_ids(rendered)
        eligible = _eligible(large_svc)
        assert len(eligible) == 250
        assert _header_count(rendered) == len(delivered) > 0
        assert _pointer_count(rendered) == len(eligible) - len(delivered)
        assert set(delivered) <= set(eligible)

        request = deliver.requests[-1]
        assert request["max_chars"] == HOOK_CONTEXT_CHAR_LIMIT - hook_chars(hook_prefix())
        if source == "compact":
            assert request["events"] == ["session-start", "post-compaction"]
        else:
            assert "events" not in request

    def test_notes_arrive_in_total_order(self, tmp_path):
        svc = make_service(tmp_path / "ws")
        seed_large(svc)
        order = _eligible(svc)
        text = svc.recall(boot=True, hook_event="SessionStart", session_id="s")
        delivered = _delivered_ids(text)
        # last_fired now breaks ties differently, so compare the kinds and
        # priorities, which nothing about firing changes.
        def rank(note_id):
            note = svc._context_store.get_note(svc._workspace_root, note_id)
            return total_order_key(note)[:2]
        assert [rank(i) for i in delivered] == [rank(i) for i in order[: len(delivered)]]

    def test_emoji_notes_fit_in_utf16_units(self, serve, tmp_path):
        svc = make_service(tmp_path / "ws")
        seed_large(svc, emoji=True)
        context = serve(svc)("hook_cli", source="startup", session_id="s")
        rendered = context[len(hook_prefix()):]
        assert "\U0001F680" in rendered
        assert len(rendered) < hook_chars(rendered) <= HOOKS_SESSION_START_MAX_CHARS

    def test_clamp_is_never_reached_on_the_boot_path(self, serve, large_svc, monkeypatch):
        seen = []
        real = hook_limits.clamp_hook_text
        def spy(text):
            seen.append((text, real(text)))
            return seen[-1][1]
        monkeypatch.setattr(hook_cli, "clamp_hook_text", spy)
        monkeypatch.setattr(m, "clamp_hook_text", spy)
        deliver = serve(large_svc)
        for entry_point in ENTRY_POINTS:
            for source in ("startup", "compact"):
                deliver(entry_point, source=source, session_id=f"spy-{entry_point}-{source}")
        assert len(seen) == 4
        assert all(before == after for before, after in seen)

    def test_an_older_hook_without_max_chars_gets_the_configured_budget(self, large_svc):
        text = large_svc.recall(boot=True, hook_event="SessionStart", session_id="old-hook")
        assert 0 < hook_chars(text) <= HOOKS_SESSION_START_MAX_CHARS

    def test_the_pointer_names_a_call_that_returns_what_was_left_out(self, tmp_path):
        svc = make_service(tmp_path / "ws")
        for i in range(25):  # too many for the hook, within the session token cap
            svc.remember(body(random.Random(i), f"Directive {i}", 900), kind="directive")
        bounded = svc.recall(boot=True, hook_event="SessionStart", session_id="hook-session")
        assert _pointer_count(bounded) > 0
        full = svc.recall(boot=True, session_id="mcp-session")
        assert len(_delivered_ids(full)) == 25
        assert _pointer_count(full) is None


class TestUnchangedDeliveries:
    @pytest.mark.parametrize("name", sorted(SCENARIOS))
    def test_byte_identical_to_726e798(self, tmp_path, name, monkeypatch):
        # 726e798 ended a cut note with a bare ellipsis. The pointer added
        # since is the one intended difference, so it is switched off here.
        monkeypatch.setattr("agent.trigger_engine._cut_pointer", lambda note_id, surface: "")
        seed, seed_kwargs, recall_kwargs = SCENARIOS[name]
        svc = make_service(tmp_path / "ws")
        seed(svc, **seed_kwargs)
        assert _without_dates(svc.recall(**recall_kwargs)) == _without_dates(GOLDEN[name])

    def test_the_unbounded_golden_really_is_over_the_budget(self):
        assert hook_chars(GOLDEN["unbounded_large_session"]) > HOOK_CONTEXT_CHAR_LIMIT

    def test_max_chars_is_ignored_outside_boot_mode(self, tmp_path):
        svc = make_service(tmp_path / "ws")
        svc.remember("the resolver holds the workspace lock", kind="finding")
        assert svc.recall(query="lock", max_chars=1) == svc.recall(query="lock")


# --- ledgers, passes, trailing lines ---------------------------------------


@pytest.fixture
def small_store(tmp_path):
    svc = make_service(tmp_path / "ws")
    return svc, svc._context_store, svc._workspace_root


def _fire(store, ws, char_budget, *, trailing=(), ledger=None, turn=None):
    return store.fire_and_format(
        ws, event="session-start", ledger=ledger, turn_ledger=turn,
        char_budget=char_budget, trailing_lines=trailing)


class TestLedgers:
    def test_only_delivered_notes_are_recorded(self, small_store):
        svc, store, ws = small_store
        ids = [svc.remember(f"Rule {i}: " + "word " * 60, kind="directive") for i in range(8)]
        ledger, turn = TriggerFireLedger(), TurnInjectionLedger()
        text, delivered = _fire(store, ws, 1200, ledger=ledger, turn=turn)

        left_out = set(ids) - delivered
        assert delivered and left_out
        assert all(not turn.eligible(i) for i in delivered)
        assert all(turn.eligible(i) for i in left_out)

        # Spend is the final packed set, not the discarded first pass and not
        # the pointer.
        blocks = text.split("\n", 1)[1].rsplit("\n\n", 1)[0]
        spent = MEMORY_TRIGGER_PER_SESSION_TOKEN_CAP - ledger.remaining_budget()
        assert spent <= token_estimate(blocks) + len(delivered)
        assert spent >= token_estimate(blocks) - len(delivered)

        # A later delivery this session still gets the rest.
        _, later = _fire(store, ws, 6000, ledger=ledger, turn=TurnInjectionLedger())
        assert later == left_out


class TestPasses:
    def test_everything_fits_so_no_pointer(self, small_store):
        svc, store, ws = small_store
        svc.remember("Never push to main.", kind="directive")
        text, ids = _fire(store, ws, 6000)
        assert len(ids) == 1 and _pointer_count(text) is None

    def test_exact_fit_needs_no_pointer_and_one_less_does(self, small_store):
        svc, store, ws = small_store
        for i in range(3):
            svc.remember(f"Rule {i}: " + "word " * 40, kind="directive")
        whole, ids = _fire(store, ws, 6000)
        assert len(ids) == 3
        exact, _ = _fire(store, ws, hook_chars(whole))
        assert exact == whole
        tight, _ = _fire(store, ws, hook_chars(whole) - 1)
        assert hook_chars(tight) <= hook_chars(whole) - 1

    @pytest.mark.parametrize("budget", range(500, 2600, 37))
    def test_never_over_budget_at_any_size(self, small_store, budget):
        svc, store, ws = small_store
        for i in range(6):
            svc.remember(f"Rule {i}: " + "word " * (30 + 25 * i), kind="directive")
        text, ids = _fire(store, ws, budget, trailing=["A hygiene note.", "Another one."])
        assert hook_chars(text) <= budget
        assert (_pointer_count(text) or 0) == 6 - len(ids)

    def test_single_note_too_big_even_as_a_title_leaves_the_pointer(self, small_store):
        svc, store, ws = small_store
        svc.remember("x", title="t" * 400, kind="directive")
        with patch("agent.working_context_store._store._format_index_line", return_value="i" * 700):
            with patch("agent.working_context_store._store._format_full_block", return_value="f" * 900):
                text, ids = _fire(store, ws, 500)
        assert ids == set()
        assert text == "1 more note not shown. Call vectr_recall(boot=true) for the full set."

    def test_a_budget_smaller_than_the_pointer_still_holds(self, small_store):
        svc, store, ws = small_store
        svc.remember("Never push to main.", kind="directive")
        assert _fire(store, ws, 10) == ("", set())


class TestTrailingLines:
    def test_lines_that_do_not_fit_are_dropped_and_the_rest_precede_the_pointer(self, small_store):
        svc, store, ws = small_store
        for i in range(8):
            svc.remember(f"Rule {i}: " + "word " * 60, kind="directive")
        text, _ = _fire(store, ws, 1500, trailing=["z" * 1400, "short line"])
        assert "z" * 1400 not in text
        assert text.rsplit("\n\n", 1)[0].endswith("\n\nshort line")
        assert _pointer_count(text) > 0

    def test_no_lines_once_the_session_budget_is_spent(self, small_store):
        svc, store, ws = small_store
        svc.remember("Never push to main.", kind="directive")
        ledger = TriggerFireLedger()
        ledger.record_spend(MEMORY_TRIGGER_PER_SESSION_TOKEN_CAP)
        text, _ = _fire(store, ws, 6000, trailing=["short line"], ledger=ledger)
        assert "short line" not in text

    def test_service_passes_both_nudges_before_the_pointer(self, tmp_path):
        svc = make_service(tmp_path / "ws")
        seed_three_short_tasks(svc)
        with patch.object(svc, "_arc_distill_nudge_line", return_value="ARC NUDGE"):
            text = svc.recall(boot=True, hook_event="SessionStart")
        assert text.index("Memory hygiene:") < text.index("ARC NUDGE")
        assert text.endswith("ARC NUDGE")


# --- the clamp ---------------------------------------------------------------


class TestClamp:
    def _check(self, clamped):
        assert hook_chars(clamped) <= HOOK_CONTEXT_CHAR_LIMIT
        assert clamped.endswith("\n\n" + HOOK_CLAMP_LINE)
        return clamped[: -len("\n\n" + HOOK_CLAMP_LINE)]

    def test_text_at_the_limit_is_untouched(self):
        text = "a" * HOOK_CONTEXT_CHAR_LIMIT
        assert clamp_hook_text(text) is text

    def test_cuts_at_the_last_blank_line_that_fits(self):
        text = "\n\n".join(f"{i:02d}" + "b" * 998 for i in range(12))
        kept = self._check(clamp_hook_text(text))
        assert kept == "\n\n".join(f"{i:02d}" + "b" * 998 for i in range(9))

    def test_a_blank_line_exactly_at_the_room_boundary_loses_nothing(self):
        room = HOOK_CONTEXT_CHAR_LIMIT - 2 - hook_chars(HOOK_CLAMP_LINE)
        kept = self._check(clamp_hook_text("a" * room + "\n\n" + "b" * 500))
        assert kept == "a" * room

    def test_falls_back_to_a_newline(self):
        kept = self._check(clamp_hook_text("\n".join("c" * 999 for _ in range(12))))
        assert kept == "\n".join("c" * 999 for _ in range(9))

    @pytest.mark.parametrize("pad", [0, 1])
    def test_hard_cut_never_splits_an_astral_character(self, pad):
        kept = self._check(clamp_hook_text("a" * pad + "\U0001F680" * 6000))
        assert set(kept[pad:]) == {"\U0001F680"}
        room = HOOK_CONTEXT_CHAR_LIMIT - 2 - hook_chars(HOOK_CLAMP_LINE)
        assert room - hook_chars(kept) in (0, 1)

    def test_a_lone_surrogate_does_not_lose_the_delivery(self):
        assert hook_chars("\ud83d") == 1
        self._check(clamp_hook_text("\ud83d" + "a" * 20_000))

    @pytest.mark.parametrize("module", [hook_cli, m])
    def test_both_entry_points_clamp_both_output_shapes(self, module, capsys):
        module._emit_hook_context("PreToolUse", "d" * 20_000)
        context = json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]
        self._check(context)
        module._emit_hook_plain_text("e" * 20_000)
        self._check(capsys.readouterr().out.rstrip("\n"))


# --- config, REST, write-time warning ---------------------------------------


class TestConfigValidation:
    PREFIX = hook_chars(hook_prefix())

    def test_shipped_value_is_valid(self):
        assert HOOKS_SESSION_START_MAX_CHARS == 6000
        assert validate_session_start_max_chars(6000, self.PREFIX) == 6000

    @pytest.mark.parametrize("value", [499, 0, -1])
    def test_too_small(self, value):
        with pytest.raises(ValueError, match="at least 500"):
            validate_session_start_max_chars(value, self.PREFIX)

    def test_ceiling(self):
        top = HOOK_CONTEXT_CHAR_LIMIT - self.PREFIX
        assert validate_session_start_max_chars(top, self.PREFIX) == top
        with pytest.raises(ValueError, match="exceeds the hook limit"):
            validate_session_start_max_chars(top + 1, self.PREFIX)


@pytest.fixture
def client(tmp_path):
    svc = make_service(tmp_path / "ws")
    from api import app
    prior = getattr(app.state, "service", None)
    with patch("app.service.VectrService", return_value=svc):
        with TestClient(app, raise_server_exceptions=True) as c:
            app.state.service = svc
            try:
                yield c, svc
            finally:
                app.state.service = prior


class TestRest:
    @pytest.mark.parametrize("value", [0, -1])
    def test_max_chars_must_be_positive(self, client, value):
        assert client[0].post("/v1/recall", json={"boot": True, "max_chars": value}).status_code == 422

    def test_boot_honours_max_chars(self, client):
        c, svc = client
        seed_large(svc)
        notes = c.post("/v1/recall", json={"boot": True, "max_chars": 900}).json()["notes"]
        assert 0 < hook_chars(notes) <= 900
        assert _pointer_count(notes) is not None
        roomy = c.post("/v1/recall", json={"boot": True, "max_chars": 50_000}).json()["notes"]
        assert hook_chars(roomy) <= HOOKS_SESSION_START_MAX_CHARS

    def test_boot_without_hook_fields_is_not_character_bounded(self, client):
        c, svc = client
        seed_large(svc)
        notes = c.post("/v1/recall", json={"boot": True}).json()["notes"]
        assert hook_chars(notes) > HOOK_CONTEXT_CHAR_LIMIT


class TestDirectiveBudgetWarning:
    WARNING = re.compile(
        r"Directives now render to (\d+) characters; the session-start budget is 6000\. Older and "
        r"lower-priority directives will arrive as titles or behind a pointer to "
        r"vectr_recall\(boot=true\)\.")

    def _fill(self, svc, count=5):
        for i in range(count):
            svc.remember(f"Rule {i}: " + "word " * 300, kind="directive")

    def test_rest_field_and_the_note_is_stored(self, client):
        c, svc = client
        first = c.post("/v1/remember", json={"content": "Never push to main.", "kind": "directive"}).json()
        assert first["budget_warning"] is None
        self._fill(svc)
        second = c.post("/v1/remember", json={"content": "Always run the linter.", "kind": "directive"}).json()
        size = int(self.WARNING.fullmatch(second["budget_warning"]).group(1))
        assert size > HOOKS_SESSION_START_MAX_CHARS
        assert svc.get_note(second["note_id"]).content == "Always run the linter."

    def test_reported_size_is_what_the_directives_render_to(self, client):
        _, svc = client
        self._fill(svc)
        store, ws = svc._context_store, svc._workspace_root
        text, ids = store.fire_and_format(ws, event="session-start")
        assert len(ids) == 5
        assert store.directive_boot_chars(ws) == hook_chars(text)

    def test_other_kinds_never_warn(self, client):
        c, svc = client
        self._fill(svc)
        out = c.post("/v1/remember", json={"content": "a finding", "kind": "finding"}).json()
        assert out["budget_warning"] is None

    def test_mcp_response(self, client):
        c, svc = client

        def remember(content):
            reply = c.post("/mcp", json={
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "vectr_remember", "arguments": {"content": content, "kind": "directive"}},
            }).json()
            return reply["result"]["content"][0]["text"]

        assert not self.WARNING.search(remember("Never push to main."))
        self._fill(svc)
        assert self.WARNING.search(remember("Always run the linter."))

    def test_a_failed_check_never_fails_the_write(self, client):
        c, svc = client
        with patch.object(svc._context_store, "directive_boot_chars", side_effect=RuntimeError):
            reply = c.post("/v1/remember", json={"content": "Never push to main.", "kind": "directive"})
        assert reply.status_code == 200 and reply.json()["budget_warning"] is None

    @pytest.mark.parametrize("warning", [None, "Directives now render to 7000 characters; ..."])
    def test_cli_prints_the_field(self, warning, capsys):
        class _Resp:
            def raise_for_status(self): pass
            def json(self): return {"message": "Stored note #1.", "budget_warning": warning}
        args = argparse.Namespace(path="/p", port=8799, content="x", priority="high", kind="directive",
                                  tags=None, title=None, agent=None)
        with patch("httpx.post", return_value=_Resp()), \
             patch.object(m, "_get_port_for_workspace", return_value=8799), \
             patch.object(m, "_check_version_skew"), \
             patch.object(m, "_resolve_hook_instance", return_value=None):
            m.cmd_remember(args)
        assert capsys.readouterr().out == "Stored note #1.\n" + (f"{warning}\n" if warning else "")
