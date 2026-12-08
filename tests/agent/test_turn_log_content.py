"""(fork) Nothing a person or a parent agent wrote reaches an INFO+ record while a real agent runs its turn.

The model is a local HTTP server; the agent, its turn and the delegated helper are real."""

import http.server
import json
import logging
import threading

import pytest

_MARK = "MARKER-7f3a my bank PIN is 4321"


@pytest.fixture
def model_url():
    class Model(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if request.get("stream"):
                chunks = [{"delta": {"role": "assistant", "content": "fine"}, "finish_reason": None},
                          {"delta": {}, "finish_reason": "stop"}]
                body = "".join("data: " + json.dumps({
                    "id": "c", "object": "chat.completion.chunk", "created": 1, "model": "fake-model",
                    "choices": [{"index": 0, **c}]}) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
                kind = "text/event-stream"
            else:
                body = json.dumps({
                    "id": "c", "object": "chat.completion", "created": 1, "model": "fake-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "fine"},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}})
                kind = "application/json"
            self.send_response(200)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(body.encode())))
            self.end_headers()
            self.wfile.write(body.encode())

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


@pytest.fixture
def agent(model_url):
    from run_agent import AIAgent
    agent = AIAgent(api_key="test", base_url=model_url, provider="custom", api_mode="chat_completions",
                    model="fake-model", quiet_mode=True, skip_context_files=True, skip_memory=True,
                    save_trajectories=False, enabled_toolsets=["file"], session_id="log-content", platform="slack")
    yield agent
    agent.close()


def _shared(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]


def _turn_lines(caplog):
    return [m for m in _shared(caplog) if m.startswith("conversation turn: ")]


@pytest.mark.parametrize("message, length", [
    (_MARK, len(_MARK)),
    ([{"type": "text", "text": _MARK}], len(_MARK)),
], ids=["text", "a-list-of-parts"])
def test_a_persons_message(agent, caplog, message, length):
    with caplog.at_level(logging.DEBUG):
        assert agent.run_conversation(message)["final_response"] == "fine"
    assert [line.split(" msg_len=")[1] for line in _turn_lines(caplog)] == [str(length)]
    assert not [m for m in _shared(caplog) if "MARKER-7f3a" in m or "4321" in m]


def test_a_helpers_goal_and_context(agent, caplog):
    from agent.subagents.spawn import delegate_task
    with caplog.at_level(logging.DEBUG):
        out = json.loads(delegate_task(tasks=[{"goal": _MARK, "context": "CONTEXT-" + _MARK}],
                                       background=False, parent_agent=agent))
    assert [r["status"] for r in out["results"]] == ["completed"], out
    assert len(_turn_lines(caplog)) == 1 and " platform=subagent " in _turn_lines(caplog)[0]
    assert not [m for m in _shared(caplog) if "MARKER-7f3a" in m or "4321" in m]
