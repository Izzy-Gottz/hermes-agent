"""Stop, end to end: a real HTTP client, gateway, agent and terminal command. Only the model is made up:
asked for WORK it runs one long command, asked for anything else it answers. ``STOP_BRAIN=claude`` uses
``stop_claude_cli.py`` as the ``claude`` program, with Hermes' real tool server under it."""
import asyncio
import json
import os
from pathlib import Path
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tests.waiting import async_wait_until

HOME = Path(os.environ['HERMES_HOME'])
BEATS = HOME / 'beats'
INBOX = HOME / 'inbox'
CLAUDE = os.environ.get('STOP_BRAIN') == 'claude'
# It ignores the signals an orphaned command gets, so that only being stopped ends it.
COMMAND = f'trap "" PIPE TERM HUP; for n in $(seq 600); do echo x >> "{BEATS}"; sleep 0.1; done'


class Model(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps({'data': [{'id': 'local-wire-stub', 'object': 'model'}]}).encode())

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = request.get('messages', [])
        self.server.requests.append(messages)
        last = messages[-1] if messages else {}
        if last.get('role') == 'user' and 'WORK' in json.dumps(last.get('content')):
            delta = {'role': 'assistant', 'content': None, 'tool_calls': [{
                'index': 0, 'id': 'call_work', 'type': 'function',
                'function': {'name': 'terminal', 'arguments': json.dumps({'command': COMMAND, 'timeout': 120})}}]}
            finish = 'tool_calls'
        else:
            delta, finish = {'role': 'assistant', 'content': 'ANSWERED'}, 'stop'
        base = {'id': 'chatcmpl-local', 'model': 'local-wire-stub', 'created': 1}
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream' if request.get('stream') else 'application/json')
        self.end_headers()
        if request.get('stream'):
            for part, end in [(delta, None), ({}, finish)]:
                self.wfile.write(('data: ' + json.dumps({**base, 'object': 'chat.completion.chunk', 'choices': [
                    {'index': 0, 'delta': part, 'finish_reason': end}]}) + '\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')
        else:
            self.wfile.write(json.dumps({**base, 'object': 'chat.completion', 'choices': [
                {'index': 0, 'message': delta, 'finish_reason': finish}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}).encode())


def beats():
    return BEATS.stat().st_size if BEATS.exists() else 0


async def probe(model):
    import aiohttp
    from aiohttp import web
    from gateway.config import Platform, PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import GatewayRunner
    from gateway.session_authority import admission_row, initialize_session_authority

    runner = GatewayRunner()
    await initialize_session_authority(runner, profile_id='default', instance_id='stop-peer')
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter.gateway_runner = runner
    adapter.set_message_handler(runner._handle_message)
    runner.adapters[Platform.API_SERVER] = adapter
    # Signing in is not what is tested here, so no key is made up for it: the check lets everyone in.
    adapter._check_auth = lambda request: None
    adapter._expected_api_key = lambda: ''
    adapter._api_key = True  # only "is a key set?", which a named session needs
    app = web.Application()
    app.router.add_post('/v1/chat/completions', adapter._handle_chat_completions)
    server = web.AppRunner(app)  # as the gateway serves it: a client that leaves cancels no handler
    await server.setup()
    site = web.TCPSite(server, '127.0.0.1', 0)
    await site.start()
    url = f'http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1/chat/completions'
    authority = runner.session_authority

    def rows():
        return [admission_row(r) for r in authority.persistence.admissions.list(session_id='chat', pending_only=False)]

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as http:
        def ask(text):
            return http.post(url, headers={'X-Hermes-Session-Id': 'chat'},
                             json={'messages': [{'role': 'user', 'content': text}], 'stream': True})
        first = await ask('WORK')
        assert first.status == 200, await first.text()
        await async_wait_until(lambda: beats() > 6, timeout=60, what='the command to run')
        first.close()  # the app's Stop
        async with ask('NEXT') as response:  # sent at once, as a person does
            text = await response.text()
            at_answer = beats()
        assert response.status == 200 and 'ANSWERED' in text, text
        await asyncio.sleep(1.5)
        assert beats() == at_answer, 'the stopped command was still running when the next message was answered'
    await server.cleanup()

    if CLAUDE:
        asked = [json.loads(line) for line in INBOX.read_text().splitlines()]
        assert sum('WORK' in text for text in asked) == 1, ('the stopped message was sent again', asked)
        assert not model.requests, ('the claude route asked another model', model.requests)
    else:
        chats = [m for m in model.requests if any('WORK' in json.dumps(x.get('content')) for x in m)]
        before_next = [m for m in chats if not any('NEXT' in json.dumps(x.get('content')) for x in m)]
        assert len(before_next) == 1, ('the stopped message asked the model again', before_next)
    assert all(r['status'] == 'terminal' for r in rows()) and len(rows()) == 2, rows()
    (HOME / 'receipt.json').write_text(json.dumps({'beats': at_answer, 'rows': len(rows())}))


if __name__ == '__main__':
    model = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    model.requests = []
    threading.Thread(target=model.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{model.server_port}/v1'
    if CLAUDE:
        from agent.transports import claude_code_session
        # No sign-in, real or made up: the stand-in needs none.
        claude_code_session.resolve_oauth_token = lambda env_var: ''
        program = HOME / 'claude'
        program.write_text(f'#!{sys.executable}\n' + (Path(__file__).parent / 'stop_claude_cli.py').read_text())
        program.chmod(0o755)
        os.environ.update(STOP_INBOX=str(INBOX), STOP_COMMAND=COMMAND)
        brain = ('model:\n  default: claude-fake\n  provider: claude-code-cli\n'
                 f'claude_code:\n  binary: {json.dumps(str(program))}\n')
    else:
        brain = f'model:\n  default: local-wire-stub\n  provider: custom\n  base_url: {base}\n'
    (HOME / 'config.yaml').write_text(
        brain +
        f'auxiliary:\n  title_generation:\n    enabled: false\nterminal:\n  cwd: {HOME}\n')
    code = 0
    try:
        asyncio.run(probe(model))
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        model.shutdown()
        model.server_close()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
