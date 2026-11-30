"""A made-up ``claude`` for ``api_stop_peer.py``. Its tool server is Hermes' real one, started from the
``--mcp-config`` Hermes wrote. Asked for WORK it runs one long command there. Told to stop, it ends its turn
and leaves the command alone, so only Hermes can end it. It has no sign-in and calls no model."""
import json
import os
import subprocess
import sys
import threading

write_lock = threading.Lock()


def emit(obj):
    with write_lock:
        sys.stdout.write(json.dumps(obj) + '\n')
        sys.stdout.flush()


def result(text):
    emit({'type': 'result', 'subtype': 'success', 'is_error': False, 'result': text, 'session_id': 'stop-fake',
          'num_turns': 1, 'usage': {'input_tokens': 1, 'output_tokens': 1}, 'total_cost_usd': 0.0,
          'modelUsage': {'claude-fake': {'contextWindow': 200000}}})


def say(text):
    emit({'type': 'assistant', 'session_id': 'stop-fake',
          'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': text}]}})
    result(text)


class Tools:
    def __init__(self, path):
        with open(path, encoding='utf-8') as fh:
            spec = json.load(fh)['mcpServers']['hermes-tools']
        self.proc = subprocess.Popen([spec['command'], *spec['args']], cwd=spec.get('cwd'), text=True,
                                     env={**os.environ, **spec['env']}, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.send('initialize', 1, {'protocolVersion': '2025-06-18', 'capabilities': {},
                                    'clientInfo': {'name': 'stop-fake', 'version': '0'}})
        assert json.loads(self.proc.stdout.readline())['id'] == 1
        self.send('notifications/initialized')

    def send(self, method, id=None, params=None):
        msg = {'jsonrpc': '2.0', 'method': method, **({'id': id} if id else {}), **({'params': params} if params else {})}
        self.proc.stdin.write(json.dumps(msg) + '\n')
        self.proc.stdin.flush()


def main():
    argv = sys.argv[1:]
    tools, inited = None, False
    for raw in sys.stdin:
        msg = json.loads(raw)
        if msg.get('type') == 'control_request':
            request = msg['request']
            answer = {'applied': {'effort': 'medium'}, 'effective': {}} if request['subtype'] == 'get_settings' else {}
            emit({'type': 'control_response', 'response': {
                'subtype': 'success', 'request_id': msg['request_id'], 'response': answer}})
            if request['subtype'] == 'interrupt':
                result('interrupted')
            continue
        if msg.get('type') != 'user':
            continue
        if not inited:
            inited = True
            emit({'type': 'system', 'subtype': 'init', 'session_id': 'stop-fake', 'tools': [], 'model': 'claude-fake',
                  'mcp_servers': [{'name': 'hermes-tools', 'status': 'connected'}], 'permissionMode': 'acceptEdits'})
        content = msg['message']['content']
        text = content if isinstance(content, str) else ''.join(b.get('text', '') for b in content)
        with open(os.environ['STOP_INBOX'], 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(text) + '\n')
        if 'WORK' not in text:
            say('ANSWERED')
            continue
        tools = tools or Tools(argv[argv.index('--mcp-config') + 1])
        call = {'command': os.environ['STOP_COMMAND'], 'timeout': 120}
        emit({'type': 'assistant', 'message': {'role': 'assistant', 'content': [
            {'type': 'tool_use', 'id': 'toolu_work', 'name': 'mcp__hermes-tools__terminal', 'input': call}]}})
        tools.send('tools/call', 2, {'name': 'terminal', 'arguments': call})


if __name__ == '__main__':
    main()
