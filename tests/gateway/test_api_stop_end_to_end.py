"""The person's Stop through the whole gateway: their stream closes while a real command runs.

``test_api_client_leaves_stops_turn.py`` has the cases, on a stand-in agent. This one has the real agent,
its tool loop and a real process: on a model served over HTTP (an API key's or a custom endpoint's shape), and
on a made-up ``claude`` that leaves its command running, under Hermes' real tool server (a Claude plan's)."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("brain", ["http", "claude"])
def test_stop_ends_the_command_and_the_next_message_does_not_carry_it_on(tmp_path, brain):
    repo = Path(__file__).resolve().parents[2]
    home, state = tmp_path / 'home', tmp_path / 'state'
    home.mkdir()
    state.mkdir()
    env = {key: os.environ[key] for key in ('PATH', 'LANG', 'TZ', 'TMPDIR') if key in os.environ}
    env.update(HOME=str(home), HERMES_HOME=str(state), STOP_BRAIN=brain,
               PYTHONPATH=os.pathsep.join([str(repo), os.environ.get('PYTHONPATH', '')]).rstrip(os.pathsep))
    result = subprocess.run([sys.executable, str(Path(__file__).parent / 'fixtures' / 'api_stop_peer.py')],
                            cwd=tmp_path, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                            timeout=200, check=False)
    assert result.returncode == 0, result.stdout[-3000:] + '\n' + result.stderr[-6000:]
    assert json.loads((state / 'receipt.json').read_text())['rows'] == 2
