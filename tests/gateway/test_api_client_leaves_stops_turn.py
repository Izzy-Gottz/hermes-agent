"""Closing a streamed chat completion is that client's Stop, under session authority too.

An admission outlives its observer. Until 2026-11-29 that was also true of a client that sent no
Idempotency-Key, which can never ask for the turn again: it pressed Stop, its stream closed, and the
turn went on using the person's browser, with their next message queued behind it."""
import asyncio
import json
import threading

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway import session_api_turn
from gateway.session_contract import SessionRef
from tests.fixtures.storage_holder import raw_holder


class Agent:
    def __init__(self):
        self.stopped = threading.Event()

    def interrupt(self, message=None, **kwargs):
        self.stopped.set()

    def clear_interrupt(self):
        self.stopped.clear()


class Turns:
    """Turns that run until they are stopped (``work``) or at once (anything else)."""

    def __init__(self, owner):
        self.owner, self.log, self.agents = owner, [], {}
        self.adopt = asyncio.Event()
        self.adopt.set()
        self.end = asyncio.Event()      # a stopped turn's last tool has ended
        self.end.set()
        self.release = asyncio.Event()  # a turn nobody stops
        owner.runner._handle_message = self.handle
        owner.runner._cached_agent_for = lambda key: None

    async def handle(self, event):
        from gateway.session_results import execution_result
        self.log.append('start ' + event.text)
        agent = self.agents[event.text] = Agent()
        if event.text.startswith('work'):
            await self.adopt.wait()
            self.owner.adopt_agent('chat', self.owner.executing['chat'], agent)
            while not (agent.stopped.is_set() or self.release.is_set()):
                await asyncio.sleep(0.01)
            await self.end.wait()
        self.log.append('end ' + event.text)
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'


@pytest.fixture
def turns(owner):
    return Turns(owner)


class RealServer(TestServer):
    """Served the way the gateway serves it (``web.AppRunner(app)``). ``TestServer`` alone cancels a
    handler whose client left; the gateway never does, and learns it from its own watcher."""

    async def _make_runner(self, **kwargs):
        kwargs['handler_cancellation'] = False
        return await super()._make_runner(**kwargs)


@pytest.fixture
def client(api, turns, monkeypatch):
    # Signing in is not what is tested here, so no key is made up for it: the check lets everyone in.
    monkeypatch.setattr(api, '_check_auth', lambda request: None)
    monkeypatch.setattr(api, '_expected_api_key', lambda: '')
    monkeypatch.setattr(api, '_api_key', True)  # only "is a key set?", which a named session needs
    app = web.Application()
    app.router.add_post('/v1/chat/completions', api._handle_chat_completions)
    return lambda: TestClient(RealServer(app))


async def ask(http, text, **headers):
    return await http.post(
        '/v1/chat/completions', json={'messages': [{'role': 'user', 'content': text}], 'stream': True},
        headers={'X-Hermes-Session-Id': 'chat', **headers})


async def until(check, seconds=10):
    for _ in range(int(seconds / 0.02)):
        if check():
            return
        await asyncio.sleep(0.02)
    raise AssertionError('never happened')


def statuses(owner):
    rows = raw_holder(owner.persistence)._read_all(
        "SELECT status, outcome FROM session_admissions WHERE principal_id='api'", ())
    return [(row['status'], row['outcome']) for row in rows]


@pytest.mark.asyncio
async def test_closing_the_stream_stops_the_turn_and_the_next_message_waits_for_it(client, turns):
    turns.end.clear()
    async with client() as http:
        first = await ask(http, 'work')
        await until(lambda: 'work' in turns.agents)
        first.close()
        await until(lambda: turns.agents['work'].stopped.is_set())
        second = asyncio.ensure_future(ask(http, 'next'))
        await asyncio.sleep(0.3)
        assert turns.log == ['start work'], 'the next message ran beside work that had not ended'
        turns.end.set()
        assert 'ok' in await (await second).text()
    assert turns.log == ['start work', 'end work', 'start next', 'end next']
    assert not turns.agents['next'].stopped.is_set()


@pytest.mark.asyncio
async def test_a_message_stopped_while_it_waits_never_runs_and_leaves_the_one_ahead_alone(client, turns, owner):
    async with client() as http:
        ahead = await ask(http, 'work ahead')
        await until(lambda: 'work ahead' in turns.agents)
        waiting = await ask(http, 'work never')
        await until(lambda: len(statuses(owner)) == 2)
        waiting.close()
        await until(lambda: ('terminal', 'cancelled') in statuses(owner))
        assert not turns.agents['work ahead'].stopped.is_set()
        turns.release.set()
        assert 'ok' in await ahead.text()
    assert turns.log == ['start work ahead', 'end work ahead']


@pytest.mark.asyncio
async def test_a_stop_before_the_turn_has_its_agent_reaches_that_agent(client, turns, owner):
    turns.adopt.clear()
    async with client() as http:
        response = await ask(http, 'work')
        await until(lambda: 'work' in turns.agents)
        response.close()
        await until(lambda: owner.pending_stops.get('chat') is not None)
        turns.adopt.set()
        await until(lambda: turns.agents['work'].stopped.is_set())
        await until(lambda: 'end work' in turns.log)


@pytest.mark.asyncio
@pytest.mark.parametrize('leaves', [True, False])
async def test_only_a_stopped_turns_own_background_processes_end(client, turns, monkeypatch, leaves):
    from terminal_backends.process_registry import process_registry
    ended = []
    monkeypatch.setattr(process_registry, 'kill_started_since',
                        lambda task_id, baseline, *, source: ended.append((task_id, baseline)) or 1)
    async with client() as http:
        response = await ask(http, 'work')
        await until(lambda: 'work' in turns.agents and 'chat' in turns.owner.adopted)
        agent = turns.agents['work']
        agent._gateway_turn_process_task_id, agent._gateway_turn_process_baseline = 'chat', frozenset({'older'})
        if leaves:
            response.close()
            await until(lambda: ended)
        else:
            turns.release.set()
            await response.text()
            await asyncio.sleep(0.3)
    assert ended == ([('chat', frozenset({'older'}))] if leaves else [])


@pytest.mark.asyncio
async def test_a_newer_turns_processes_are_left_alone(client, turns, monkeypatch):
    from terminal_backends.process_registry import process_registry
    ended = []
    monkeypatch.setattr(process_registry, 'kill_started_since',
                        lambda *a, **k: ended.append(a) or 1)
    async with client() as http:
        response = await ask(http, 'work')
        await until(lambda: 'work' in turns.agents and 'chat' in turns.owner.adopted)
        agent, generation = turns.agents['work'], turns.owner.executing['chat']
        agent._gateway_turn_process_task_id, agent._gateway_turn_process_baseline = 'chat', frozenset()
        ref = SessionRef(turns.owner.profile_id, 'chat')
        assert session_api_turn._turn_process_reaper(turns.owner, ref, generation + 1) is None
        reaper = session_api_turn._turn_process_reaper(turns.owner, ref, generation)
        with monkeypatch.context() as newer:
            newer.setitem(turns.owner.executing, 'chat', generation + 1)
            reaper.start()
            reaper.join(5)
        assert not reaper.is_alive() and not ended
        turns.release.set()
        await response.text()


@pytest.mark.asyncio
async def test_a_client_that_can_ask_again_keeps_its_turn(client, turns):
    async with client() as http:
        response = await ask(http, 'work', **{'Idempotency-Key': 'mine'})
        await until(lambda: 'work' in turns.agents)
        response.close()
        await asyncio.sleep(0.6)
        assert not turns.agents['work'].stopped.is_set()
        turns.release.set()
        await until(lambda: 'end work' in turns.log)


async def _run(api, agent_ref, text='work'):
    return await session_api_turn.run_api_turn(
        api, session_id='chat', user_message=text, conversation_history=[],
        agent_ref=agent_ref, stop_when_client_leaves=True)


@pytest.mark.asyncio
async def test_a_cancel_that_is_not_the_client_leaving_stops_nothing(api, turns):
    """What a draining gateway does to its handlers."""
    task = asyncio.ensure_future(_run(api, [None]))
    await until(lambda: 'work' in turns.agents)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.3)
    assert not turns.agents['work'].stopped.is_set()
    turns.release.set()
    await until(lambda: 'end work' in turns.log)


@pytest.mark.parametrize('left', [True, False])
@pytest.mark.asyncio
async def test_leaving_while_the_message_is_being_saved(api, turns, owner, monkeypatch, left):
    saving, go = threading.Event(), threading.Event()
    admissions = type(owner.persistence.admissions)
    real = admissions.admit

    def admit(self, **kwargs):
        saving.set()
        assert go.wait(10)
        return real(self, **kwargs)
    monkeypatch.setattr(admissions, 'admit', admit)
    agent_ref = [None]
    task = asyncio.ensure_future(_run(api, agent_ref, 'hello'))
    await until(saving.is_set)
    if left:
        agent_ref.append('SSE client disconnected')
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    go.set()
    await until(lambda: [s for s, _ in statuses(owner)] == ['terminal'])
    assert turns.log == ([] if left else ['start hello', 'end hello'])


@pytest.mark.asyncio
async def test_a_busy_store_only_delays_the_stop(api, turns, owner, monkeypatch):
    from persistence import STORE_FAILURES
    real, refused = owner.interrupt, []

    async def interrupt(*args):
        if len(refused) < 2:
            refused.append(1)
            raise STORE_FAILURES[0]('database is locked')
        return await real(*args)
    monkeypatch.setattr(owner, 'interrupt', interrupt)
    agent_ref = [None]
    task = asyncio.ensure_future(_run(api, agent_ref))
    await until(lambda: 'work' in turns.agents)
    agent_ref.append('SSE client disconnected')
    task.cancel()
    await until(lambda: turns.agents['work'].stopped.is_set())
    assert len(refused) == 2


@pytest.mark.asyncio
async def test_a_turn_already_over_or_a_session_gone_ends_the_attempt(api, turns, owner):
    admitted = session_api_turn.admit_api_turn(api, session_id='chat', user_message='hello',
                                               conversation_history=[])
    _, ref, row = admitted
    await asyncio.wait_for(session_api_turn.observe_api_turn(admitted), 10)
    await asyncio.wait_for(session_api_turn.stop_left_turn(owner, ref, row['admission_id']), 5)
    await asyncio.wait_for(
        session_api_turn.stop_left_turn(owner, SessionRef(ref.profile_id, 'no-such'), 'no-such'), 5)
    assert json.dumps(turns.log) == '["start hello", "end hello"]'
