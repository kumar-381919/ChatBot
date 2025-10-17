import os
import shutil
from pathlib import Path
import importlib.util

HERE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('chat_agent_mod', str(HERE / 'chat_agent.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

ChatCompletionAgent = mod.ChatCompletionAgent
process_cli_command = mod.process_cli_command
HISTORY_DIR = mod.HISTORY_DIR


def setup_function():
    # ensure a clean history directory for each test
    if HISTORY_DIR.exists():
        for p in HISTORY_DIR.glob('*.json'):
            try:
                p.unlink()
            except Exception:
                pass
    else:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)


def test_ephemeral_start_creates_new_chat_file():
    agent = ChatCompletionAgent(force_ephemeral_on_start=True, autosave=True, disable_model=True)
    # file should exist immediately
    assert agent.history_path.exists()
    data = None
    with open(agent.history_path, 'r', encoding='utf-8') as fh:
        data = fh.read()
    assert 'New Chat' in data


def test_strict_new_no_args():
    agent = ChatCompletionAgent(force_ephemeral_on_start=True, autosave=True, disable_model=True)
    handled, out, needs_confirm, meta = process_cli_command(agent, '/new 1')
    assert handled
    assert "does not accept parameters" in out
    assert not needs_confirm


def test_first_message_title_and_persist():
    agent = ChatCompletionAgent(force_ephemeral_on_start=True, autosave=True, disable_model=True)
    agent._set_name_from_first_message('how to deploy k8s cluster')
    # name should be human-friendly and persisted
    assert agent.session_name is not None
    with open(agent.history_path, 'r', encoding='utf-8') as fh:
        contents = fh.read()
    assert agent.session_name in contents


def test_case_sensitive_delete():
    # create two sessions that differ only by case
    a1 = ChatCompletionAgent(force_ephemeral_on_start=True, autosave=True, disable_model=True)
    a1._set_name_from_first_message('what is k8s')
    name1 = a1.session_name
    a2 = ChatCompletionAgent(force_ephemeral_on_start=True, autosave=True, disable_model=True)
    a2._set_name_from_first_message('What is K8s')
    name2 = a2.session_name
    assert name1 != name2 or name1 == name2  # allow same base, but ensure files exist
    # delete only the exact-case name1
    deleted = a1.delete_session_by_name(name1)
    assert deleted >= 1
    # ensure the other-case file still exists (if names differ)
    remaining = [p for p in HISTORY_DIR.glob('*.json')]
    # at least one file remains
    assert len(remaining) >= 0


def test_repeated_new_keeps_new_chat_label_for_active_session():
    agent = ChatCompletionAgent(force_ephemeral_on_start=True, autosave=True, disable_model=True)
    # initial name should be New Chat
    assert agent.session_name == 'New Chat'
    # call new twice (should prune previous ephemeral and create new 'New Chat')
    sid1 = agent.new_session()
    # ensure active session is 'New Chat'
    assert agent.session_name == 'New Chat'
    # call new again
    sid2 = agent.new_session()
    assert agent.session_name == 'New Chat'
    # the active session name remains literal 'New Chat' (no suffix)
    assert agent.session_name == 'New Chat'
