"""Chat completion agent using LangChain and Azure OpenAI.

This module exposes ChatCompletionAgent which wraps LangChain's
AzureChatOpenAI model and provides a simple CLI for testing.

Environment variables expected:
  - AZURE_OPENAI_API_KEY
  - AZURE_OPENAI_ENDPOINT (e.g. https://your-resource.openai.azure.com/)
  - AZURE_OPENAI_DEPLOYMENT (deployment name for chat/completions)
  - AZURE_OPENAI_API_VERSION (optional, default: 2023-05-15)

Save this file and run it with Python to use the interactive CLI.
"""

from __future__ import annotations

import json
import os
import logging
import time
import uuid
from pathlib import Path
from typing import Optional
import importlib

# basic logger needed early because _load_env_file logs during import
LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


# Load a simple .env-style file from the project root if present. Many users
# add a .env but forget to actually load it; avoid adding a dependency by
# parsing a basic key=value format ourselves. This runs at import time so
# subsequent os.getenv(...) calls see the values.
def _load_env_file():
	# search order: explicit env var -> cwd -> package dir -> project root -> user home
	candidates = []
	# allow overriding path from environment
	explicit = os.environ.get('ENV_PATH') or os.environ.get('AZURE_ENV_FILE')
	if explicit:
		candidates.append(Path(explicit))
	# current working directory
	candidates.append(Path.cwd() / '.env')
	candidates.append(Path.cwd() / 'env')
	# Chat Agent package dir (same folder as this file)
	candidates.append(Path(__file__).resolve().parent / '.env')
	candidates.append(Path(__file__).resolve().parent / 'env')
	# project root (two levels up)
	candidates.append(Path(__file__).resolve().parent.parent / '.env')
	candidates.append(Path(__file__).resolve().parent.parent / 'env')
	candidates.append(Path(__file__).resolve().parent.parent / '.env.local')
	candidates.append(Path(__file__).resolve().parent.parent / 'azure.env')
	# user home
	candidates.append(Path.home() / '.env')
	for p in candidates:
		try:
			if not p.exists():
				continue
			loaded = 0
			with open(p, 'r', encoding='utf-8') as fh:
				for ln in fh:
					line = ln.strip()
					if not line or line.startswith('#'):
						continue
					# support KEY=VALUE and export KEY=VALUE
					if line.startswith('export '):
						line = line[len('export '):].strip()
					if '=' not in line:
						continue
					k, v = line.split('=', 1)
					k = k.strip()
					v = v.strip().strip('"').strip("'")
					# don't override existing env vars; respect already exported ones
					if k and os.environ.get(k) is None:
						os.environ[k] = v
						loaded += 1
			if loaded:
				LOGGER.info('Loaded %d values from %s', loaded, p)
			return
		except Exception:
			# swallow errors — loader is best-effort
			LOGGER.exception('Failed to load env file %s', p)


# Attempt to load env file early
_load_env_file()

# Normalize alternate env var names that users sometimes put in .env files.
# In particular some guides use AZURE_OPENAI_DEPLOYMENT_NAME while the
# code expects AZURE_OPENAI_DEPLOYMENT — map the former to the latter if set.
if os.environ.get('AZURE_OPENAI_DEPLOYMENT') is None and os.environ.get('AZURE_OPENAI_DEPLOYMENT_NAME'):
	os.environ['AZURE_OPENAI_DEPLOYMENT'] = os.environ.get('AZURE_OPENAI_DEPLOYMENT_NAME')

# Try importing AzureChatOpenAI from common locations
try:
	# newer layout in some langchain-community packages
	from langchain_community.chat_models import AzureChatOpenAI  # type: ignore
except Exception:
	try:
		from langchain_openai import AzureChatOpenAI  # type: ignore
	except Exception:
		AzureChatOpenAI = None  # type: ignore


# LangChain has changed internal module layout across versions. Try a few
# known module paths for the message classes, then fall back to lightweight
# local message objects for environments without LangChain.
_MSG_CANDIDATES = [
	"langchain.schema",
	"langchain.schema.messages",
	"langchain_core.schema",
	"langchain.core.schema",
	"langchain.schema._message",
]

SystemMessage = HumanMessage = AIMessage = None
for modname in _MSG_CANDIDATES:
	try:
		mod = importlib.import_module(modname)
		# try attributes commonly used across versions
		if hasattr(mod, "SystemMessage") and hasattr(mod, "HumanMessage") and hasattr(mod, "AIMessage"):
			SystemMessage = getattr(mod, "SystemMessage")
			HumanMessage = getattr(mod, "HumanMessage")
			AIMessage = getattr(mod, "AIMessage")
			break
		# sometimes messages live directly under a submodule named 'messages'
		if hasattr(mod, "messages"):
			msgs = getattr(mod, "messages")
			if hasattr(msgs, "SystemMessage") and hasattr(msgs, "HumanMessage") and hasattr(msgs, "AIMessage"):
				SystemMessage = getattr(msgs, "SystemMessage")
				HumanMessage = getattr(msgs, "HumanMessage")
				AIMessage = getattr(msgs, "AIMessage")
				break
	except Exception:
		continue

if SystemMessage is None or HumanMessage is None or AIMessage is None:
	# Fallback lightweight message classes for environments where
	# langchain's message dataclasses are unavailable (useful for tests).
	class _SimpleMessage:
		def __init__(self, content: str):
			self.content = content

	SystemMessage = _SimpleMessage
	HumanMessage = _SimpleMessage
	AIMessage = _SimpleMessage

# location to persist session histories
HISTORY_DIR = Path(__file__).resolve().parent.parent / ".chat_history"
HISTORY_DIR.mkdir(parents=True, exist_ok=True)


class ChatCompletionAgent:
	"""A small wrapper around LangChain's AzureChatOpenAI for chat completions.

	The class is environment-driven and safe for local testing. It returns the
	assistant's reply as plain text.
	"""

	def __init__(
		self,
		api_key: Optional[str] = None,
		api_base: Optional[str] = None,
		deployment_name: Optional[str] = None,
		api_version: Optional[str] = None,
		temperature: float = 0.0,
		max_tokens: int = 512,
		system_prompt: str = "You are a helpful assistant.",
		session_id: Optional[str] = None,
		autosave: bool = True,
		force_ephemeral_on_start: bool = False,
		disable_model: bool = False,
	) -> None:
		api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY")
		api_base = api_base or os.getenv("AZURE_OPENAI_ENDPOINT")
		deployment_name = deployment_name or os.getenv("AZURE_OPENAI_DEPLOYMENT")
		api_version = api_version or os.getenv("AZURE_OPENAI_API_VERSION", "2023-05-15")

		if not api_key or not api_base or not deployment_name:
			raise ValueError(
				"AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_DEPLOYMENT must be set"
			)

		# langchain-community / langchain-openai expect 'azure_endpoint'
		# rather than 'openai_api_base' for Azure deployments. Pass the
		# base endpoint as-is (no extra '/openai' appended) — the underlying
		# client will form the correct request URL for the chosen SDK.
		azure_endpoint = api_base.rstrip('/')

		self.system_prompt = system_prompt

		# session management
		self.session_id = session_id or os.getenv('AZURE_CHAT_SESSION_ID') or f"session-{uuid.uuid4().hex[:8]}"
		self.autosave = autosave
		self.force_ephemeral_on_start = force_ephemeral_on_start
		self.history_path = HISTORY_DIR / f"{self.session_id}.json"

		# For unit tests or offline runs, allow disabling real model instantiation.
		if disable_model:
			class _DummyResult:
				def __init__(self, content):
					self.content = content

			class _DummyModel:
				def __init__(self):
					# provide a deployment_name attribute so logging doesn't break
					self.deployment_name = 'dummy'

				def __call__(self, messages):
					# return a simple canned response echoing the last user message if possible
					try:
						last = [m for m in messages if getattr(m, 'content', None)]
						text = last[-1].content if last else 'Hello from the local demo.'
					except Exception:
						text = 'Hello from the local demo.'
					return _DummyResult(text)

				def stream(self, messages):
					# simple streaming fallback: yield the full reply as one part
					yield _DummyResult(self(messages).content)

			self.model = _DummyModel()
		else:
			# Ensure the AzureChatOpenAI class is available; if not, raise a clear error
			if AzureChatOpenAI is None:
				raise ImportError(
					"AzureChatOpenAI is not available. Install 'langchain' or 'langchain-community' and ensure AzureChatOpenAI is importable."
				)
			self.model = AzureChatOpenAI(
			openai_api_key=api_key,
			azure_endpoint=azure_endpoint,
			deployment_name=deployment_name,
			openai_api_version=api_version,
			temperature=temperature,
			max_tokens=max_tokens,
			)

		# Conversation history: list of langchain Message objects. Start with
		# a system prompt so the assistant has context for the whole session.
		self.history = [SystemMessage(content=self.system_prompt)]
		# human-friendly session name (may be None until first user message)
		self.session_name: Optional[str] = None
		# If we just created a fresh session (no prior history), mark whether it's
		# ephemeral (auto-created after deleting the active session). This flag is
		# managed by delete_session and cleared when the user sends their first
		# message in the session.
		self._ephemeral = False

		# If a persisted history exists, load it to restore context
		if self.history_path.exists():
			try:
				self._load_history()
				LOGGER.info("Loaded existing conversation for session=%s", self.session_id)
				self._ephemeral = False
			except Exception:
				LOGGER.exception("Failed to load history for session %s; starting fresh", self.session_id)
				# If loading fails, keep session_name as None and continue with fresh history
				self.session_name = None
				self._ephemeral = False
		# If session has no human messages and no name, treat it as an uninitialized
		# chat and give it the default display name 'New Chat'. This avoids leaking
		# ids while still providing a sensible UI label.
		if not getattr(self, 'session_name', None):
			# consider uninitialized if history has only the system prompt
			# Prefer isinstance checks to detect human messages across LangChain
			# versions and our lightweight fallback _SimpleMessage alias.
			has_user = any(isinstance(m, HumanMessage) for m in self.history)
			if not has_user:
				# Create a visible, persisted placeholder session right away so the
				# interactive CLI shows it in /list even before the user types.
				self.session_name = 'New Chat'
				# Mark newly-created interactive sessions as ephemeral; they'll be
				# pruned if the user switches away without sending any messages.
				# Respect the 'force_ephemeral_on_start' flag so callers (the CLI)
				# can ensure every run starts ephemeral regardless of existing files.
				self._ephemeral = True if self.force_ephemeral_on_start else True
				# Persist immediately so /list shows the session and its display name.
				if self.autosave and not self.history_path.exists():
					try:
						self._save_history()
					except Exception:
						LOGGER.exception('Failed to persist new interactive session')

	def get_reply(self, user_message: str, system_prompt: str = "You are a helpful assistant.") -> str:
		"""Return assistant reply for a given user message.

		Args:
			user_message: The user's input text.
			system_prompt: Optional system-level instruction.

		Returns:
			The assistant reply as a string.
		"""
		LOGGER.debug("Creating messages for LLM")
		# Backwards-compatible wrapper that performs a single-turn call.
		LOGGER.debug("Single-turn get_reply called; not preserving history")
		messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_message)]
		LOGGER.info("Sending request to Azure OpenAI (deployment=%s)", self.model.deployment_name)
		result = self.model(messages)
		try:
			reply = result.content
		except Exception:
			reply = getattr(result, "content", str(result))
		return reply.strip()

	# Persistence helpers
	def _save_history(self) -> None:
		try:
			serializable = []
			for m in self.history:
				# message objects may be simple dataclasses with 'content' and 'type'
				role = getattr(m, 'type', None) or (m.__class__.__name__)
				serializable.append({'role': role, 'content': getattr(m, 'content', str(m))})
			# If this is an ephemeral uninitialized 'New Chat', always persist the
			# literal display name 'New Chat' (do not add uniqueness suffixes).
			name_to_write = self.session_name
			if getattr(self, '_ephemeral', False) and (self.session_name or '').startswith('New Chat'):
				name_to_write = 'New Chat'
			with open(self.history_path, 'w', encoding='utf-8') as fh:
				json.dump({'session_id': self.session_id, 'name': name_to_write, 'history': serializable, 'saved_at': int(time.time())}, fh, ensure_ascii=False, indent=2)
			LOGGER.debug("Saved history to %s", self.history_path)
		except Exception:
			LOGGER.exception("Failed to save history")

	def _load_history(self) -> None:
		with open(self.history_path, 'r', encoding='utf-8') as fh:
			data = json.load(fh)
		loaded = []
		for item in data.get('history', []):
			role = item.get('role', '')
			content = item.get('content', '')
			# Reconstruct message objects using role hints
			if role.lower().startswith('system'):
				loaded.append(SystemMessage(content=content))
			elif role.lower().startswith('human') or role.lower() == 'humanmessage':
				loaded.append(HumanMessage(content=content))
			else:
				loaded.append(AIMessage(content=content))
		if loaded:
			self.history = loaded
		# restore optional name if present
		name = data.get('name')
		if name:
			self.session_name = name
		else:
			self.session_name = None

	# Session management helpers (list/switch/new)
	def list_sessions(self) -> list:
		"""Return a list of available session ids (most recent first)."""
		files = sorted(HISTORY_DIR.glob('*.json'), key=lambda p: p.stat().st_mtime, reverse=True)
		return [p.stem for p in files]
    
	def list_sessions_info(self) -> list:
		"""Return a list of tuples (session_id, session_name) for available sessions."""
		out = []
		for p in sorted(HISTORY_DIR.glob('*.json'), key=lambda p: p.stat().st_mtime, reverse=True):
			try:
				with open(p, 'r', encoding='utf-8') as fh:
					data = json.load(fh)
					out.append((p.stem, data.get('name')))
			except Exception:
				out.append((p.stem, None))
		return out

	def _find_sessions_by_name(self, name: str) -> list:
		"""Return list of Path objects whose stored name exactly matches the provided name."""
		matches = []
		for p in HISTORY_DIR.glob('*.json'):
			try:
				with open(p, 'r', encoding='utf-8') as fh:
					data = json.load(fh)
					n = data.get('name')
					# Case-sensitive exact match
					if n and isinstance(n, str) and n == name:
						matches.append(p)
			except Exception:
				continue
		return matches

	def _ensure_unique_name(self, desired: str) -> str:
		"""Return a unique session name based on desired by appending ' (n)' if needed."""
		d = desired.strip()
		if not d:
			return d
		# collect existing names (case-insensitive)
		existing = set()
		for p in HISTORY_DIR.glob('*.json'):
			try:
				with open(p, 'r', encoding='utf-8') as fh:
					data = json.load(fh)
					n = data.get('name')
					if n and isinstance(n, str):
						existing.add(n)
			except Exception:
				continue
		base = d
		if d not in existing:
			return d
		# try suffixes
		for i in range(1, 1000):
			cand = f"{base} ({i})"
			if cand not in existing:
				return cand
		# fallback
		return f"{base}-{uuid.uuid4().hex[:6]}"

	def _set_name_from_first_message(self, user_message: str) -> None:
		"""Derive and set a unique session name from the user's first message.

		This sets self.session_name and immediately persists the session metadata
		so the name survives restarts.
		"""
		# Only set if current name is None or the default 'New Chat'
		if getattr(self, 'session_name', None) and self.session_name != 'New Chat':
			return
		import re
		text = user_message.strip()
		# use the first sentence (split on ? ! .) to avoid long bodies
		seg = re.split(r'[\.!?\n]', text, maxsplit=1)[0].strip().lower()
		# remove common leading question phrases
		seg = re.sub(r'^(how to|how do i|how can i|what is|what are|what do|explain|tell me about|give me|describe)\s+', '', seg)
		# strip punctuation
		seg = re.sub(r'[^a-z0-9\s]', ' ', seg)
		words = [w for w in seg.split() if w]
		# remove light stopwords to make the title more informative
		stopwords = set(['the','a','an','to','for','of','in','on','and','or','my','me','i','is','are','do','does','can','should','please'])
		words = [w for w in words if w not in stopwords]
		# prefer 3-6 words; if too short, fall back to the first few original words
		if not words:
			# fallback: use first up to 4 words of original (cleaned)
			orig = re.sub(r'[^a-z0-9\s]', ' ', text.lower()).split()
			cand = orig[:4]
		else:
			cand = words[:6]
		# Title-case and clean repeated whitespace
		name = ' '.join(cand).strip()
		name = re.sub(r'\s+', ' ', name).strip()
		if name:
			name = name.title()
		else:
			name = 'New Chat'
		# ensure uniqueness and persist
		name = self._ensure_unique_name(name)
		self.session_name = name
		if self.autosave:
			try:
				self._save_history()
			except Exception:
				LOGGER.exception('Failed to save session after naming')

	def delete_session_by_name(self, name: str) -> int:
		"""Delete all saved session files that match the display name (case-insensitive).
		Returns the number of files deleted.
		"""
		matches = self._find_sessions_by_name(name)
		if not matches:
			return 0
		# sort so we delete the most recent first (not strictly required)
		matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
		deleted = 0
		active_deleted = False
		for p in matches:
			chosen = p.stem
			try:
				p.unlink()
			except Exception:
				LOGGER.exception("Failed to delete session file %s", p)
				continue
			LOGGER.info("Deleted session file %s", p)
			deleted += 1
			if chosen == self.session_id:
				active_deleted = True
		# If we deleted the active session, reset into a new ephemeral session
		if active_deleted:
			# create a fresh ephemeral session and name it 'New Chat'
			self.session_id = f"session-{uuid.uuid4().hex[:8]}"
			self.history_path = HISTORY_DIR / f"{self.session_id}.json"
			self.history = [SystemMessage(content=self.system_prompt)]
			self._ephemeral = True
			self.session_name = 'New Chat'
			if self.autosave:
				self._save_history()
		return deleted

	def _resolve_session_file(self, session_id: str):
		"""Return a Path to a matching session file (best match) or None.

		This supports full ids like 'session-3c07ee42' or short suffixes like '3c07ee42'.
		If multiple candidates match the suffix, the most recent file is returned.
		"""
		# direct full-name match
		if session_id.startswith('session-'):
			p = HISTORY_DIR / f"{session_id}.json"
			if p.exists():
				return p

		# suffix match
		candidates = [p for p in HISTORY_DIR.glob('*.json') if p.stem.endswith(session_id)]
		if not candidates:
			return None
		candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
		return candidates[0]

	def delete_session(self, session_id: str) -> bool:
		"""Delete a saved session file by id or suffix. Returns True if deleted."""
		# Try id/suffix resolution first
		p = self._resolve_session_file(session_id)
		# If not found, try exact name match
		if p is None:
			name_matches = self._find_sessions_by_name(session_id)
			if name_matches:
				# pick most recent if multiple
				name_matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
				p = name_matches[0]
		if p is None:
			return False
		chosen = p.stem
		# If deleting the currently active session, clear in-memory history and create a fresh session
		try:
			p.unlink()
		except Exception:
			LOGGER.exception("Failed to delete session file %s", p)
			return False
		LOGGER.info("Deleted session file %s", p)
		if chosen == self.session_id:
			# create a fresh ephemeral session and name it 'New Chat'
			self.session_id = f"session-{uuid.uuid4().hex[:8]}"
			self.history_path = HISTORY_DIR / f"{self.session_id}.json"
			self.history = [SystemMessage(content=self.system_prompt)]
			self._ephemeral = True
			self.session_name = 'New Chat'
			if self.autosave:
				self._save_history()
		return True

	def rename_session(self, old_name: str, new_name: str) -> int:
		"""Rename saved session(s) with exact case-sensitive old_name to new_name.

		Returns the number of files renamed.
		"""
		matches = self._find_sessions_by_name(old_name)
		if not matches:
			return 0
		renamed = 0
		for p in matches:
			try:
				with open(p, 'r', encoding='utf-8') as fh:
					data = json.load(fh)
				data['name'] = new_name
				with open(p, 'w', encoding='utf-8') as fh:
					json.dump(data, fh, ensure_ascii=False, indent=2)
				renamed += 1
			except Exception:
				LOGGER.exception('Failed to rename session file %s', p)
		# If current active session had this name, update it
		if self.session_name == old_name:
			self.session_name = new_name
			if self.autosave:
				try:
					self._save_history()
				except Exception:
					LOGGER.exception('Failed to save history after renaming active session')
		return renamed

	def _maybe_prune_ephemeral_current(self) -> None:
		"""If the current session was auto-created and has no user messages,
		delete its file and keep the session removed.

		This is triggered when the user switches away from a newly-created empty
		session; in that case we silently remove the ephemeral session file (no
		warning required) and leave the new active session as requested.
		"""
		if not getattr(self, '_ephemeral', False):
			return
		# Check for user messages in history (HumanMessage entries)
		# Detect user messages robustly using isinstance against the resolved
		# HumanMessage symbol. This works even when HumanMessage is aliased to
		# our local _SimpleMessage fallback.
		user_msgs = any(getattr(m, 'content', None) and isinstance(m, HumanMessage) for m in self.history)
		if user_msgs:
			# user already sent messages; it's no longer ephemeral
			self._ephemeral = False
			return
		# ephemeral and no user messages -> remove file if exists
		try:
			if self.history_path.exists():
				self.history_path.unlink()
			LOGGER.info('Pruned ephemeral session file %s', self.history_path)
		except Exception:
			LOGGER.exception('Failed to prune ephemeral session %s', self.history_path)
		# clear ephemeral flag after pruning
		self._ephemeral = False

	def switch_session(self, session_id: str) -> bool:
		"""Switch the agent to a different session id. Returns True if existing session loaded."""
		# Before switching, if the current session was an auto-created ephemeral
		# session (created after deleting an active session) and it has no user
		# messages, remove it silently.
		try:
			self._maybe_prune_ephemeral_current()
		except Exception:
			LOGGER.exception('Error while pruning ephemeral session')
		# Resolve requested session identifier in this order:
		# 1. If session_id looks like a session id (starts with 'session-') and exists, use it.
		# 2. If a session with display name exactly matches (case-insensitive), use the most recent.
		# 3. If a suffix match (e.g., short hex) uniquely matches a file, use the newest match.
		# 4. Otherwise, create a new session with a generated session id. If the user
		#    supplied a human name (has non-hex chars), set it as the display name.
		chosen = None
		# 1: direct session-id
		if session_id.startswith('session-'):
			p = HISTORY_DIR / f"{session_id}.json"
			if p.exists():
				chosen = session_id

		# 2: exact name match
		if chosen is None:
			name_matches = self._find_sessions_by_name(session_id)
			if name_matches:
				name_matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
				chosen = name_matches[0].stem

		# 3: suffix match
		if chosen is None:
			candidates = [p for p in HISTORY_DIR.glob('*.json') if p.stem.endswith(session_id)]
			if len(candidates) == 1:
				chosen = candidates[0].stem
			elif len(candidates) > 1:
				candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
				chosen = candidates[0].stem

		# 4: create a new session id
		if chosen is None:
			chosen = f"session-{uuid.uuid4().hex[:8]}"

		self.session_id = chosen
		self.history_path = HISTORY_DIR / f"{self.session_id}.json"
		if self.history_path.exists():
			try:
				self._load_history()
				LOGGER.info("Switched to existing session=%s", self.session_id)
				return True
			except Exception:
				LOGGER.exception("Failed to load session %s; starting fresh", self.session_id)
		# start a fresh history for this session
		self.history = [SystemMessage(content=self.system_prompt)]
		if self.autosave:
			self._save_history()
		# new sessions created via switch/new are not ephemeral by default
		self._ephemeral = False
		LOGGER.info("Created new session=%s", self.session_id)
		return False

	def new_session(self, name: Optional[str] = None) -> str:
		"""Create and switch to a new session.

		This always generates a new session id and labels it 'New Chat' (unique),
		marks it ephemeral, and persists the metadata. Any provided name argument
		is ignored per the new requirement.
		"""
		# Always generate an id for the session
		generated_id = f"session-{uuid.uuid4().hex[:8]}"
		sid = generated_id
		self.switch_session(sid)
		# Always set display name to literal 'New Chat' for ephemeral sessions.
		# We intentionally do NOT enforce uniqueness here so freshly-created
		# interactive ephemeral sessions can all display as 'New Chat'.
		self.session_name = 'New Chat'
		self._ephemeral = True
		if self.autosave:
			self._save_history()
		return sid


	def chat(self, user_message: str) -> str:
		"""Send a user message as part of the ongoing conversation.

		This method appends the user's message to the internal history, sends
		the full history to the model, appends the assistant reply to history,
		and returns the assistant text.
		"""
		# append user message
		self.history.append(HumanMessage(content=user_message))
		# The user has now initialized the session — it's not ephemeral anymore.
		self._ephemeral = False
		# Ensure session name is set from first user message and persisted
		try:
			self._set_name_from_first_message(user_message)
		except Exception:
			LOGGER.exception('Failed to set session name from first message')

		# Guardrail: simple retry loop for transient network or service errors
		max_retries = 2
		backoff = 1.0
		reply = None
		for attempt in range(max_retries + 1):
			try:
				LOGGER.info("Sending conversational request to Azure OpenAI (deployment=%s) attempt=%d", self.model.deployment_name, attempt + 1)
				result = self.model(self.history)
				try:
					reply = result.content
				except Exception:
					reply = getattr(result, "content", str(result))
				break
			except Exception as e:
				s = str(e).lower()
				is_policy = (
					'content_filter' in s
					or 'responsibleaipolicyviolation' in s
					or 'content filter' in s
					or 'filtered' in s
					or 'has not provided the response due to a content filter' in s
				)
				if is_policy:
					LOGGER.warning('Request filtered by content policy: %s', s)
					reply = "I'm sorry, I can't help with that request. I can help with information or a different topic."
					break
				# transient error -> retry after backoff
				LOGGER.exception("Transient error calling model (attempt=%d): %s", attempt + 1, e)
				if attempt < max_retries:
					time.sleep(backoff)
					backoff *= 2
					continue
				# final attempt failed -> surface a safe message
				reply = "There was an error contacting the language service. Please try again later."

		# store assistant reply in history for future turns
		try:
			self.history.append(AIMessage(content=reply))
		except Exception:
			LOGGER.exception('Failed to append assistant message to history')

		# autosave history to disk so we can resume later
		if self.autosave:
			try:
				self._save_history()
			except Exception:
				LOGGER.exception('Failed to autosave conversation history')

		return (reply or "")

	def chat_stream(self, user_message: str, chunk_size: int = 80):
		"""Stream assistant reply text as an iterator of chunks.

		If the underlying model supports streaming (e.g., via a `.stream()` or
		`.invoke_stream()` method), this will use it. Otherwise this provides a
		fallback that yields the full reply in fixed-size chunks to simulate
		streaming in the CLI.
		"""
		# Append user message (same as chat)
		self.history.append(HumanMessage(content=user_message))
		# When user appears, session is no longer ephemeral
		self._ephemeral = False
		# Ensure session name is set from first user message and persisted
		try:
			self._set_name_from_first_message(user_message)
		except Exception:
			LOGGER.exception('Failed to set session name from first message')

		# Try to use a streaming interface if available
		try:
			stream_fn = getattr(self.model, 'stream', None) or getattr(self.model, 'stream_responses', None) or getattr(self.model, 'invoke_stream', None)
			if callable(stream_fn):
				for part in stream_fn(self.history):
					yield getattr(part, 'content', str(part))
				# store the final combined reply into history (best-effort)
				try:
					final = ''.join(getattr(p, 'content', str(p)) for p in stream_fn(self.history))
					self.history.append(AIMessage(content=final))
				except Exception:
					pass
				# autosave
				if self.autosave:
					try:
						self._save_history()
					except Exception:
						LOGGER.exception('Failed to autosave after streaming')
				return
		except Exception:
			# streaming not available; fallthrough to chunked fallback
			LOGGER.debug('Streaming not available, falling back to chunked output')

		# Fallback: non-streaming call and yield in chunks
		full = self.chat(user_message)
		if not full:
			yield ''
			return
		for i in range(0, len(full), chunk_size):
			yield full[i:i+chunk_size]


def _interactive_cli() -> None:
	"""Simple CLI to interact with the agent."""
	# Prefer to run interactive mode even if AZURE_* variables are missing by
	# falling back to a disabled-model (local demo) mode. This avoids blocking
	# users who want to interact locally without Azure credentials.
	# Require the environment and dependencies for normal operation. Do not
	# silently fall back to a DummyModel here; let errors surface so users can
	# fix their configuration. If you want to run locally without Azure, call
	# ChatCompletionAgent(..., disable_model=True) explicitly in code.
	agent = ChatCompletionAgent(force_ephemeral_on_start=True)

	print("Chat Completion Agent (Ctrl+C to exit)")
	print("Commands: /reset, /list, /switch <id>, /new, /delete \"<name>\", /setname <name>, /session, /help")
	try:
		while True:
			user = input("User: ")
			if not user.strip():
				continue
			# CLI commands
			cmd = user.strip()
			# Centralized command processor (testable)
			handled, out, needs_confirm, meta = process_cli_command(agent, cmd)
			if handled:
				if needs_confirm:
					# show confirmation prompt
					print(out)
					conf = input("Type 'yes' to confirm: ").strip().lower()
					if conf == 'yes':
						if meta and meta.get('cmd') == '/delete':
							# Strict, case-sensitive deletion by display name only
							name_to_delete = meta.get('target')
							deleted_count = agent.delete_session_by_name(name_to_delete)
							if deleted_count:
								print(f'Deleted {deleted_count} session(s) with name', name_to_delete)
								# If the active session was deleted, agent.delete_session_by_name
								# will have created a new ephemeral session named 'New Chat'.
								if getattr(agent, 'session_name', None) == 'New Chat' and getattr(agent, '_ephemeral', False):
									print("(Active session deleted; a new ephemeral session named 'New Chat' is now active)")
							else:
								print(f"No session with name '{name_to_delete}' was found.")
						else:
							print('Confirmed.')
					else:
						print('Cancelled.')
					continue
				if out:
					print(out)
				continue
			if cmd.lower() == '/reset':
				# Reset: delete all saved sessions after explicit confirmation
				print('\nWARNING: This will DELETE ALL SAVED SESSIONS in .chat_history and cannot be undone.')
				conf = input("Type 'RESET' to permanently delete all sessions: ").strip()
				if conf != 'RESET':
					print('Reset cancelled.')
					continue
				# attempt to remove all .json files in HISTORY_DIR
				for p in list(HISTORY_DIR.glob('*.json')):
					try:
						p.unlink()
					except Exception:
						LOGGER.exception('Failed to delete %s during reset', p)
				# Start a fresh unnamed session labelled 'New Chat'
				agent.session_id = f"session-{uuid.uuid4().hex[:8]}"
				agent.history_path = HISTORY_DIR / f"{agent.session_id}.json"
				agent.history = [SystemMessage(content=agent.system_prompt)]
				agent.session_name = 'New Chat'
				# New sessions created after a reset should be ephemeral until the user
				# initializes them by sending a message.
				agent._ephemeral = True
				if agent.autosave:
					agent._save_history()
				print('All sessions deleted. New session created and labelled "New Chat".')
				continue
			if cmd.lower() == '/list':
				sessions = agent.list_sessions_info()
				print('Available session names:')
				for sid, name in sessions:
					if name:
						print(' -', name)
					else:
						# hide ids for security — present a placeholder for unnamed sessions
						print(' - (unnamed)')
				continue
				continue
			if cmd.lower().startswith('/switch'):
				parts = cmd.split(maxsplit=1)
				if len(parts) == 2:
					sid = parts[1].strip()
					ok = agent.switch_session(sid)
					# show the actual session id we switched to (agent may normalize it)
					print('Switched to', agent.session_id, '(existing=' + str(ok) + ')')
				else:
					print('Usage: /switch <session_id>')
				continue

			if cmd.lower().startswith('/new'):
				# Ignore any provided name; always create an auto-generated ephemeral
				# session named 'New Chat'.
				sid = agent.new_session()
				print('Created and switched to session', sid)
				continue
			if cmd.lower() == '/session':
				# For security, show only the human-friendly session name if available
				if getattr(agent, 'session_name', None):
					print('Current session name:', agent.session_name)
				else:
					print('Current session is unnamed.')
				continue

			if cmd.lower() == '/save':
				# Force-save current session and reveal its internal id (for export/reference)
				if agent.autosave:
					agent._save_history()
				print('Session saved. Session id:', agent.session_id)
				continue
			if cmd.lower() == '/help':
				print('Commands: /reset, /list, /switch <id>, /new [name], /delete "<name>", /setname <name>, /session, /help')
				continue

			if cmd.lower().startswith('/setname'):
				parts = cmd.split(maxsplit=1)
				if len(parts) == 2:
					name = parts[1].strip()
					agent.session_name = agent._ensure_unique_name(name)
					if agent.autosave:
						agent._save_history()
					print('Session name set to:', name)
				else:
					print('Usage: /setname <name>')
				continue
				continue

			if cmd.lower().startswith('/delete'):
				parts = cmd.split(maxsplit=1)
				if len(parts) == 2:
					sid_input = parts[1].strip()
					p = agent._resolve_session_file(sid_input)
					matched_name = None
					# For safety, deletion by session id is disabled in the interactive CLI.
					# Users must delete sessions by their display name to avoid accidental
					# removal of the active session. If you want to delete by id, use
					# agent.delete_session(...) programmatically.
					if p is not None:
						print("Deletion by session id is disabled. Use '/delete \"<session display name>\"' to delete by name.")
						continue
					if p is None:
						# try exact name match
						name_matches = agent._find_sessions_by_name(sid_input)
						if len(parts) == 2:
							name_input = parts[1].strip()
							# strip surrounding quotes if present
							if (name_input.startswith("\"") and name_input.endswith("\"")) or (name_input.startswith("'") and name_input.endswith("'")):
								name_input = name_input[1:-1].strip()
							# Try name-based deletion first
							deleted_count = agent.delete_session_by_name(name_input)
							if deleted_count:
								print(f'Deleted {deleted_count} session(s) with name', name_input)
								continue
							# Fallback: try deleting by id/suffix
							p = agent._resolve_session_file(name_input)
							if p is None:
								print(f"No session with name or id '{name_input}' was found.")
							else:
								chosen = p.stem
								is_active = chosen == agent.session_id
								print('\nWARNING: You are about to PERMANENTLY DELETE the session:', chosen)
								try:
									with open(p, 'r', encoding='utf-8') as fh:
										data = json.load(fh)
										if data.get('name'):
											print('Session display name:', data.get('name'))
								except Exception:
									pass
								print('This will remove the saved session file:', p)
								confirm = input("Type 'yes' to confirm deletion: ").strip().lower()
								if confirm != 'yes':
									print('Deletion cancelled.')
									continue
								ok2 = agent.delete_session(chosen)
								if ok2:
									print('Deleted session', chosen)
									if is_active:
										print('(Active session was deleted; a new unnamed session is now active)')
								else:
									print('Failed to delete session', chosen)
						else:
							print('Usage: /delete <session_name_or_id>')
			if user.strip().startswith('/'):
				print("Unknown command. Use /help to see available commands.")
				continue

			# Local command-related help (avoid calling the LLM for UI/app questions)
			_help_triggers = [
				"how can i change the sessions",
				"how to change sessions",
				"how can i interact",
				"how to interact",
				"what commands",
				"explain the commands",
				"commands to manage",
				"how to handle the application",
			]
			low = user.strip().lower()
			# If user asks about app commands, respond locally
			if any(t in low for t in _help_triggers):
				print("Agent: I can manage multiple sessions and respond to these commands locally.\n"\
					"Use the following CLI commands to manage sessions and interaction:\n"\
					"  /list                - show saved sessions (most recent first)\n"\
					"  /session             - show current session id\n"\
					"  /switch <id>         - switch to a saved session by full id or suffix (e.g. 3c07ee42)\n"\
					"  /new [name]          - create & switch to a new session (optional name)\n"\
					"  /delete <id>         - delete a saved session by id or suffix\n"\
					"  /reset               - clear the current session history\n"\
					"  /help                - show this help text\n\n"\
					"To resume a specific session across restarts, set the environment variable AZURE_CHAT_SESSION_ID to the session id before launching the CLI.\n"\
					"Session files are stored under the .chat_history directory.\n")
				continue

			# Disallow natural-language session management requests. If the user asks
			# in free-text to list/switch/delete/load sessions, refuse and instruct
			# them to use explicit slash commands only. This prevents accidental
			# cross-session access via NL requests.
			import re as _re
			if _re.search(r"\b(?:list|show|delete|remove|switch|open|load|create|new)\b.*\bsession(s)?\b", low):
				print("Agent: For security and isolation, session management actions must be performed using explicit CLI commands like '/list', '/switch <id>' or '/delete <id>'.")
				continue

			# NOTE: Natural-language session commands are intentionally disabled.
			# Only explicit slash-commands (e.g., /switch, /delete) perform session management.
			# If the user mentions other session ids in free text, the agent will NOT access them.

			# Default: forward to the LLM-backed chat method with streaming support
			# Guard: deny access if the user attempts to reference another session explicitly
			# e.g., mentions of 'session-...' or a short hex suffix. We refuse and instruct
			# the user to use slash-commands.
			import re
			if re.search(r"\bsession-[A-Za-z0-9_.-]{4,}\b", low) or re.search(r"\b[A-Fa-f0-9]{6,}\b", low):
				# If this looks like referencing another session id, refuse and explain.
				print("Agent: For security and isolation, I can't access other sessions from here.\n"
					"Use explicit CLI commands like '/switch <id>' to change the active session, or '/list' to see available sessions.")
				continue
			# Stream reply (or chunked fallback)
			print('Agent: ', end='', flush=True)
			for chunk in agent.chat_stream(user, chunk_size=120):
				# Print chunk progressively
				print(chunk, end='', flush=True)
			print('\n', end='')
	except (KeyboardInterrupt, EOFError):
		# Clean exit on Ctrl+C or EOF (Ctrl+D). We'll prune any ephemeral
		# uninitialized 'New Chat' session in the finally block below.
		print("\nExiting.")
	finally:
		# Before the CLI fully exits, remove any ephemeral 'New Chat'
		# session that was created but never initialized by the user. This
		# prevents the application from leaving an uninitialized session
		# file behind which would later cause the CLI to start with
		# 'New Chat' prepopulated on the next run.
		try:
			if 'agent' in locals() and getattr(agent, '_ephemeral', False):
				try:
					agent._maybe_prune_ephemeral_current()
				except Exception:
					LOGGER.exception('Failed to prune ephemeral session on exit')
		except Exception:
			# If anything goes wrong during cleanup, log and continue exiting
			LOGGER.exception('Error while attempting exit-time cleanup')


def process_cli_command(agent: ChatCompletionAgent, cmd: str):
	"""Process a single CLI command string against the agent.

	Returns (handled: bool, output: Optional[str]).
	This helper is intentionally small and testable; it handles session-related
	commands locally and enforces strict '/new' with no parameters.
	"""
	if not cmd or not cmd.strip():
		return True, None, False, None
	if cmd == '/list':
		sessions = agent.list_sessions_info()
		lines = ['Available session names:']
		for sid, name in sessions:
			if name:
				lines.append(' - ' + name)
			else:
				lines.append(' - (unnamed)')
		return True, '\n'.join(lines), False, None
	if cmd == '/new':
		# Enforce strict no-arg /new
		sid = agent.new_session()
		return True, f'Created and switched to session {sid}', False, None
	if cmd.startswith('/new'):
		# any parameters are rejected
		return True, "Error: '/new' does not accept parameters. Use '/new' exactly.", False, None
	if cmd.startswith('/delete'):
		parts = cmd.split(maxsplit=1)
		if len(parts) != 2:
			return True, "Usage: /delete <session_name_or_id>", False, None
		name_input = parts[1].strip()
		# strip surrounding quotes
		if (name_input.startswith('"') and name_input.endswith('"')) or (name_input.startswith("'") and name_input.endswith("'")):
			name_input = name_input[1:-1].strip()
		# Ask for explicit confirmation before deleting by name or id
		msg = f"WARNING: This will PERMANENTLY DELETE the session(s) matching: {name_input}. Type 'yes' to confirm."
		return True, msg, True, {'cmd': '/delete', 'target': name_input}
	if cmd.startswith('/setname'):
		parts = cmd.split(maxsplit=2)
		# /setname <new_name> -> rename current session
		if len(parts) == 2:
			new_name = parts[1].strip()
			agent.session_name = agent._ensure_unique_name(new_name)
			if agent.autosave:
				agent._save_history()
			return True, f'Session name set to: {new_name}', False, None
		# /setname <old_name> <new_name> -> rename saved session(s)
		if len(parts) == 3:
			old_name = parts[1].strip()
			new_name = parts[2].strip()
			count = agent.rename_session(old_name, new_name)
			if count:
				return True, f'Renamed {count} session(s) from {old_name} to {new_name}', False, None
			else:
				return True, f'No session with name {old_name} was found.', False, None
		return True, "Usage: /setname <new_name> OR /setname <old_name> <new_name>", False, None
	# unhandled
	return False, None, False, None


if __name__ == "__main__":
	_interactive_cli()
