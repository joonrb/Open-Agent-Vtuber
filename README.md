# Open-Agent-Vtuber

Open-Agent-Vtuber is an experimental Python LLM assistant with a terminal interface, Telegram and WhatsApp adapters, persistent memory, and an adapter for the separate Open-LLM-VTuber host.

## Local setup

Use Python 3.11 or later. Start Ollama separately and make the chat model and embedding model available locally.

```sh
python -m pip install -e ".[dev]"
agent chat --help
agent chat
python -m pytest
```

The default local chat model is `qwen2.5:14b`. The default embedding model is `nomic-embed-text`. The terminal command can run without tools. Copy `.env.example` to `.env` if you need local environment overrides. Keep credentials and persisted memory outside version control.

## Integrations

- **Claude** uses `ANTHROPIC_API_KEY` for the API-key path. Installations using the optional OAuth flow supply their own OAuth client registration through `ANTHROPIC_OAUTH_CLIENT_ID` in the process environment. Provider access and model availability depend on the account and configuration.
- **Telegram** requires the `telegram` extra and a bot token. Consult `agent telegram --help` for runtime options. The optional Telegram user-account skill requires Telethon and its own local session.
- **WhatsApp** requires aiohttp and Meta Cloud API settings. Consult `agent whatsapp --help`. Configure a verification token and an app secret before exposing the webhook, and restrict which senders can reach the agent.
- **Open-LLM-VTuber** provides the client, WebSocket service, speech recognition, speech synthesis, and avatar runtime. The adapter in this repository provides the agent and tool loop. Install it using the steps below.

Several optional skills require separate credentials, native utilities, or client libraries. Run this prototype in a trusted environment. Tool-enabled entry points may expose file writes, shell and Python execution, and outbound messaging. Review the registered tools and restrict channel access before enabling a bot.

## VTuber adapter

1. Set up a separate Open-LLM-VTuber checkout and install this project's Python dependencies into the environment that runs the host.
2. Copy `src/integrations/vtuber/nameless_agent.py` to the host's `src/open_llm_vtuber/agent/agents/` folder. The bundled installer can perform this copy.
3. Register `OpenAgentVTuber` and its settings in the host's factory and typed configuration. The module also exports `NamelessAgent` for hosts that already use the `nameless_agent` registration key.
4. Set `agent_project_path` to this checkout and configure the host's ASR, TTS, and avatar. Provide the API credentials through the host process environment.

The adapter accepts the host's text and image batches and yields speech-ready sentences with optional avatar expressions. Conversation history restoration is not wired into the adapter.

## Project layout

- `src/cli/`, `src/channels/` and `src/integrations/vtuber/` contain the user-facing entry points.
- `src/providers/` normalizes model requests, structured tool calls and results.
- `src/skills/` registers and executes tools.
- `src/memory/` combines local SQLite full-text search and embedding similarity.
- `tests/` exercises the event bus, state, checkpoints, memory and provider types.

See the module headers for project references to Nanobot, LangGraph, Semantic Kernel and OpenClaw. Open-LLM-VTuber is a separate project.
