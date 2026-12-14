# Open-Agent-Vtuber

Open-Agent-Vtuber connects a tool-using Python assistant to the Open-LLM-VTuber voice and avatar interface. It also runs in a terminal and has Telegram and WhatsApp adapters.

## Sample demos

| Clip | What it shows |
| --- | --- |
| [Meet the VTuber](https://github.com/joonrb/Open-Agent-Vtuber/releases/download/v0.1.0/Open-Agent-Vtuber-01-Meet-the-VTuber.mp4) · 42 s | A spoken introduction and the avatar's response. |
| [Music web-search request](https://github.com/joonrb/Open-Agent-Vtuber/releases/download/v0.1.0/Open-Agent-Vtuber-02-Music-Web-Search.mp4) · 32 s | A voice request to search for popular music and the spoken reply. |
| [Specific-song follow-up](https://github.com/joonrb/Open-Agent-Vtuber/releases/download/v0.1.0/Open-Agent-Vtuber-03-Specific-Song-Follow-Up.mp4) · 32 s | A second spoken turn in the same conversation. |

The clips show the browser interface with live speech and replies. Long waits were shortened. [View all release assets](https://github.com/joonrb/Open-Agent-Vtuber/releases/tag/v0.1.0).

## How to use

### 1. Clone and install

Install Git and Python 3.11 or 3.12. Run the commands for your shell.

**Windows PowerShell**

```powershell
git clone https://github.com/joonrb/Open-Agent-Vtuber.git
Set-Location Open-Agent-Vtuber
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
Copy-Item .env.example .env
```

Use `py -3.12` if you installed Python 3.12. The commands use the environment's executables directly.

**macOS or Linux**

```sh
git clone https://github.com/joonrb/Open-Agent-Vtuber.git
cd Open-Agent-Vtuber
python3 -m venv .venv
./.venv/bin/python -m pip install -e .
cp .env.example .env
```

Check `python3 --version` first. Reuse an existing `.env` when updating an installation.

### 2. Choose an LLM provider

Open `.env` in the repository root and use **one** of the examples below. Replace the placeholder with your own key or set the same variable in the process environment. Git ignores `.env`. Existing environment variables take precedence over the file, so clear stale provider settings when switching accounts or endpoints.

**Gemini** uses a [Google AI Studio key](https://aistudio.google.com/apikey). Leave `AGENT_API_BASE` unset for the standard Gemini endpoint.

```dotenv
GEMINI_API_KEY=your_google_ai_studio_key
AGENT_MODEL=gemini/gemini-3.5-flash-lite
```

**Claude** uses an [Anthropic Console key](https://platform.claude.com/settings/keys). The Claude example uses the terminal's LiteLLM path with the Anthropic API base.

```dotenv
ANTHROPIC_API_KEY=your_anthropic_api_key
AGENT_MODEL=anthropic/claude-haiku-4-5-20251001
AGENT_API_BASE=https://api.anthropic.com
```

**OpenAI** uses an [OpenAI API key](https://platform.openai.com/api-keys). Use a Chat Completions model available to your account.

```dotenv
OPENAI_API_KEY=your_openai_api_key
AGENT_MODEL=openai/gpt-4.1-mini
AGENT_API_BASE=https://api.openai.com/v1
```

**Ollama** runs locally without a cloud API key. Start [Ollama](https://ollama.com/), run `ollama pull qwen2.5:14b`, and set the local endpoint. You can substitute a model you already installed. Semantic memory uses `nomic-embed-text` by default. Pull that embedding model if you want to use semantic memory.

```dotenv
AGENT_MODEL=ollama/qwen2.5:14b
AGENT_API_BASE=http://localhost:11434
```

### 3. Start chatting

From the repository root, start a text-only session:

- **Windows:** `.\.venv\Scripts\agent.exe chat --no-tools`
- **macOS or Linux:** `./.venv/bin/agent chat --no-tools`

Type a short prompt such as “Reply with one sentence introducing yourself.” Type `exit` to quit. Once text chat works, run `agent chat --tools` using the same virtual environment. For a first tool test, try a public web lookup.

### 4. Customize your assistant

- **Model:** change `AGENT_MODEL` in `.env` for terminal and configured channel use. The VTuber host selects its own model in `conf.yaml`.
- **Persona:** pass `--system "You are a concise technical assistant."` to `agent chat` for one session. To persist it, create `IDENTITY.yaml` in the agent workspace, which defaults to `~/.agent`.

  ```yaml
  name: Atlas
  system_prompt: Explain technical topics in plain language.
  communication_style: concise and friendly
  personality_traits: [curious, direct]
  ```

- **Workspace:** set `AGENT_WORKSPACE` to a folder of your choice for the terminal and channel entry points. To relocate the SQLite memory database as well, set `AGENT_MEMORY_DB_PATH` explicitly. The VTuber adapter currently uses `~/.agent` for its identity and tool workspace.
- **Settings:** `agent chat --help` lists flags. Pass `--config path/to/config.yaml` to load a separate configuration.

## Optional: run the voice and avatar app

The [Open-LLM-VTuber host](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber) supplies the browser UI, WebSocket server, speech recognition, TTS, and avatar. Use Python 3.11 or 3.12 for the host environment if you intend to install this package into it.

1. Set up the host according to its instructions. Install this project's dependencies into the **same Python environment** that runs the host.
2. Copy [the adapter](src/integrations/vtuber/nameless_agent.py) to the host's `src/open_llm_vtuber/agent/agents/nameless_agent.py`. The [copy script](src/integrations/vtuber/install.py) can do this for a clean host checkout. If an older adapter is already installed, back it up before updating it. Repeat the copy after editing the adapter.
3. In the host's `src/open_llm_vtuber/config_manager/agent.py`, register `nameless_agent` as a valid `conversation_agent_choice` and add it to the typed agent settings. The adapter accepts `model`, `enable_web_search`, and `agent_project_path` along with its optional settings. In the host's `src/open_llm_vtuber/agent/agent_factory.py`, have the `nameless_agent` case return `OpenAgentVTuber(**settings)` using the `nameless_agent` settings. The adapter also exports the compatible class name `NamelessAgent`.
4. In the host's `conf.yaml`, select the adapter and point it at your Open-Agent-Vtuber checkout. Merge the following fields into the corresponding sections of the existing host configuration.

   ```yaml
   character_config:
     agent_config:
       conversation_agent_choice: nameless_agent
       agent_settings:
         nameless_agent:
           model: gemini/gemini-3.5-flash-lite
           enable_web_search: false
           agent_project_path: "C:/path/to/Open-Agent-Vtuber"
     tts_config:
       tts_model: edge_tts
       edge_tts:
         voice: en-US-AvaMultilingualNeural
   ```

   The adapter reads `GEMINI_API_KEY` from the process environment or the agent checkout's `.env`. `enable_web_search` controls Claude's native search. Gemini can still use `web.search_and_read`, `web.read_article`, and `web.fetch`.

5. From the host directory, start the server in a visible terminal. On Windows with the host's virtual environment:

   ```powershell
   .\.venv\Scripts\python.exe .\run_server.py
   ```

   At the default host port, open [http://localhost:12393](http://localhost:12393). Try a typed message first. Then enable the mic, speak, and pause for speech detection to submit your turn.

### Optional Windows desktop client

If your Open-LLM-VTuber installation includes the Electron desktop client and its installed dependencies, launch it from this repository:

```powershell
.\scripts\start-desktop.ps1 -VtuberHostPath 'C:/path/to/Open-LLM-VTuber'
```

The launcher reuses a responding host or starts one in the background. The Electron client's server URL must match the host and the launcher's `AppUrl`. The browser UI works without Electron.

### Language, voice, and shutdown

- Set `VTUBER_REPLY_LANGUAGE=en` or `VTUBER_REPLY_LANGUAGE=ko` in the agent checkout's `.env` to set the default reply language. Choose the speaking voice separately in the host configuration. For Edge TTS, examples are `en-US-AvaMultilingualNeural` and `ko-KR-SunHiNeural`. Restart the host after editing either file.
- Local speech recognition, Gemini inference, and TTS are separate stages. The tested Windows setup used Sherpa-ONNX SenseVoice on the CPU, Gemini for replies, and Edge TTS for speech. If Edge TTS returns HTTP 403, version 7.4.2 produced speech in testing after 7.2.7 failed.
- To stop cleanly, finish the active turn, turn off the mic, and quit the desktop client or close the browser tab. Press **Ctrl+C** in the visible server terminal. If the desktop launcher started a background server, it prints that server's PID. Check which process owns port `12393` before stopping a background instance.

  ```powershell
  Get-NetTCPConnection -LocalPort 12393 -State Listen -ErrorAction SilentlyContinue |
      Select-Object LocalAddress, OwningProcess
  ```

## Other entry points and development

- **Claude** uses `ANTHROPIC_API_KEY` on the API-key path. Choose a supported Claude model for the account. The optional OAuth flow requires a separately configured client.
- **Telegram** requires the `telegram` extra and a bot token. To select Gemini explicitly, use `agent telegram --model gemini/gemini-3.5-flash-lite`.
- **WhatsApp** requires aiohttp and Meta Cloud API settings. Use `agent whatsapp --help` for launch options. Configure webhook verification and restrict senders before exposing the webhook.
- **Tests** run with `python -m pip install -e ".[dev]"` followed by `python -m pytest`.

Some skills can write files, execute commands, or send messages. Run tool-enabled sessions in a trusted workspace and review which tools a channel exposes. See the module headers for references to Nanobot, LangGraph, Semantic Kernel, and OpenClaw. Avatar rendering and voice playback are provided by the separate Open-LLM-VTuber host.
