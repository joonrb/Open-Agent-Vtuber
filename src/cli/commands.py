"""CLI commands using Typer.

Inspired by Nanobot's CLI structure.
Reference: references/nanobot/nanobot/cli/commands.py

Provides:
- Interactive chat mode with tool execution
- Memory management
- Configuration inspection
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import load_config, Config
from providers import LiteLLMProvider, Message, MessageRole, OllamaEmbeddingProvider, AnthropicOAuthProvider, check_oauth_status, ImageContent, DocumentContent
from memory import SQLiteMemoryStore, SemanticMemory
from bus import MessageBus, InboundMessage
from agent import AgentLoop, SkillsIntegration
from skills import SkillRegistry, FileSystemSkill, ShellSkill, WebSkill, MemorySkill
from skills.builtin import CodeSkill, NotesSkill, ClipboardSkill, NotificationSkill, GmailAPISkill, WeatherSkill, TelegramUserSkill, ScreenshotSkill, CalendarSkill
from personalization import (
    IdentityManager,
    PreferenceTracker,
    PreferenceExtractor,
    MemoryPromoter,
    create_default_identity_file,
)

app = typer.Typer(
    name="agent",
    help="Personal AI Agent - A local-first, stateful assistant",
    no_args_is_help=True,
)

console = Console()


def get_config(config_path: Optional[Path] = None) -> Config:
    """Load configuration."""
    return load_config(config_path)


@app.command()
def chat(
    config_path: Optional[Path] = typer.Option(
        None, "--config", "-c",
        help="Path to configuration file"
    ),
    model: Optional[str] = typer.Option(
        None, "--model", "-m",
        help="Override model to use"
    ),
    system_prompt: Optional[str] = typer.Option(
        None, "--system", "-s",
        help="Override system prompt"
    ),
    tools: bool = typer.Option(
        True, "--tools/--no-tools",
        help="Enable/disable tool usage"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v",
        help="Enable verbose output"
    ),
):
    """Start an interactive chat session with the agent."""
    config = get_config(config_path)

    # Override settings if provided
    if model:
        config.agent.provider.model = model
        if model.startswith(("gemini-", "gemini/")):
            config.agent.provider.name = "gemini"
            config.agent.provider.api_key = os.getenv("GEMINI_API_KEY")

    tools_status = "[green]enabled[/green]" if tools else "[yellow]disabled[/yellow]"
    console.print(Panel(
        f"[bold green]Personal Agent[/bold green]\n"
        f"Model: {config.agent.provider.model}\n"
        f"Tools: {tools_status}\n"
        f"Type 'exit' or 'quit' to end the session.\n"
        f"Type '/help' for available commands.",
        title="Welcome",
    ))

    asyncio.run(_chat_loop(config, system_prompt, tools, verbose))


async def _chat_loop(config: Config, system_prompt: Optional[str], enable_tools: bool, verbose: bool):
    """Async chat loop with tool execution support and personalization."""
    # Build full model name with provider prefix
    model_name = config.agent.provider.model
    if "/" not in model_name:
        model_name = f"{config.agent.provider.name}/{model_name}"

    provider = LiteLLMProvider(
        default_model=model_name,
        api_key=config.agent.provider.api_key,
        api_base=config.agent.provider.api_base,
        timeout=config.agent.provider.timeout,
    )

    # Set up workspace
    workspace = config.get_workspace_path()
    workspace.mkdir(parents=True, exist_ok=True)

    # Set up personalization
    identity_manager = IdentityManager(workspace)
    identity = identity_manager.identity
    preference_extractor = PreferenceExtractor()
    memory_promoter = MemoryPromoter()

    # Set up memory store (needed for preferences even without tools)
    db_path = config.get_memory_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteMemoryStore(str(db_path), embedding_dim=config.agent.memory.embedding.dimensions)

    # Set up preference tracker
    preference_tracker = PreferenceTracker(store)

    # Set up skills and semantic memory if tools enabled
    tools_list = []
    tool_executor = None
    memory = None

    if enable_tools:
        embeddings = OllamaEmbeddingProvider(
            model=config.agent.memory.embedding.model,
            api_base=config.agent.memory.embedding.api_base,
        )
        memory = SemanticMemory(store, embeddings)

        # Set up skills
        registry = SkillRegistry()
        registry.register(FileSystemSkill(workspace=workspace))
        registry.register(ShellSkill(workspace=workspace, timeout=config.agent.security.shell_timeout))
        registry.register(WebSkill(blocked_domains=config.agent.security.blocked_domains))
        registry.register(MemorySkill(memory))
        # Note: Web search is handled by Claude's native web_search tool when --claude --web-search is used
        registry.register(NotesSkill(workspace=workspace))
        registry.register(NotificationSkill())
        registry.register(GmailAPISkill(workspace=workspace))  # Gmail via API (HTTPS)
        registry.register(WeatherSkill())  # Weather information
        registry.register(ClipboardSkill())  # Clipboard copy/paste
        registry.register(ScreenshotSkill())  # Take screenshots
        registry.register(CodeSkill())  # Execute Python code
        registry.register(CalendarSkill(workspace=workspace))  # Google Calendar

        integration = SkillsIntegration(registry)
        tools_list = integration.tools
        tool_executor = integration.executor

        if verbose:
            console.print(f"[dim]Loaded {len(tools_list)} tools from {len(registry.list_skills())} skills[/dim]")
            console.print(f"[dim]Identity: {identity.name}[/dim]")

    # Load user preferences for prompt
    user_preferences = await preference_tracker.get_for_prompt()

    # Build system prompt using identity manager
    tools_desc = None
    if enable_tools and tools_list:
        # Prioritize important tools (order matters)
        priority_prefixes = [
            'gmail.', 'calendar.', 'tg.',  # Communication (high priority)
            'code.', 'memory.',  # Utility & memory skills
            'filesystem.', 'shell.', 'web.',  # Core system tools
            'notify.', 'weather.',  # Personal tools
        ]
        ordered_tools = []
        remaining = list(tools_list)
        for prefix in priority_prefixes:
            matching = [t for t in remaining if t.name.startswith(prefix)]
            ordered_tools.extend(matching)
            for t in matching:
                remaining.remove(t)
        ordered_tools.extend(remaining)
        tools_desc = "\n".join(f"- {t.name}: {t.description}" for t in ordered_tools[:50])
        if len(tools_list) > 50:
            tools_desc += f"\n- ... and {len(tools_list) - 50} more tools"

    # Use override system prompt or build from identity
    if system_prompt:
        enhanced_prompt = system_prompt
    else:
        enhanced_prompt = identity_manager.build_system_prompt(
            identity=identity,
            preferences=user_preferences if user_preferences else None,
            tools_description=tools_desc,
        )

    # Message history
    messages: list[Message] = []
    if enhanced_prompt:
        messages.append(Message(role=MessageRole.SYSTEM, content=enhanced_prompt))

    while True:
        try:
            # Get user input
            user_input = console.input("[bold blue]You:[/bold blue] ")

            # Handle special commands
            if user_input.lower() in ("exit", "quit"):
                console.print("[dim]Goodbye![/dim]")
                break

            if user_input.strip() == "/clear":
                messages = [messages[0]] if messages and messages[0].role == MessageRole.SYSTEM else []
                console.print("[dim]Conversation cleared.[/dim]")
                continue

            if user_input.strip() == "/tools":
                if tools_list:
                    console.print(Panel(
                        "\n".join(f"[cyan]{t.name}[/cyan]: {t.description}" for t in tools_list),
                        title="Available Tools",
                    ))
                else:
                    console.print("[yellow]No tools loaded. Run with --tools to enable.[/yellow]")
                continue

            if user_input.strip() == "/help":
                console.print(Panel(
                    "Available commands:\n"
                    "  /clear  - Clear conversation history\n"
                    "  /tools  - List available tools\n"
                    "  /help   - Show this help\n"
                    "  exit    - Exit the chat",
                    title="Help",
                ))
                continue

            if not user_input.strip():
                continue

            # Extract preferences from user message
            extracted_prefs = preference_extractor.extract_from_message(user_input)
            for category, key, value in extracted_prefs:
                await preference_tracker.record_explicit(category, key, value)
                if verbose:
                    console.print("[dim]Learned a preference[/dim]")

            # Check for memory promotion candidates
            user_msg = Message(role=MessageRole.USER, content=user_input)
            promotion_candidates = memory_promoter.evaluate_message(user_msg)
            if promotion_candidates and memory and verbose:
                for candidate in promotion_candidates:
                    console.print("[dim]Identified a memory candidate[/dim]")

            # Auto-promote high-confidence facts to memory
            if memory:
                for candidate in promotion_candidates:
                    if candidate.confidence >= 0.85:
                        await memory.save(
                            collection=candidate.target_collection,
                            key=candidate.generate_key(),
                            content=candidate.content,
                            metadata=candidate.metadata,
                            source="auto_promotion",
                        )

            # Add user message
            messages.append(user_msg)

            # Chat with potential tool execution
            await _process_with_tools(
                provider=provider,
                messages=messages,
                tools=tools_list if enable_tools else None,
                tool_executor=tool_executor,
                temperature=config.agent.provider.temperature,
                max_iterations=config.agent.max_iterations,
                verbose=verbose,
            )

        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted. Type 'exit' to quit.[/dim]")
            continue


async def _process_with_tools(
    provider: LiteLLMProvider,
    messages: list[Message],
    tools: list | None,
    tool_executor,
    temperature: float,
    max_iterations: int,
    verbose: bool,
):
    """Process a message with potential tool calls."""
    iteration = 0
    tools_executed = False  # Track if we just executed tools

    while iteration < max_iterations:
        iteration += 1

        with console.status("[bold green]Thinking...[/bold green]"):
            try:
                # After tool execution, don't pass tools to get text response
                # This prevents models from repeatedly calling tools
                current_tools = None if tools_executed else tools

                response = await provider.chat(
                    messages=messages,
                    tools=current_tools,
                    temperature=temperature,
                )
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                if verbose:
                    console.print_exception()
                return

        # Check for tool calls
        if response.tool_calls and tool_executor:
            # Add assistant message with tool calls
            messages.append(Message(
                role=MessageRole.ASSISTANT,
                content=response.content or "",
                tool_calls=response.tool_calls,
            ))

            # Execute each tool
            for tool_call in response.tool_calls:
                tool_name = tool_call.name
                tool_args = tool_call.arguments

                console.print(f"[cyan]> {tool_name}[/cyan]", end="")
                if verbose:
                    console.print(f"[dim]({json.dumps(tool_args)})[/dim]")
                else:
                    console.print()

                # Show tool execution status
                with console.status(f"[bold yellow]  Executing...[/bold yellow]"):
                    try:
                        result = await tool_executor(tool_name, tool_args)
                    except Exception as e:
                        result = f"Error: {e}"

                if verbose:
                    preview = result[:200] + "..." if len(result) > 200 else result
                    console.print(f"[dim]  Result: {preview}[/dim]")

                # Add tool result to messages
                messages.append(Message(
                    role=MessageRole.TOOL,
                    content=result,
                    name=tool_name,
                    tool_call_id=tool_call.id,
                ))

            # Mark that we executed tools - next iteration won't pass tools
            tools_executed = True
            continue

        else:
            # No tool calls - this is the final response
            if response.content:
                messages.append(Message(
                    role=MessageRole.ASSISTANT,
                    content=response.content,
                ))

                console.print()
                console.print("[bold green]Agent:[/bold green]")
                console.print(Markdown(response.content))
                console.print()

                if verbose and response.usage:
                    console.print(f"[dim]Tokens: {response.usage}[/dim]")
            else:
                console.print("[yellow]No response generated.[/yellow]")

            return

    console.print("[yellow]Max iterations reached.[/yellow]")


@app.command()
def memory(
    action: str = typer.Argument(
        ...,
        help="Action: list, search, clear, stats"
    ),
    collection: Optional[str] = typer.Option(
        None, "--collection", "-c",
        help="Collection to operate on"
    ),
    query: Optional[str] = typer.Option(
        None, "--query", "-q",
        help="Search query"
    ),
    limit: int = typer.Option(
        10, "--limit", "-n",
        help="Maximum results"
    ),
    config_path: Optional[Path] = typer.Option(
        None, "--config",
        help="Path to configuration file"
    ),
):
    """Manage agent memory storage."""
    config = get_config(config_path)
    asyncio.run(_memory_action(config, action, collection, query, limit))


async def _memory_action(
    config: Config,
    action: str,
    collection: Optional[str],
    query: Optional[str],
    limit: int,
):
    """Execute memory action."""
    db_path = config.get_memory_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    store = SQLiteMemoryStore(str(db_path))

    if action == "list":
        if collection:
            # List records in collection
            table = Table(title=f"Memories in '{collection}'")
            table.add_column("Key", style="cyan")
            table.add_column("Content", max_width=50)
            table.add_column("Source", style="green")
            table.add_column("Timestamp", style="dim")

            count = 0
            async for record in store.list(collection, limit=limit):
                content = record.content[:47] + "..." if len(record.content) > 50 else record.content
                table.add_row(
                    record.id.split(":")[-1],
                    content,
                    record.source,
                    record.timestamp.strftime("%Y-%m-%d %H:%M"),
                )
                count += 1

            console.print(table)
            console.print(f"[dim]Showing {count} records[/dim]")
        else:
            # List collections
            collections = await store.list_collections()
            if collections:
                table = Table(title="Memory Collections")
                table.add_column("Collection", style="cyan")

                for coll in collections:
                    table.add_row(coll)

                console.print(table)
            else:
                console.print("[yellow]No collections found.[/yellow]")

    elif action == "search":
        if not query:
            console.print("[red]Search requires --query/-q parameter[/red]")
            return

        collections_to_search = [collection] if collection else None
        results = await store.search(
            query=query,
            collections=collections_to_search,
            limit=limit,
        )

        if results:
            table = Table(title=f"Search results for '{query}'")
            table.add_column("Collection", style="cyan")
            table.add_column("Key", style="cyan")
            table.add_column("Content", max_width=50)
            table.add_column("Relevance", style="green")

            for result in results:
                content = result.record.content[:47] + "..." if len(result.record.content) > 50 else result.record.content
                table.add_row(
                    result.record.collection,
                    result.record.id.split(":")[-1],
                    content,
                    f"{result.relevance:.2f}",
                )

            console.print(table)
        else:
            console.print("[yellow]No results found.[/yellow]")

    elif action == "clear":
        if collection:
            if typer.confirm(f"Delete all memories in '{collection}'?"):
                await store.delete_collection(collection)
                console.print(f"[green]Collection '{collection}' deleted.[/green]")
        else:
            console.print("[red]Specify --collection/-c to clear[/red]")

    elif action == "stats":
        stats = await store.get_stats(collection)
        console.print(Panel(
            f"Collections: {stats['collections']}\n"
            f"Total records: {stats['total_records']}\n"
            f"Content size: {stats.get('content_size_bytes', 0):,} bytes\n"
            f"Records with embeddings: {stats.get('records_with_embeddings', 0)}",
            title="Memory Statistics",
        ))

    else:
        console.print(f"[red]Unknown action: {action}[/red]")
        console.print("Available actions: list, search, clear, stats")


@app.command()
def config(
    action: str = typer.Argument(
        "show",
        help="Action: show, init"
    ),
    config_path: Optional[Path] = typer.Option(
        None, "--config", "-c",
        help="Path to configuration file"
    ),
):
    """Manage configuration."""
    if action == "show":
        cfg = get_config(config_path)
        console.print(Panel(
            f"[bold]Provider:[/bold] {cfg.agent.provider.name}\n"
            f"[bold]Model:[/bold] {cfg.agent.provider.model}\n"
            f"[bold]Workspace:[/bold] {cfg.agent.workspace_dir}\n"
            f"[bold]Memory DB:[/bold] {cfg.agent.memory.db_path}\n"
            f"[bold]Max Iterations:[/bold] {cfg.agent.max_iterations}",
            title="Current Configuration",
        ))

    elif action == "init":
        from config.loader import save_config
        from config.schema import Config as ConfigSchema

        # Create default config
        default_config = ConfigSchema()
        output_path = config_path or Path("~/.agent/config.yaml").expanduser()

        if output_path.exists():
            if not typer.confirm(f"Config exists at {output_path}. Overwrite?"):
                return

        save_config(default_config, output_path)
        console.print(f"[green]Configuration saved to {output_path}[/green]")

    else:
        console.print(f"[red]Unknown action: {action}[/red]")


@app.command()
def telegram(
    config_path: Optional[Path] = typer.Option(
        None, "--config", "-c",
        help="Path to configuration file"
    ),
    token: Optional[str] = typer.Option(
        None, "--token", "-t",
        help="Telegram bot token (overrides config)",
        envvar="TELEGRAM_BOT_TOKEN",
    ),
    model: str = typer.Option(
        "claude-sonnet-4-20250514", "--model", "-m",
        help="Claude model ID or a Gemini model ID (e.g., gemini/gemini-3.5-flash-lite)"
    ),
    no_web_search: bool = typer.Option(
        False, "--no-web-search",
        help="Disable Claude's native web search"
    ),
    no_claude: bool = typer.Option(
        False, "--no-claude",
        help="Use the configured LiteLLM provider instead of Claude OAuth"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v",
        help="Enable verbose output"
    ),
):
    """Run the Telegram bot with Claude OAuth (default).

    Get a bot token from @BotFather on Telegram.

    Example:
        python -m src.cli.commands telegram --token YOUR_BOT_TOKEN
        python -m src.cli.commands telegram --token YOUR_BOT_TOKEN --model claude-opus-4-20250514
        python -m src.cli.commands telegram --token YOUR_BOT_TOKEN --no-web-search
        python -m src.cli.commands telegram --token YOUR_BOT_TOKEN --no-claude
    """
    config = get_config(config_path)

    # Defaults: Claude enabled, web search enabled
    use_gemini = model.startswith(("gemini-", "gemini/"))
    if use_gemini:
        config.agent.provider.model = model
        config.agent.provider.name = "gemini"
        config.agent.provider.api_key = os.getenv("GEMINI_API_KEY")
    use_claude = not (no_claude or use_gemini)
    web_search = not no_web_search

    # Check for token
    bot_token = token or config.channels.telegram.bot_token
    if not bot_token:
        console.print("[red]Error: Telegram bot token is required.[/red]")
        console.print("")
        console.print("Provide it via:")
        console.print("  1. --token/-t flag")
        console.print("  2. TELEGRAM_BOT_TOKEN environment variable")
        console.print("  3. config.yaml: channels.telegram.bot_token")
        console.print("")
        console.print("Get a token from @BotFather on Telegram.")
        raise typer.Exit(1)

    # Check Claude OAuth if using Claude
    if use_claude:
        from providers import check_oauth_status
        status = check_oauth_status()
        if not status.get("authenticated"):
            console.print("[red]Error: Claude OAuth not configured.[/red]")
            console.print("Run 'claude login' first, then try again.")
            raise typer.Exit(1)
        model_display = f"Claude ({model})"
        if web_search:
            model_display += " + Web Search"
    else:
        if web_search:
            console.print("[yellow]Warning: Web search disabled (requires Claude)[/yellow]")
            web_search = False
        model_display = config.agent.provider.model

    console.print(Panel(
        f"[bold green]Telegram Bot[/bold green]\n"
        f"Model: {model_display}\n"
        f"Press Ctrl+C to stop.",
        title="Starting",
    ))

    asyncio.run(_run_telegram_bot(config, bot_token, verbose, use_claude, model, web_search))


async def _run_telegram_bot(config: Config, bot_token: str, verbose: bool, use_claude: bool = True, model: str = "claude-sonnet-4-20250514", web_search: bool = True):
    """Run the Telegram bot with agent integration."""
    from channels import TelegramChannel, TelegramConfig as TgConfig

    # Set up workspace
    workspace = config.get_workspace_path()
    workspace.mkdir(parents=True, exist_ok=True)

    # Set up provider
    if use_claude:
        from providers import AnthropicOAuthProvider
        provider = AnthropicOAuthProvider(
            default_model=model,
            timeout=120.0,
            enable_web_search=web_search,
        )
        if verbose:
            web_search_status = "enabled" if web_search else "disabled"
            console.print(f"[dim]Using Claude OAuth provider: {model} (web search: {web_search_status})[/dim]")
    else:
        model_name = config.agent.provider.model
        if "/" not in model_name:
            model_name = f"{config.agent.provider.name}/{model_name}"

        provider = LiteLLMProvider(
            default_model=model_name,
            api_key=config.agent.provider.api_key,
            api_base=config.agent.provider.api_base,
            timeout=config.agent.provider.timeout,
        )

    # Set up personalization
    from personalization import (
        IdentityManager,
        PreferenceTracker,
        PreferenceExtractor,
        MemoryPromoter,
    )

    identity_manager = IdentityManager(workspace)
    identity = identity_manager.identity
    preference_extractor = PreferenceExtractor()
    memory_promoter = MemoryPromoter()

    # Set up memory
    db_path = config.get_memory_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteMemoryStore(str(db_path), embedding_dim=config.agent.memory.embedding.dimensions)

    embeddings = OllamaEmbeddingProvider(
        model=config.agent.memory.embedding.model,
        api_base=config.agent.memory.embedding.api_base,
    )
    memory = SemanticMemory(store, embeddings)
    preference_tracker = PreferenceTracker(store)

    # Set up skills
    registry = SkillRegistry()
    registry.register(FileSystemSkill(workspace=workspace))
    registry.register(ShellSkill(workspace=workspace, timeout=config.agent.security.shell_timeout))
    registry.register(WebSkill(blocked_domains=config.agent.security.blocked_domains))
    registry.register(MemorySkill(memory))
    # Note: Web search is handled by Claude's native web_search tool when --claude --web-search is used
    registry.register(NotesSkill(workspace=workspace))
    registry.register(NotificationSkill())
    registry.register(GmailAPISkill(workspace=workspace))  # Gmail via API (HTTPS)
    registry.register(WeatherSkill())  # Weather information
    registry.register(TelegramUserSkill())  # Send Telegram messages to contacts
    registry.register(ClipboardSkill())  # Clipboard copy/paste
    registry.register(ScreenshotSkill())  # Take screenshots
    registry.register(CodeSkill())  # Execute Python code
    registry.register(CalendarSkill(workspace=workspace))  # Google Calendar

    integration = SkillsIntegration(registry)
    tools_list = integration.tools
    tool_executor = integration.executor

    if verbose:
        console.print(f"[dim]Loaded {len(tools_list)} tools[/dim]")
        console.print(f"[dim]Identity: {identity.name}[/dim]")

    # Conversation state per user
    user_conversations: dict[str, list[Message]] = {}

    async def handle_telegram_message(msg) -> str | None:
        """Process a Telegram message and return response."""
        user_id = msg.sender_id

        # Get or create conversation for this user
        if user_id not in user_conversations:
            # Build system prompt
            user_prefs = await preference_tracker.get_for_prompt()
            # Prioritize important tools in system prompt description
            # Order matters: first listed prefixes appear first in the prompt
            priority_prefixes = [
                'gmail.', 'calendar.', 'tg.',  # Communication (high priority)
                'code.', 'memory.',  # Utility & memory skills
                'filesystem.', 'shell.', 'web.',  # Core system tools
                'notify.', 'weather.',  # Personal tools
            ]
            # Build ordered list respecting prefix priority
            ordered_tools = []
            remaining = list(tools_list)
            for prefix in priority_prefixes:
                matching = [t for t in remaining if t.name.startswith(prefix)]
                ordered_tools.extend(matching)
                for t in matching:
                    remaining.remove(t)
            ordered_tools.extend(remaining)  # Add non-priority tools at end
            # Show up to 50 tools to cover all important skills
            tools_desc = "\n".join(f"- {t.name}: {t.description}" for t in ordered_tools[:50])

            system_prompt = identity_manager.build_system_prompt(
                identity=identity,
                preferences=user_prefs if user_prefs else None,
                tools_description=tools_desc,
            )

            user_conversations[user_id] = [
                Message(role=MessageRole.SYSTEM, content=system_prompt)
            ]

        messages = user_conversations[user_id]

        # Extract preferences from message
        extracted_prefs = preference_extractor.extract_from_message(msg.content)
        for category, key, value in extracted_prefs:
            await preference_tracker.record_explicit(category, key, value)
            if verbose:
                console.print("[dim]Learned a preference[/dim]")

        # Check for memory promotion
        user_msg = Message(role=MessageRole.USER, content=msg.content)
        promotion_candidates = memory_promoter.evaluate_message(user_msg)

        # Auto-promote high-confidence facts
        for candidate in promotion_candidates:
            if candidate.confidence >= 0.85:
                await memory.save(
                    collection=candidate.target_collection,
                    key=candidate.generate_key(),
                    content=candidate.content,
                    metadata=candidate.metadata,
                    source="auto_promotion",
                )
                if verbose:
                    console.print("[dim]Promoted a memory candidate[/dim]")

        # Process attachments (images, documents)
        images = []
        documents = []
        if hasattr(msg, 'attachments') and msg.attachments:
            for attachment in msg.attachments:
                if attachment.type == "image":
                    images.append(ImageContent.from_bytes(
                        attachment.data,
                        attachment.media_type
                    ))
                    if verbose:
                        console.print(f"[dim][{user_id}] Image attached: {attachment.media_type}[/dim]")
                elif attachment.type == "document":
                    documents.append(DocumentContent.from_bytes(
                        attachment.data,
                        attachment.media_type,
                        attachment.filename
                    ))
                    if verbose:
                        console.print(f"[dim][{user_id}] Document attached: {attachment.filename}[/dim]")

        # Add user message (with attachments if present)
        user_msg = Message(
            role=MessageRole.USER,
            content=msg.content,
            images=images if images else None,
            documents=documents if documents else None,
        )
        messages.append(user_msg)

        if verbose:
            console.print("[dim]Received a channel message[/dim]")

        # Process with tools
        response_text = await _process_telegram_message(
            provider=provider,
            messages=messages,
            tools=tools_list,
            tool_executor=tool_executor,
            temperature=config.agent.provider.temperature,
            max_iterations=config.agent.max_iterations,
            verbose=verbose,
            user_id=user_id,
        )

        return response_text

    # Create Telegram channel config
    tg_config = TgConfig(
        name="telegram",
        bot_token=bot_token,
        allowed_users=config.channels.telegram.allowed_users,
        blocked_users=config.channels.telegram.blocked_users,
        use_polling=config.channels.telegram.use_polling,
        parse_mode=config.channels.telegram.parse_mode,
        max_message_length=config.channels.telegram.max_message_length,
        start_message=config.channels.telegram.start_message,
        help_message=config.channels.telegram.help_message,
    )

    # Create message bus
    bus = MessageBus()

    # Create and start channel
    channel = TelegramChannel(tg_config, bus, handle_telegram_message)

    try:
        await channel.start()
        console.print("[green]Bot is running! Send a message on Telegram.[/green]")

        # Keep running until interrupted
        while True:
            await asyncio.sleep(1)

    except KeyboardInterrupt:
        console.print("\n[yellow]Shutting down...[/yellow]")
    finally:
        await channel.stop()
        console.print("[dim]Bot stopped.[/dim]")


async def _process_telegram_message(
    provider,  # LiteLLMProvider or AnthropicOAuthProvider
    messages: list[Message],
    tools: list,
    tool_executor,
    temperature: float,
    max_iterations: int,
    verbose: bool,
    user_id: str,
) -> str | None:
    """Process a message with potential tool calls for Telegram."""
    iteration = 0
    tools_executed = False

    while iteration < max_iterations:
        iteration += 1

        try:
            current_tools = None if tools_executed else tools

            response = await provider.chat(
                messages=messages,
                tools=current_tools,
                temperature=temperature,
            )
        except Exception as e:
            return f"Error: {e}"

        # Check for tool calls
        if response.tool_calls and tool_executor:
            messages.append(Message(
                role=MessageRole.ASSISTANT,
                content=response.content or "",
                tool_calls=response.tool_calls,
            ))

            for tool_call in response.tool_calls:
                tool_name = tool_call.name
                tool_args = tool_call.arguments

                if verbose:
                    console.print(f"[dim][{user_id}] Tool: {tool_name}[/dim]")

                try:
                    result = await tool_executor(tool_name, tool_args)
                except Exception as e:
                    result = f"Error: {e}"

                messages.append(Message(
                    role=MessageRole.TOOL,
                    content=result,
                    name=tool_name,
                    tool_call_id=tool_call.id,
                ))

            tools_executed = True
            continue

        else:
            # Final response
            if response.content:
                # Filter out any JSON that looks like a tool call that slipped through
                content = _clean_tool_call_json(response.content)
                if content:
                    messages.append(Message(
                        role=MessageRole.ASSISTANT,
                        content=content,
                    ))
                    return content

            return None

    return "I'm having trouble processing that request. Please try again."


def _clean_tool_call_json(content: str) -> str | None:
    """Remove tool call JSON and raw code from content if it slipped through.

    Some local models output tool call JSON or raw code even when they should
    output natural text. This function detects and removes such content.
    """
    import re

    if not content:
        return None

    content = content.strip()

    # Check if the entire content is a JSON tool call
    if content.startswith('{') and content.endswith('}'):
        try:
            data = json.loads(content)
            # If it looks like a tool call, return None
            if isinstance(data, dict):
                if "function" in data or ("name" in data and "." in data.get("name", "")):
                    return None
                if "id" in data and "type" in data and data.get("type") == "function":
                    return None
        except json.JSONDecodeError:
            pass

    # Check if content starts with JSON tool call pattern
    tool_call_patterns = [
        r'^\s*\{"id":\s*"call_[^"]+",\s*"type":\s*"function"',
        r'^\s*\{"name":\s*"[a-z_]+\.[a-z_]+"',
        r'^\s*\{"function":\s*\{',
    ]

    for pattern in tool_call_patterns:
        if re.match(pattern, content, re.IGNORECASE):
            # Try to extract any text after the JSON
            # Find the end of the JSON object
            brace_count = 0
            json_end = -1
            for i, char in enumerate(content):
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        json_end = i
                        break

            if json_end != -1 and json_end < len(content) - 1:
                # There's text after the JSON
                remaining = content[json_end + 1:].strip()
                if remaining and not remaining.startswith('{'):
                    return remaining

            return None

    # Check for raw Python/code blocks that shouldn't be sent as responses
    code_patterns = [
        # Python code patterns
        r'^```python\s*\n',  # Markdown code block
        r'^```\s*\n.*(?:import|def |class |from .* import)',  # Generic code block with Python
        r'^(?:import|from)\s+\w+',  # Direct import statements
        r'^def\s+\w+\s*\(',  # Function definitions
        r'^class\s+\w+[:\(]',  # Class definitions
        # Shell command patterns that look like code output
        r'^(?:\$|>>>)\s+',  # Shell/Python prompts
    ]

    for pattern in code_patterns:
        if re.match(pattern, content, re.MULTILINE):
            # Check if it's mostly code (more than 50% of lines start with code-like patterns)
            lines = content.split('\n')
            code_lines = sum(1 for line in lines if re.match(
                r'^\s*(?:import |from |def |class |if |for |while |return |print\(|#)',
                line
            ))
            if len(lines) > 0 and code_lines / len(lines) > 0.5:
                # This looks like raw code, not a conversational response
                # Try to find any natural language before/after
                parts = re.split(r'```[\w]*\n.*?```', content, flags=re.DOTALL)
                natural_text = ' '.join(p.strip() for p in parts if p.strip())
                if natural_text and len(natural_text) > 20:
                    return natural_text
                return None

    # Check if content is just a code block without explanation
    if content.startswith('```') and content.endswith('```'):
        # Pure code block with no explanation
        return None

    return content


@app.command()
def whatsapp(
    config_path: Optional[Path] = typer.Option(
        None, "--config", "-c",
        help="Path to configuration file"
    ),
    phone_number_id: Optional[str] = typer.Option(
        None, "--phone-id", "-p",
        help="WhatsApp Business Phone Number ID",
        envvar="WHATSAPP_PHONE_NUMBER_ID",
    ),
    access_token: Optional[str] = typer.Option(
        None, "--token", "-t",
        help="Meta API access token",
        envvar="WHATSAPP_ACCESS_TOKEN",
    ),
    webhook_port: int = typer.Option(
        8080, "--port",
        help="Webhook server port",
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v",
        help="Enable verbose output"
    ),
):
    """Run the WhatsApp Business bot.

    Setup:
    1. Create a Meta Developer account at https://developers.facebook.com/
    2. Create an app and add WhatsApp product
    3. Get Phone Number ID and Access Token from the dashboard
    4. For receiving messages, expose webhook using ngrok or similar

    Example:
        python -m src.cli.commands whatsapp --phone-id YOUR_PHONE_ID --token YOUR_TOKEN
    """
    config = get_config(config_path)

    # Get credentials
    phone_id = phone_number_id or config.channels.whatsapp.phone_number_id
    token = access_token or config.channels.whatsapp.access_token

    if not phone_id:
        console.print("[red]Error: WhatsApp Phone Number ID is required.[/red]")
        console.print("")
        console.print("Provide it via:")
        console.print("  1. --phone-id/-p flag")
        console.print("  2. WHATSAPP_PHONE_NUMBER_ID environment variable")
        console.print("  3. config.yaml: channels.whatsapp.phone_number_id")
        console.print("")
        console.print("Get credentials from: https://developers.facebook.com/")
        raise typer.Exit(1)

    if not token:
        console.print("[red]Error: WhatsApp access token is required.[/red]")
        console.print("")
        console.print("Provide it via:")
        console.print("  1. --token/-t flag")
        console.print("  2. WHATSAPP_ACCESS_TOKEN environment variable")
        console.print("  3. config.yaml: channels.whatsapp.access_token")
        raise typer.Exit(1)

    console.print(Panel(
        f"[bold green]WhatsApp Business Bot[/bold green]\n"
        f"Model: {config.agent.provider.model}\n"
        f"Phone ID: {phone_id[:10]}...\n"
        f"Webhook port: {webhook_port}\n"
        f"Press Ctrl+C to stop.",
        title="Starting",
    ))

    asyncio.run(_run_whatsapp_bot(config, phone_id, token, webhook_port, verbose))


async def _run_whatsapp_bot(
    config: Config,
    phone_number_id: str,
    access_token: str,
    webhook_port: int,
    verbose: bool,
):
    """Run the WhatsApp bot with agent integration."""
    from channels import WhatsAppChannel, WhatsAppConfig as WAConfig

    # Set up workspace
    workspace = config.get_workspace_path()
    workspace.mkdir(parents=True, exist_ok=True)

    # Set up provider
    model_name = config.agent.provider.model
    if "/" not in model_name:
        model_name = f"{config.agent.provider.name}/{model_name}"

    provider = LiteLLMProvider(
        default_model=model_name,
        api_key=config.agent.provider.api_key,
        api_base=config.agent.provider.api_base,
        timeout=config.agent.provider.timeout,
    )

    # Set up personalization
    from personalization import (
        IdentityManager,
        PreferenceTracker,
        PreferenceExtractor,
        MemoryPromoter,
    )

    identity_manager = IdentityManager(workspace)
    identity = identity_manager.identity
    preference_extractor = PreferenceExtractor()
    memory_promoter = MemoryPromoter()

    # Set up memory
    db_path = config.get_memory_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteMemoryStore(str(db_path), embedding_dim=config.agent.memory.embedding.dimensions)

    embeddings = OllamaEmbeddingProvider(
        model=config.agent.memory.embedding.model,
        api_base=config.agent.memory.embedding.api_base,
    )
    memory = SemanticMemory(store, embeddings)
    preference_tracker = PreferenceTracker(store)

    # Set up skills
    registry = SkillRegistry()
    registry.register(FileSystemSkill(workspace=workspace))
    registry.register(ShellSkill(workspace=workspace, timeout=config.agent.security.shell_timeout))
    registry.register(WebSkill(blocked_domains=config.agent.security.blocked_domains))
    registry.register(MemorySkill(memory))
    # Note: Web search is handled by Claude's native web_search tool when --claude --web-search is used
    registry.register(NotesSkill(workspace=workspace))
    registry.register(NotificationSkill())
    registry.register(GmailAPISkill(workspace=workspace))  # Gmail via API (HTTPS)
    registry.register(WeatherSkill())  # Weather information
    registry.register(TelegramUserSkill())  # Send Telegram messages to contacts
    registry.register(ClipboardSkill())  # Clipboard copy/paste
    registry.register(ScreenshotSkill())  # Take screenshots
    registry.register(CodeSkill())  # Execute Python code
    registry.register(CalendarSkill(workspace=workspace))  # Google Calendar

    integration = SkillsIntegration(registry)
    tools_list = integration.tools
    tool_executor = integration.executor

    if verbose:
        console.print(f"[dim]Loaded {len(tools_list)} tools[/dim]")
        console.print(f"[dim]Identity: {identity.name}[/dim]")

    # Conversation state per user
    user_conversations: dict[str, list[Message]] = {}

    async def handle_whatsapp_message(msg) -> str | None:
        """Process a WhatsApp message and return response."""
        user_id = msg.sender_id

        # Get or create conversation for this user
        if user_id not in user_conversations:
            user_prefs = await preference_tracker.get_for_prompt()
            # Prioritize important tools (order matters)
            priority_prefixes = [
                'gmail.', 'calendar.', 'tg.',  # Communication (high priority)
                'code.', 'screenshot.',  # Utility skills
                'filesystem.', 'shell.', 'web.',  # Core system tools
                'memory.', 'notify.', 'weather.',  # Personal tools
            ]
            ordered_tools = []
            remaining = list(tools_list)
            for prefix in priority_prefixes:
                matching = [t for t in remaining if t.name.startswith(prefix)]
                ordered_tools.extend(matching)
                for t in matching:
                    remaining.remove(t)
            ordered_tools.extend(remaining)
            tools_desc = "\n".join(f"- {t.name}: {t.description}" for t in ordered_tools[:50])

            system_prompt = identity_manager.build_system_prompt(
                identity=identity,
                preferences=user_prefs if user_prefs else None,
                tools_description=tools_desc,
            )

            user_conversations[user_id] = [
                Message(role=MessageRole.SYSTEM, content=system_prompt)
            ]

        messages = user_conversations[user_id]

        # Extract preferences
        extracted_prefs = preference_extractor.extract_from_message(msg.content)
        for category, key, value in extracted_prefs:
            await preference_tracker.record_explicit(category, key, value)
            if verbose:
                console.print("[dim]Learned a preference[/dim]")

        # Memory promotion
        user_msg = Message(role=MessageRole.USER, content=msg.content)
        promotion_candidates = memory_promoter.evaluate_message(user_msg)

        for candidate in promotion_candidates:
            if candidate.confidence >= 0.85:
                await memory.save(
                    collection=candidate.target_collection,
                    key=candidate.generate_key(),
                    content=candidate.content,
                    metadata=candidate.metadata,
                    source="auto_promotion",
                )
                if verbose:
                    console.print("[dim]Promoted a memory candidate[/dim]")

        messages.append(user_msg)

        if verbose:
            console.print("[dim]Received a channel message[/dim]")

        # Process with tools
        response_text = await _process_channel_message(
            provider=provider,
            messages=messages,
            tools=tools_list,
            tool_executor=tool_executor,
            temperature=config.agent.provider.temperature,
            max_iterations=config.agent.max_iterations,
            verbose=verbose,
            user_id=user_id[-4:],
        )

        return response_text

    # Create WhatsApp channel config
    wa_config = WAConfig(
        name="whatsapp",
        phone_number_id=phone_number_id,
        access_token=access_token,
        webhook_verify_token=config.channels.whatsapp.webhook_verify_token or "verify_token",
        webhook_port=webhook_port,
        allowed_users=config.channels.whatsapp.allowed_users,
        blocked_users=config.channels.whatsapp.blocked_users,
    )

    # Create message bus
    bus = MessageBus()

    # Create and start channel
    channel = WhatsAppChannel(wa_config, bus, handle_whatsapp_message)

    try:
        await channel.start()
        console.print("[green]WhatsApp bot is running![/green]")
        console.print("")
        console.print("To receive messages, expose your webhook:")
        console.print(f"  ngrok http {webhook_port}")
        console.print("")
        console.print("Then configure webhook URL in Meta Developer Console:")
        console.print(f"  https://YOUR_NGROK_URL/webhook")

        # Keep running until interrupted
        while True:
            await asyncio.sleep(1)

    except KeyboardInterrupt:
        console.print("\n[yellow]Shutting down...[/yellow]")
    finally:
        await channel.stop()
        console.print("[dim]Bot stopped.[/dim]")


async def _process_channel_message(
    provider: LiteLLMProvider,
    messages: list[Message],
    tools: list,
    tool_executor,
    temperature: float,
    max_iterations: int,
    verbose: bool,
    user_id: str,
) -> str | None:
    """Process a message with potential tool calls (generic for all channels)."""
    iteration = 0
    tools_executed = False

    while iteration < max_iterations:
        iteration += 1

        try:
            current_tools = None if tools_executed else tools

            response = await provider.chat(
                messages=messages,
                tools=current_tools,
                temperature=temperature,
            )
        except Exception as e:
            return f"Error: {e}"

        # Check for tool calls
        if response.tool_calls and tool_executor:
            messages.append(Message(
                role=MessageRole.ASSISTANT,
                content=response.content or "",
                tool_calls=response.tool_calls,
            ))

            for tool_call in response.tool_calls:
                tool_name = tool_call.name
                tool_args = tool_call.arguments

                if verbose:
                    console.print(f"[dim][{user_id}] Tool: {tool_name}[/dim]")

                try:
                    result = await tool_executor(tool_name, tool_args)
                except Exception as e:
                    result = f"Error: {e}"

                messages.append(Message(
                    role=MessageRole.TOOL,
                    content=result,
                    name=tool_name,
                    tool_call_id=tool_call.id,
                ))

            tools_executed = True
            continue

        else:
            if response.content:
                # Filter out any JSON that looks like a tool call that slipped through
                content = _clean_tool_call_json(response.content)
                if content:
                    messages.append(Message(
                        role=MessageRole.ASSISTANT,
                        content=content,
                    ))
                    return content

            return None

    return "I'm having trouble processing that request. Please try again."


# =============================================================================
# Authentication Commands
# =============================================================================

auth_app = typer.Typer(help="Manage authentication for Claude API")
app.add_typer(auth_app, name="auth")


@auth_app.command("status")
def auth_status():
    """Check authentication status."""
    from providers import check_oauth_status

    status = check_oauth_status()

    if status.get("authenticated"):
        table = Table(title="OAuth Authentication Status")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Authenticated", "Yes")
        table.add_row("Subscription Type", status.get("subscription_type", "unknown"))
        table.add_row("Expires In", f"{status.get('expires_in_seconds', 0) // 60} minutes")
        table.add_row("Expired", "Yes" if status.get("is_expired") else "No")
        table.add_row("Scopes", ", ".join(status.get("scopes", [])))
        table.add_row("Rate Limit Tier", status.get("rate_limit_tier", "unknown"))

        console.print(table)
    else:
        console.print(f"[red]Not authenticated:[/red] {status.get('error', 'Unknown error')}")
        console.print("\nTo authenticate, run one of:")
        console.print("  [cyan]agent auth login[/cyan]     - Interactive OAuth login")
        console.print("  [cyan]agent auth import[/cyan]    - Import from Claude Code credentials")


@auth_app.command("login")
def auth_login(
    no_browser: bool = typer.Option(False, "--no-browser", help="Don't auto-open browser"),
):
    """Login via OAuth (opens browser for authentication)."""
    from providers import OAuthTokenManager, OAuthLoginFlow

    manager = OAuthTokenManager()
    flow = OAuthLoginFlow(manager)

    console.print("[bold]Starting OAuth login flow...[/bold]\n")

    url = flow.start_login(open_browser=not no_browser)

    if no_browser:
        console.print("Open this URL in your browser:")
        console.print(f"[cyan]{url}[/cyan]\n")

    console.print("After authorizing, you'll be redirected to a localhost URL.")
    console.print("Copy the [cyan]code[/cyan] parameter from the URL and paste it below.\n")

    code = typer.prompt("Authorization code")

    async def do_exchange():
        credentials = await flow.exchange_code(code)
        return credentials

    credentials = asyncio.run(do_exchange())

    if credentials:
        console.print(f"\n[green]Successfully authenticated![/green]")
        console.print(f"Subscription: {credentials.subscription_type}")
        console.print(f"Expires in: {credentials.expires_in_seconds() // 60} minutes")
    else:
        console.print("[red]Authentication failed. Please try again.[/red]")
        raise typer.Exit(1)


@auth_app.command("import")
def auth_import():
    """Import credentials from Claude Code (~/.claude/.credentials.json)."""
    from providers import OAuthTokenManager

    manager = OAuthTokenManager()

    # Check if Claude Code credentials exist
    if not manager.CLAUDE_CODE_CREDS.exists():
        console.print("[red]Claude Code credentials not found.[/red]")
        console.print(f"Expected at: {manager.CLAUDE_CODE_CREDS}")
        console.print("\nMake sure you've logged into Claude Code first:")
        console.print("  [cyan]claude login[/cyan]")
        raise typer.Exit(1)

    # Load and verify credentials
    credentials = manager.load_credentials()

    if credentials:
        # Copy to agent credentials location
        manager.save_credentials(credentials)

        console.print("[green]Credentials imported successfully![/green]")
        console.print(f"Subscription: {credentials.subscription_type}")
        console.print(f"Expires in: {credentials.expires_in_seconds() // 60} minutes")
        console.print(f"Saved to: {manager.credentials_path}")
    else:
        console.print("[red]Failed to load credentials.[/red]")
        raise typer.Exit(1)


@auth_app.command("test")
def auth_test():
    """Test the OAuth connection with a simple API call."""
    from providers import test_oauth_connection

    console.print("Testing OAuth connection...")

    success = asyncio.run(test_oauth_connection())

    if success:
        console.print("[green]Connection successful! OAuth authentication is working.[/green]")
    else:
        console.print("[red]Connection failed. Check your credentials.[/red]")
        raise typer.Exit(1)


@auth_app.command("logout")
def auth_logout():
    """Clear stored OAuth credentials."""
    from providers import OAuthTokenManager

    manager = OAuthTokenManager()

    if manager.credentials_path.exists():
        manager.credentials_path.unlink()
        console.print("[green]Credentials cleared.[/green]")
    else:
        console.print("No credentials to clear.")


@app.command()
def version():
    """Show version information."""
    console.print(Panel(
        "[bold]Personal Agent Framework[/bold]\n"
        "Version: 0.1.0\n"
        "A local-first, stateful AI assistant",
        title="About",
    ))


@app.command("telegram-auth")
def telegram_auth():
    """Authenticate Telegram user account for sending messages.

    This allows the agent to send Telegram messages to any of your contacts
    (not just users who have interacted with the bot).

    Setup:
    1. Go to https://my.telegram.org/apps
    2. Log in and create an application
    3. Save credentials to ~/.agent/telegram_api.json:
       {"api_id": 12345, "api_hash": "your_hash"}
    4. Run this command and enter your phone + verification code
    """
    from skills.builtin.telegram_user import telegram_authenticate

    console.print(Panel(
        "[bold]Telegram User Authentication[/bold]\n\n"
        "This will authenticate your personal Telegram account.\n"
        "You'll need:\n"
        "1. API credentials from https://my.telegram.org/apps\n"
        "2. Your phone number\n"
        "3. Verification code (sent to Telegram)",
        title="Setup",
    ))

    success = asyncio.run(telegram_authenticate())

    if success:
        console.print("\n[green]Telegram authenticated successfully![/green]")
        console.print("The agent can now send messages to your contacts.")
        console.print("\nUsage: Ask the agent to 'send a telegram message to [contact]'")
    else:
        console.print("\n[red]Authentication failed.[/red]")
        raise typer.Exit(1)


@app.command("telegram-status")
def telegram_status():
    """Check Telegram user account connection status."""
    from skills.builtin.telegram_user import TelegramUserSkill

    async def check_status():
        skill = TelegramUserSkill()
        return await skill.status()

    status = asyncio.run(check_status())
    console.print(status)


def main():
    """Entry point."""
    app()


if __name__ == "__main__":
    main()
