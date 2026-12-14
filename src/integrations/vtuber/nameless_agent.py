"""Custom agent for Open-LLM-VTuber integration.

This agent provides the VTuber with access to all personal agent skills:
Gmail, Calendar, Telegram, web search, memory, code execution, etc.

Installation:
    1. Copy this file to: Open-LLM-VTuber/src/open_llm_vtuber/agent/agents/
    2. Add import in agent_factory.py
    3. Configure in conf.yaml

Usage in conf.yaml:
    agent_settings:
        agent_type: "nameless_agent"
        nameless_agent:
            model: "claude-haiku-4-5-20251001"
            enable_web_search: true
            # Use forward slashes on Windows: "/path/to/Open-Agent-Vtuber"
            agent_project_path: ""  # Auto-detects from common locations if empty
"""

from __future__ import annotations

import sys
import re
import logging
import os
from pathlib import Path
from typing import AsyncIterator, List, Dict, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# These imports are from Open-LLM-VTuber's codebase
# They will be available when this file is placed in their project
try:
    from .agent_interface import AgentInterface
    from ..input_types import BatchInput, TextSource
    from ..output_types import (
        BaseOutput,
        SentenceOutput,
        AudioOutput,
        DisplayText,
        Actions,
    )
    VTUBER_IMPORTS_AVAILABLE = True
except ImportError:
    # For standalone testing/development
    VTUBER_IMPORTS_AVAILABLE = False
    AgentInterface = object
    BatchInput = Any
    BaseOutput = Any
    SentenceOutput = Any


@dataclass
class OpenAgentVTuberConfig:
    """Configuration for OpenAgentVTuber."""
    model: str = "claude-haiku-4-5-20251001"
    enable_web_search: bool = True
    agent_project_path: str = ""
    system_prompt: Optional[str] = None
    temperature: float = 0.7
    max_tool_iterations: int = 10

    # Emotion detection settings
    enable_emotion_detection: bool = True
    default_emotion: str = "neutral"


class OpenAgentVTuber(AgentInterface):
    """Personal agent with full skill access for Open-LLM-VTuber.

    This agent integrates the nameless personal agent project, providing
    access to skills like Gmail, Calendar, Telegram, web search, memory,
    code execution, and more through voice interaction.

    Features:
        - Claude or Gemini inference
        - 50+ tools via skills system
        - Personality from IDENTITY.yaml
        - Semantic memory with embeddings
        - Automatic emotion tagging for Live2D
    """

    # Emotion keywords to detect in responses
    EMOTION_PATTERNS = {
        "happy": r"\b(happy|glad|great|awesome|wonderful|excited|love|thank)\b",
        "sad": r"\b(sad|sorry|unfortunately|regret|disappoint|miss)\b",
        "angry": r"\b(angry|frustrat|annoy|hate|stupid|ridiculous)\b",
        "surprised": r"\b(wow|amazing|incredible|unbelievable|really\?|no way)\b",
        "fear": r"\b(afraid|scared|worried|concern|danger|careful)\b",
        "disgust": r"\b(disgust|gross|ew|yuck|terrible|awful)\b",
    }

    def __init__(
        self,
        model: str = "claude-haiku-4-5-20251001",
        enable_web_search: bool = True,
        agent_project_path: str = "",
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tool_iterations: int = 10,
        enable_emotion_detection: bool = True,
        **kwargs,
    ):
        """Initialize the OpenAgentVTuber.

        Args:
            model: Claude model ID or Gemini model ID with an optional gemini/ prefix
            enable_web_search: Enable Claude's native search. The WebSkill is also available with Gemini.
            agent_project_path: Path to Open-Agent-Vtuber (auto-detected if empty)
            system_prompt: Override system prompt (uses IDENTITY.yaml if None)
            temperature: LLM temperature
            max_tool_iterations: Max tool call iterations per request
            enable_emotion_detection: Auto-detect emotions for Live2D
            **kwargs: Additional arguments (ignored for compatibility)
        """
        self.config = OpenAgentVTuberConfig(
            model=model,
            enable_web_search=enable_web_search,
            agent_project_path=agent_project_path,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tool_iterations=max_tool_iterations,
            enable_emotion_detection=enable_emotion_detection,
        )

        self._memory: List[Dict[str, Any]] = []

        # Lazy initialization
        self._provider = None
        self._skill_registry = None
        self._tool_executor = None
        self._tools_list = None
        self._identity_manager = None
        self._semantic_memory = None
        self._initialized = False

    async def _ensure_initialized(self):
        """Lazy initialization of agent components."""
        if self._initialized:
            return

        # Determine agent project path
        project_path = self.config.agent_project_path
        if not project_path:
            # Try common locations (cross-platform)
            possible_paths = [
                Path.home() / "Open-Agent-Vtuber",
                Path.home() / "namelessProject",
                Path.home() / "projects" / "Open-Agent-Vtuber",
                Path.home() / "Documents" / "Open-Agent-Vtuber",
            ]
            for p in possible_paths:
                if (p / "src").exists():
                    project_path = str(p)
                    break

        if not project_path:
            raise RuntimeError(
                "Could not find Open-Agent-Vtuber. "
                "Set agent_project_path in configuration."
            )

        # Add to Python path
        src_path = str(Path(project_path) / "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)

        logger.info(f"Loading agent from: {project_path}")

        # Now import agent components
        from dotenv import load_dotenv
        from providers import AnthropicOAuthProvider, LiteLLMProvider
        from skills import SkillRegistry
        from skills.builtin import (
            FileSystemSkill, ShellSkill, WebSkill, MemorySkill, NotesSkill,
            NotificationSkill, GmailAPISkill, WeatherSkill, TelegramUserSkill,
            ClipboardSkill, ScreenshotSkill, CodeSkill, CalendarSkill
        )
        from agent import SkillsIntegration
        from memory import SQLiteMemoryStore, SemanticMemory
        from providers import OllamaEmbeddingProvider
        from personalization import IdentityManager

        load_dotenv(Path(project_path) / ".env")
        workspace = Path.home() / ".agent"
        workspace.mkdir(parents=True, exist_ok=True)

        if self.config.model.startswith(("gemini-", "gemini/")):
            if not os.getenv("GEMINI_API_KEY"):
                raise RuntimeError("Set GEMINI_API_KEY in the environment or the agent project's .env file.")
            self._provider = LiteLLMProvider(default_model=self.config.model, api_base=None, timeout=120.0)
        else:
            self._provider = AnthropicOAuthProvider(
                default_model=self.config.model,
                timeout=120.0,
                enable_web_search=self.config.enable_web_search,
            )

        # Set up memory
        db_path = workspace / "memory.db"
        store = SQLiteMemoryStore(str(db_path))

        try:
            embeddings = OllamaEmbeddingProvider()
            self._semantic_memory = SemanticMemory(store, embeddings)
        except Exception as e:
            logger.warning(f"Could not initialize semantic memory: {e}")
            self._semantic_memory = None

        # Set up skills
        self._skill_registry = SkillRegistry()
        self._skill_registry.register(FileSystemSkill(workspace=workspace))
        self._skill_registry.register(ShellSkill(workspace=workspace, timeout=30))
        self._skill_registry.register(WebSkill())
        if self._semantic_memory:
            self._skill_registry.register(MemorySkill(self._semantic_memory))
        self._skill_registry.register(NotesSkill(workspace=workspace))
        self._skill_registry.register(NotificationSkill())
        self._skill_registry.register(GmailAPISkill(workspace=workspace))
        self._skill_registry.register(WeatherSkill())
        self._skill_registry.register(ClipboardSkill())
        self._skill_registry.register(ScreenshotSkill())
        self._skill_registry.register(CodeSkill())
        self._skill_registry.register(CalendarSkill(workspace=workspace))

        # Try to add Telegram skill (may fail if not configured)
        try:
            self._skill_registry.register(TelegramUserSkill())
        except Exception as e:
            logger.warning(f"TelegramUserSkill not available: {e}")

        integration = SkillsIntegration(self._skill_registry)
        self._tools_list = integration.tools
        self._tool_executor = integration.executor

        # Set up identity
        self._identity_manager = IdentityManager(workspace)

        logger.info(f"OpenAgentVTuber initialized with {len(self._tools_list)} tools")
        self._initialized = True

    def _build_system_prompt(self) -> str:
        """Build system prompt from identity or override."""
        if self.config.system_prompt:
            return self.config.system_prompt

        identity = self._identity_manager.identity

        # Build tools description
        tools_desc = "\n".join(
            f"- {t.name}: {t.description}"
            for t in self._tools_list[:40]
        )
        if len(self._tools_list) > 40:
            tools_desc += f"\n- ... and {len(self._tools_list) - 40} more tools"

        base_prompt = self._identity_manager.build_system_prompt(
            identity=identity,
            tools_description=tools_desc,
        )

        # Add VTuber-specific instructions
        vtuber_instructions = """

## Voice Interaction Guidelines

You are speaking through a VTuber avatar with voice synthesis. Keep these in mind:

1. **Concise responses**: Keep answers brief and conversational for natural speech flow
2. **Avoid special characters**: Don't use markdown, bullet points, or formatting that doesn't translate to speech
3. **Natural language**: Use contractions and conversational tone
4. **No URLs in speech**: Describe links instead of reading them
5. **Numbers**: Speak numbers naturally (e.g., "twenty-three" not "23")
6. **Emotions**: Express emotions naturally - the system will detect them for avatar animation
"""

        reply_language = os.getenv("VTUBER_REPLY_LANGUAGE", "").strip().lower()
        if reply_language in {"en", "ko"}:
            language = "English" if reply_language == "en" else "Korean"
            vtuber_instructions += (
                f"\nReply in natural {language} by default, including to short or mixed-language "
                "speech transcripts. Use another language when the user explicitly requests it.\n"
            )
        return base_prompt + vtuber_instructions

    def _detect_emotion(self, text: str) -> str:
        """Detect emotion from text for Live2D expression.

        Args:
            text: Response text to analyze

        Returns:
            Emotion string (happy, sad, angry, surprised, fear, disgust, neutral)
        """
        if not self.config.enable_emotion_detection:
            return self.config.default_emotion

        text_lower = text.lower()

        # Check each emotion pattern
        emotion_scores = {}
        for emotion, pattern in self.EMOTION_PATTERNS.items():
            matches = len(re.findall(pattern, text_lower, re.IGNORECASE))
            if matches > 0:
                emotion_scores[emotion] = matches

        if emotion_scores:
            # Return emotion with highest score
            return max(emotion_scores, key=emotion_scores.get)

        return self.config.default_emotion

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences for TTS.

        Args:
            text: Full response text

        Returns:
            List of sentences
        """
        # Remove any emotion tags that might be in the text
        text = re.sub(r'\[(\w+)\]', '', text)

        # Split on sentence-ending punctuation, keeping the punctuation
        sentences = re.split(r'(?<=[.!?])\s+', text)

        # Filter empty strings and strip whitespace
        sentences = [s.strip() for s in sentences if s.strip()]

        return sentences

    def _clean_for_tts(self, text: str) -> str:
        """Clean text for TTS output.

        Args:
            text: Raw text

        Returns:
            Cleaned text suitable for speech
        """
        # Remove markdown formatting
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)  # Bold
        text = re.sub(r'\*(.+?)\*', r'\1', text)      # Italic
        text = re.sub(r'`(.+?)`', r'\1', text)        # Code
        text = re.sub(r'#{1,6}\s*', '', text)         # Headers

        # Remove URLs but keep description
        text = re.sub(r'\[(.+?)\]\(.+?\)', r'\1', text)  # Markdown links
        text = re.sub(r'https?://\S+', 'link', text)     # Raw URLs

        # Remove bullet points
        text = re.sub(r'^\s*[-*•]\s*', '', text, flags=re.MULTILINE)

        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()

        return text

    async def chat(self, user_input: BatchInput) -> AsyncIterator[BaseOutput]:
        """Process user input and yield responses.

        This is the main entry point called by Open-LLM-VTuber.

        Args:
            user_input: Input from VTuber system (speech-to-text result)

        Yields:
            SentenceOutput with text for TTS and display
        """
        await self._ensure_initialized()

        from providers.base import Message, MessageRole, ImageContent

        # Extract text from BatchInput
        input_text = ""
        if hasattr(user_input, 'texts') and user_input.texts:
            # Combine all text inputs
            input_text = " ".join(
                t.content for t in user_input.texts
                if hasattr(t, 'content') and t.content
            )
        elif hasattr(user_input, 'text'):
            input_text = user_input.text
        else:
            input_text = str(user_input)

        reply_language = os.getenv("VTUBER_REPLY_LANGUAGE", "").strip().lower()
        use_korean = reply_language == "ko" or (
            reply_language != "en" and bool(re.search(r"[가-힣]", input_text))
        )

        # Extract images from BatchInput (for visual perception)
        images = []
        if hasattr(user_input, 'images') and user_input.images:
            for img in user_input.images:
                if hasattr(img, 'data') and img.data:
                    images.append(ImageContent(
                        data=img.data,
                        media_type=getattr(img, 'mime_type', 'image/jpeg'),
                    ))

        if not input_text.strip() and not images:
            message = "잘 못 들었어요. 다시 말씀해 주세요." if use_korean else "I didn't catch that."
            yield SentenceOutput(
                display_text=DisplayText(text=message),
                tts_text=message,
                actions=Actions(),
            )
            return

        logger.debug("Processing VTuber turn with %d image(s)", len(images))

        # Add user message to conversation memory (text only for memory)
        self._memory.append({
            "role": "user",
            "content": input_text,
        })

        # Build messages list for LLM
        messages = [
            Message(role=MessageRole.SYSTEM, content=self._build_system_prompt())
        ]
        for i, msg in enumerate(self._memory[-20:]):  # Keep last 20 turns
            role = MessageRole.USER if msg["role"] == "user" else MessageRole.ASSISTANT
            # Add images only to the current (last) user message
            is_last_user_msg = (i == len(self._memory[-20:]) - 1 and role == MessageRole.USER)
            if is_last_user_msg and images:
                messages.append(Message(role=role, content=msg["content"], images=images))
            else:
                messages.append(Message(role=role, content=msg["content"]))

        # Process with tools - allow multiple tool call iterations
        full_response = ""
        iteration = 0

        while iteration < self.config.max_tool_iterations:
            iteration += 1

            try:
                response = await self._provider.chat(
                    messages=messages,
                    tools=self._tools_list,
                    temperature=self.config.temperature,
                )
            except Exception as e:
                logger.error("VTuber provider error: %s (HTTP status: %s)", type(e).__name__, getattr(e, "status_code", None))
                message = "응답을 처리하지 못했어요. 다시 시도해 주세요." if use_korean else "I couldn't process that. Please try again."
                yield SentenceOutput(
                    display_text=DisplayText(text=message),
                    tts_text=message,
                    actions=Actions(expressions=["sad"]),
                )
                return

            # Handle tool calls
            if response.tool_calls and self._tool_executor:
                messages.append(Message(
                    role=MessageRole.ASSISTANT,
                    content=response.content or "",
                    tool_calls=response.tool_calls,
                ))

                for tool_call in response.tool_calls:
                    logger.info(f"Executing tool: {tool_call.name}")
                    try:
                        result = await self._tool_executor(
                            tool_call.name,
                            tool_call.arguments
                        )
                    except Exception as e:
                        logger.error(f"Tool error: {e}")
                        result = f"Error executing tool: {e}"

                    messages.append(Message(
                        role=MessageRole.TOOL,
                        content=str(result),
                        name=tool_call.name,
                        tool_call_id=tool_call.id,
                    ))

                # Continue loop to let model process tool results
                continue

            # Final response - no more tool calls
            if response.content:
                full_response = response.content
                break

        if not full_response:
            message = "응답을 생성하지 못했어요." if use_korean else "I couldn't generate a response."
            yield SentenceOutput(
                display_text=DisplayText(text=message),
                tts_text=message,
                actions=Actions(),
            )
            return

        # Add assistant response to memory
        self._memory.append({
            "role": "assistant",
            "content": full_response,
        })

        # Detect overall emotion for the response
        emotion = self._detect_emotion(full_response)
        logger.debug(f"Detected emotion: {emotion}")

        # Split into sentences and yield for TTS
        sentences = self._split_sentences(full_response)

        for i, sentence in enumerate(sentences):
            if not sentence:
                continue

            tts_text = self._clean_for_tts(sentence)

            # Only set emotion on first sentence
            actions = Actions(expressions=[emotion]) if i == 0 else Actions()

            yield SentenceOutput(
                display_text=DisplayText(text=sentence),
                tts_text=tts_text,
                actions=actions,
            )

    def handle_interrupt(self, heard_response: str) -> None:
        """Handle user interruption.

        Called when user interrupts the AI mid-response.

        Args:
            heard_response: Part of response heard before interruption
        """
        if self._memory and self._memory[-1]["role"] == "assistant":
            # Truncate last response to what was heard
            self._memory[-1]["content"] = heard_response + " [Interrupted]"
        logger.info(f"Interrupted after: {heard_response[:50]}...")

    def set_memory_from_history(
        self,
        conf_uid: str,
        history_uid: str,
    ) -> None:
        """Load conversation history.

        Called by Open-LLM-VTuber to restore conversation state.
        This must be synchronous to match the AgentInterface.

        Args:
            conf_uid: Configuration unique identifier
            history_uid: Unique identifier for history
        """
        # For now, start fresh
        # Future: Could load from Open-LLM-VTuber's history files
        self._memory = []
        logger.info(f"Memory initialized for history: {history_uid} (conf: {conf_uid})")


# For standalone testing
# Compatibility with the host’s existing NamelessAgent factory import.
NamelessAgent = OpenAgentVTuber
NamelessAgentConfig = OpenAgentVTuberConfig


if __name__ == "__main__":
    import asyncio

    async def test():
        # Auto-detect project path (cross-platform)
        agent = OpenAgentVTuber(
            agent_project_path=""  # Will auto-detect from common locations
        )

        # Mock input for testing
        class MockInput:
            def __init__(self, text):
                self.text = text
                self.texts = None

        test_input = MockInput("What's the weather like today?")

        async for output in agent.chat(test_input):
            print(f"Output: {output}")

    asyncio.run(test())
