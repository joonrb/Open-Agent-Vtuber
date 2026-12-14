"""Open-LLM-VTuber integration.

This module provides a custom agent that integrates with Open-LLM-VTuber,
giving the VTuber access to all agent skills (Gmail, Calendar, Telegram, etc.).

Usage:
    1. Copy nameless_agent.py to Open-LLM-VTuber/src/open_llm_vtuber/agent/agents/
    2. Register in agent_factory.py
    3. Configure in conf.yaml with agent_type: "nameless_agent"
"""

from .nameless_agent import OpenAgentVTuber

__all__ = ["OpenAgentVTuber"]
