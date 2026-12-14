"""Configuration loading and management."""

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from .schema import Config


def get_default_config() -> Config:
    """Get default configuration."""
    return Config()


def load_config(
    config_path: str | Path | None = None,
    env_file: str | Path | None = None,
) -> Config:
    """Load configuration from file and environment.

    Configuration is loaded in order of precedence:
    1. Default values
    2. Config file (YAML)
    3. Environment variables

    Args:
        config_path: Path to YAML config file
        env_file: Path to .env file

    Returns:
        Loaded Config object
    """
    # Load environment variables from .env file
    if env_file:
        load_dotenv(env_file)
    else:
        # Try default locations
        for path in [".env", "~/.agent/.env"]:
            expanded = Path(path).expanduser()
            if expanded.exists():
                load_dotenv(expanded)
                break

    # Start with defaults
    config_dict: dict[str, Any] = {}

    # Load from YAML file if provided
    if config_path:
        config_path = Path(config_path).expanduser()
        if config_path.exists():
            with open(config_path) as f:
                file_config = yaml.safe_load(f)
                if file_config:
                    config_dict = file_config
    else:
        # Try default locations
        for path in ["config.yaml", "~/.agent/config.yaml"]:
            expanded = Path(path).expanduser()
            if expanded.exists():
                with open(expanded) as f:
                    file_config = yaml.safe_load(f)
                    if file_config:
                        config_dict = file_config
                break

    # Override with environment variables
    config_dict = _apply_env_overrides(config_dict)

    return Config(**config_dict)


def _apply_env_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Apply environment variable overrides to config.

    Environment variables follow the pattern:
    AGENT_<SECTION>_<KEY>=value

    Examples:
    - AGENT_PROVIDER_MODEL=gpt-4
    - AGENT_PROVIDER_API_KEY=sk-xxx
    - AGENT_MEMORY_DB_PATH=/custom/path
    """
    # Ensure nested dicts exist
    if "agent" not in config:
        config["agent"] = {}
    if "provider" not in config.get("agent", {}):
        config["agent"]["provider"] = {}
    if "memory" not in config.get("agent", {}):
        config["agent"]["memory"] = {}
    if "identity" not in config.get("agent", {}):
        config["agent"]["identity"] = {}

    # Select the model before loading provider-specific credentials.
    provider = config["agent"]["provider"]
    if model := os.environ.get("AGENT_MODEL"):
        provider["model"] = model
    model = provider.get("model", "")
    if model.startswith(("gemini-", "gemini/")) or provider.get("name") == "gemini":
        provider["name"] = "gemini"
        if api_key := os.environ.get("GEMINI_API_KEY"):
            provider["api_key"] = api_key
    else:
        if api_key := os.environ.get("OPENAI_API_KEY"):
            provider["api_key"] = api_key
        if api_key := os.environ.get("ANTHROPIC_API_KEY"):
            provider["api_key"] = api_key
            provider["name"] = "anthropic"
    if api_base := os.environ.get("AGENT_API_BASE"):
        config["agent"]["provider"]["api_base"] = api_base

    # Memory settings
    if db_path := os.environ.get("AGENT_MEMORY_DB_PATH"):
        config["agent"]["memory"]["db_path"] = db_path

    # Workspace
    if workspace := os.environ.get("AGENT_WORKSPACE"):
        config["agent"]["workspace_dir"] = workspace

    # Channel tokens
    if "channels" not in config:
        config["channels"] = {}
    if "telegram" not in config["channels"]:
        config["channels"]["telegram"] = {}
    if "discord" not in config["channels"]:
        config["channels"]["discord"] = {}

    if token := os.environ.get("TELEGRAM_BOT_TOKEN"):
        config["channels"]["telegram"]["bot_token"] = token
        config["channels"]["telegram"]["enabled"] = True

    if token := os.environ.get("DISCORD_BOT_TOKEN"):
        config["channels"]["discord"]["bot_token"] = token
        config["channels"]["discord"]["enabled"] = True

    return config


def save_config(config: Config, path: str | Path) -> None:
    """Save configuration to a YAML file.

    Args:
        config: Configuration to save
        path: Output file path
    """
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        yaml.dump(config.model_dump(), f, default_flow_style=False, sort_keys=False)
