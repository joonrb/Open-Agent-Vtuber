"""Telegram User Account skill using Telethon.

Allows sending messages to any Telegram contact using your personal account.
Unlike bots, this can message anyone in your contacts without them initiating first.

Setup:
1. Get API credentials from https://my.telegram.org/apps
2. Run: python -m src.cli.commands telegram-auth
3. Enter phone number and verification code
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from ..base import BaseSkill, skill_function

logger = logging.getLogger(__name__)

# Telethon import
try:
    from telethon import TelegramClient
    from telethon.tl.types import User, Chat, Channel
    from telethon.tl.functions.contacts import GetContactsRequest, SearchRequest
    from telethon.errors import SessionPasswordNeededError
    TELETHON_AVAILABLE = True
except ImportError:
    TELETHON_AVAILABLE = False
    TelegramClient = None


class TelegramUserSkill(BaseSkill):
    """Send Telegram messages using your personal account.

    This skill uses Telethon to act as your Telegram user account,
    allowing you to send messages to any contact (not just bot users).

    Setup required:
    1. Get api_id and api_hash from https://my.telegram.org/apps
    2. Save credentials to ~/.agent/telegram_api.json
    3. Run authentication once to create session
    """

    def __init__(
        self,
        credentials_path: Path | None = None,
        session_path: Path | None = None,
    ):
        """Initialize Telegram user skill.

        Args:
            credentials_path: Path to telegram_api.json with api_id and api_hash
            session_path: Path to store session file
        """
        if not TELETHON_AVAILABLE:
            raise ImportError(
                "Telethon is not installed. Install with: pip install telethon"
            )

        self._credentials_path = credentials_path or Path.home() / ".agent" / "telegram_api.json"
        self._session_path = session_path or Path.home() / ".agent" / "telegram_session"
        self._client: TelegramClient | None = None
        self._credentials: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return "tg"

    @property
    def description(self) -> str:
        return "Send Telegram messages to contacts using your personal account"

    def _load_credentials(self) -> dict[str, Any] | None:
        """Load API credentials from file."""
        if self._credentials:
            return self._credentials

        if not self._credentials_path.exists():
            return None

        try:
            self._credentials = json.loads(self._credentials_path.read_text())
            return self._credentials
        except Exception as e:
            logger.error(f"Failed to load Telegram credentials: {e}")
            return None

    async def _get_client(self) -> TelegramClient | None:
        """Get or create Telegram client."""
        if self._client and self._client.is_connected():
            return self._client

        creds = self._load_credentials()
        if not creds:
            return None

        api_id = creds.get("api_id")
        api_hash = creds.get("api_hash")

        if not api_id or not api_hash:
            return None

        try:
            self._client = TelegramClient(
                str(self._session_path),
                api_id,
                api_hash,
            )
            await self._client.connect()

            if not await self._client.is_user_authorized():
                logger.warning("Telegram session not authorized. Run telegram-auth first.")
                return None

            return self._client
        except Exception as e:
            logger.error(f"Failed to connect to Telegram: {e}")
            return None

    async def close(self):
        """Disconnect client."""
        if self._client:
            await self._client.disconnect()
            self._client = None

    async def _find_user_by_name(self, name: str):
        """Find a user by display name from contacts.

        Args:
            name: Display name to search for

        Returns:
            User entity or None
        """
        client = await self._get_client()
        if not client:
            return None

        try:
            result = await client(GetContactsRequest(hash=0))
            users = result.users if hasattr(result, 'users') else []
            name_lower = name.lower()

            for user in users:
                full_name = f"{user.first_name or ''} {user.last_name or ''}".strip().lower()
                first_name = (user.first_name or "").lower()
                last_name = (user.last_name or "").lower()

                # Match full name, first name, or last name
                if (name_lower == full_name or
                    name_lower == first_name or
                    name_lower == last_name or
                    name_lower in full_name):
                    return user

            return None
        except Exception:
            return None

    @skill_function(description="Send a Telegram message to a contact by name or username")
    async def send(self, recipient: str, message: str) -> str:
        """Send a message to a Telegram contact.

        Args:
            recipient: Contact name, @username, or phone number
            message: Message text to send

        Returns:
            Confirmation or error message
        """
        client = await self._get_client()
        if not client:
            return (
                "Telegram not configured. Please:\n"
                "1. Get API credentials from https://my.telegram.org/apps\n"
                "2. Save to ~/.agent/telegram_api.json\n"
                "3. Run: python -m src.cli.commands telegram-auth"
            )

        entity = None
        name = recipient

        try:
            # First, try direct lookup (works for @username, phone, user_id)
            if recipient.startswith('@') or recipient.startswith('+') or recipient.isdigit():
                entity = await client.get_entity(recipient)
            else:
                # Try to find by display name in contacts
                entity = await self._find_user_by_name(recipient)

                if not entity:
                    # Try direct lookup as fallback
                    try:
                        entity = await client.get_entity(recipient)
                    except Exception:
                        pass

            if not entity:
                return (
                    f"Could not find contact: {recipient}\n"
                    f"Try using:\n"
                    f"- @username (e.g., @johndoe)\n"
                    f"- Phone number (e.g., +1234567890)\n"
                    f"- Exact name as in contacts"
                )

            # Send the message
            await client.send_message(entity, message)

            # Get display name for confirmation
            if isinstance(entity, User):
                name = f"{entity.first_name or ''} {entity.last_name or ''}".strip()
                name = name or entity.username or recipient
            else:
                name = getattr(entity, 'title', recipient)

            return f"Message sent to {name}"

        except Exception as e:
            return f"Failed to send message: {e}"

    @skill_function(description="List your Telegram contacts")
    async def contacts(self, limit: int = 20) -> str:
        """List Telegram contacts.

        Args:
            limit: Maximum number of contacts to return

        Returns:
            List of contacts
        """
        client = await self._get_client()
        if not client:
            return "Telegram not configured. Run telegram-auth first."

        try:
            # Use raw API to get contacts
            result = await client(GetContactsRequest(hash=0))
            contacts = result.users[:limit] if hasattr(result, 'users') else []

            if not contacts:
                return "No contacts found."

            lines = ["Your Telegram contacts:"]
            for user in contacts:
                name = f"{user.first_name or ''} {user.last_name or ''}".strip()
                username = f"@{user.username}" if user.username else ""
                phone = getattr(user, 'phone', '') or ""

                display = name or username or phone or "Unknown"
                if username and name:
                    display = f"{name} ({username})"

                lines.append(f"- {display}")

            return "\n".join(lines)

        except Exception as e:
            return f"Failed to get contacts: {e}"

    @skill_function(description="Search for a Telegram contact by name")
    async def find(self, query: str) -> str:
        """Search contacts by name.

        Args:
            query: Name or username to search for

        Returns:
            Matching contacts
        """
        client = await self._get_client()
        if not client:
            return "Telegram not configured. Run telegram-auth first."

        try:
            # Get all contacts first
            result = await client(GetContactsRequest(hash=0))
            users = result.users if hasattr(result, 'users') else []
            query_lower = query.lower()

            matches = []
            for user in users:
                name = f"{user.first_name or ''} {user.last_name or ''}".strip().lower()
                username = (user.username or "").lower()

                if query_lower in name or query_lower in username:
                    display_name = f"{user.first_name or ''} {user.last_name or ''}".strip()
                    username_str = f"@{user.username}" if user.username else ""
                    matches.append(f"- {display_name} {username_str}".strip())

            if not matches:
                # Try global search as fallback
                try:
                    search_result = await client(SearchRequest(q=query, limit=10))
                    for user in search_result.users:
                        display_name = f"{user.first_name or ''} {user.last_name or ''}".strip()
                        username_str = f"@{user.username}" if user.username else ""
                        matches.append(f"- {display_name} {username_str}".strip())
                except Exception:
                    pass

            if not matches:
                return f"No contacts found matching '{query}'"

            return f"Contacts matching '{query}':\n" + "\n".join(matches[:10])

        except Exception as e:
            return f"Search failed: {e}"

    @skill_function(description="Get recent messages from a chat")
    async def recent(self, contact: str, limit: int = 5) -> str:
        """Get recent messages from a contact or chat.

        Args:
            contact: Contact name, @username, or chat name
            limit: Number of messages to retrieve (max 20)

        Returns:
            Recent messages
        """
        client = await self._get_client()
        if not client:
            return "Telegram not configured. Run telegram-auth first."

        limit = min(limit, 20)

        try:
            entity = await client.get_entity(contact)
            messages = await client.get_messages(entity, limit=limit)

            if not messages:
                return f"No messages found with {contact}"

            lines = [f"Recent messages with {contact}:"]
            for msg in reversed(messages):
                if msg.text:
                    sender = "You" if msg.out else contact
                    text = msg.text[:100] + "..." if len(msg.text) > 100 else msg.text
                    lines.append(f"[{sender}]: {text}")

            return "\n".join(lines)

        except ValueError:
            return f"Could not find: {contact}"
        except Exception as e:
            return f"Failed to get messages: {e}"

    @skill_function(description="Check Telegram connection status")
    async def status(self) -> str:
        """Check if Telegram is connected and authorized.

        Returns:
            Connection status
        """
        creds = self._load_credentials()
        if not creds:
            return (
                "Status: Not configured\n\n"
                "To set up:\n"
                "1. Go to https://my.telegram.org/apps\n"
                "2. Create an app to get api_id and api_hash\n"
                "3. Save to ~/.agent/telegram_api.json:\n"
                '   {"api_id": 12345, "api_hash": "your_hash"}\n'
                "4. Run: python -m src.cli.commands telegram-auth"
            )

        client = await self._get_client()
        if not client:
            return (
                "Status: Credentials found but not authenticated\n"
                "Run: python -m src.cli.commands telegram-auth"
            )

        try:
            me = await client.get_me()
            name = f"{me.first_name or ''} {me.last_name or ''}".strip()
            username = f"@{me.username}" if me.username else ""
            phone = me.phone or ""

            return (
                f"Status: Connected\n"
                f"Account: {name} {username}\n"
                f"Phone: +{phone}"
            )
        except Exception as e:
            return f"Status: Error - {e}"


async def telegram_authenticate(
    credentials_path: Path | None = None,
    session_path: Path | None = None,
) -> bool:
    """Interactive authentication for Telegram.

    Run this once to create a session file.

    Args:
        credentials_path: Path to telegram_api.json
        session_path: Path to store session

    Returns:
        True if authenticated successfully
    """
    if not TELETHON_AVAILABLE:
        print("Error: Telethon not installed. Run: pip install telethon")
        return False

    credentials_path = credentials_path or Path.home() / ".agent" / "telegram_api.json"
    session_path = session_path or Path.home() / ".agent" / "telegram_session"

    # Load credentials
    if not credentials_path.exists():
        print(f"Error: Credentials file not found: {credentials_path}")
        print()
        print("To set up:")
        print("1. Go to https://my.telegram.org/apps")
        print("2. Log in with your phone number")
        print("3. Create a new application")
        print("4. Copy api_id and api_hash")
        print(f"5. Create {credentials_path} with:")
        print('   {"api_id": 12345, "api_hash": "your_api_hash_here"}')
        return False

    try:
        creds = json.loads(credentials_path.read_text())
        api_id = creds.get("api_id")
        api_hash = creds.get("api_hash")

        if not api_id or not api_hash:
            print("Error: api_id and api_hash required in credentials file")
            return False

    except Exception as e:
        print(f"Error reading credentials: {e}")
        return False

    # Create client and authenticate
    client = TelegramClient(str(session_path), api_id, api_hash)

    try:
        await client.connect()

        if await client.is_user_authorized():
            me = await client.get_me()
            print(f"Already authenticated as: {me.first_name} (@{me.username})")
            return True

        # Need to authenticate
        phone = input("Enter your phone number (with country code, e.g., +1234567890): ")
        await client.send_code_request(phone)

        code = input("Enter the code you received: ")

        try:
            await client.sign_in(phone, code)
        except SessionPasswordNeededError:
            password = input("Two-factor authentication enabled. Enter your password: ")
            await client.sign_in(password=password)

        me = await client.get_me()
        print(f"\nAuthenticated successfully as: {me.first_name} (@{me.username})")
        print(f"Session saved to: {session_path}.session")
        return True

    except Exception as e:
        print(f"Authentication failed: {e}")
        return False

    finally:
        await client.disconnect()
