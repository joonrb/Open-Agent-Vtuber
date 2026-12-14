"""Telegram channel adapter using python-telegram-bot.

Provides integration with Telegram Bot API for messaging.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Awaitable

from .base import BaseChannel, ChannelConfig, ChannelMessage, ChannelStatus, MediaAttachment

# Import telegram library - installed via: pip install python-telegram-bot
try:
    from telegram import Update, Bot
    from telegram.ext import (
        Application,
        CommandHandler,
        MessageHandler,
        ContextTypes,
        filters,
    )
    from telegram.error import TelegramError
    TELEGRAM_AVAILABLE = True
except ImportError:
    TELEGRAM_AVAILABLE = False
    Update = None
    Bot = None
    Application = None


@dataclass
class TelegramConfig(ChannelConfig):
    """Telegram-specific configuration."""
    bot_token: str = ""
    # Webhook settings (optional, for production)
    webhook_url: str | None = None
    webhook_port: int = 8443
    # Polling settings (default, for development)
    use_polling: bool = True
    poll_interval: float = 1.0
    # Message settings
    parse_mode: str = "Markdown"  # "Markdown", "HTML", or None
    disable_web_preview: bool = True
    # Commands
    start_message: str = "Hello! I'm your AI assistant. Send me a message to chat."
    help_message: str = "Just send me a message and I'll respond. Use /start to restart."


class TelegramChannel(BaseChannel):
    """Telegram Bot channel adapter.

    Supports:
    - Receiving messages from users
    - Sending responses
    - /start and /help commands
    - User allowlist/blocklist
    - Markdown formatting

    Usage:
        config = TelegramConfig(
            name="telegram",
            bot_token="TOKEN",
            allowed_users=["123456789"],  # Optional: restrict to specific users
        )
        channel = TelegramChannel(config, bus, on_message_callback)
        await channel.start()
    """

    def __init__(
        self,
        config: TelegramConfig,
        bus,  # MessageBus
        on_message_callback: Callable[[ChannelMessage], Awaitable[str | None]] | None = None,
    ):
        """Initialize Telegram channel.

        Args:
            config: Telegram configuration
            bus: Message bus
            on_message_callback: Callback for processing messages
        """
        if not TELEGRAM_AVAILABLE:
            raise ImportError(
                "python-telegram-bot is not installed. "
                "Install it with: pip install python-telegram-bot"
            )

        super().__init__(config, bus, on_message_callback)
        self.telegram_config = config
        self._app: Application | None = None
        self._bot: Bot | None = None

    async def start(self) -> None:
        """Connect to Telegram and start listening for messages."""
        if not self.telegram_config.bot_token:
            raise ValueError("Telegram bot_token is required")

        self._status = ChannelStatus.CONNECTING

        try:
            # Build the application
            self._app = (
                Application.builder()
                .token(self.telegram_config.bot_token)
                .build()
            )
            self._bot = self._app.bot

            # Add handlers
            self._app.add_handler(CommandHandler("start", self._handle_start))
            self._app.add_handler(CommandHandler("help", self._handle_help))
            self._app.add_handler(
                MessageHandler(filters.TEXT & ~filters.COMMAND, self._handle_message)
            )
            # Add handlers for media (photos, documents)
            self._app.add_handler(
                MessageHandler(filters.PHOTO, self._handle_photo)
            )
            self._app.add_handler(
                MessageHandler(filters.Document.ALL, self._handle_document)
            )

            # Initialize the application
            await self._app.initialize()
            await self._app.start()

            # Start polling or webhook
            if self.telegram_config.use_polling:
                # Start polling in background
                await self._app.updater.start_polling(
                    poll_interval=self.telegram_config.poll_interval,
                    drop_pending_updates=True,
                )
            else:
                # Webhook mode (for production)
                if self.telegram_config.webhook_url:
                    await self._app.updater.start_webhook(
                        listen="0.0.0.0",
                        port=self.telegram_config.webhook_port,
                        url_path=self.telegram_config.bot_token,
                        webhook_url=f"{self.telegram_config.webhook_url}/{self.telegram_config.bot_token}",
                    )

            self._status = ChannelStatus.CONNECTED

            # Get bot info
            bot_info = await self._bot.get_me()
            print(f"Telegram bot connected: @{bot_info.username}")

        except Exception as e:
            self._status = ChannelStatus.ERROR
            self._last_error = str(e)
            raise

    async def stop(self) -> None:
        """Disconnect from Telegram gracefully."""
        if self._app:
            try:
                # Stop updater (polling/webhook)
                if self._app.updater.running:
                    await self._app.updater.stop()
                # Stop application
                await self._app.stop()
                await self._app.shutdown()
            except Exception as e:
                self._last_error = str(e)
            finally:
                self._app = None
                self._bot = None

        self._status = ChannelStatus.DISCONNECTED

    async def send(
        self,
        recipient_id: str,
        content: str,
        reply_to_id: str | None = None,
        **kwargs: Any,
    ) -> bool:
        """Send a message to a Telegram chat.

        Args:
            recipient_id: Chat ID to send to
            content: Message text
            reply_to_id: Optional message ID to reply to
            **kwargs: Additional options (e.g., parse_mode)

        Returns:
            True if sent successfully
        """
        if not self._bot or not self.is_connected:
            return False

        try:
            # Prepare send options
            parse_mode = kwargs.get("parse_mode", self.telegram_config.parse_mode)
            disable_preview = kwargs.get(
                "disable_web_page_preview",
                self.telegram_config.disable_web_preview
            )

            # Handle long messages by splitting
            max_length = self.config.max_message_length
            messages_to_send = self._split_message(content, max_length)

            for i, msg_part in enumerate(messages_to_send):
                # Only reply to the first message
                reply_id = int(reply_to_id) if reply_to_id and i == 0 else None

                await self._bot.send_message(
                    chat_id=int(recipient_id),
                    text=msg_part,
                    parse_mode=parse_mode,
                    disable_web_page_preview=disable_preview,
                    reply_to_message_id=reply_id,
                )

            return True

        except TelegramError as e:
            self._last_error = str(e)
            # If markdown fails, try without formatting
            if "parse" in str(e).lower():
                try:
                    await self._bot.send_message(
                        chat_id=int(recipient_id),
                        text=content[:max_length],
                    )
                    return True
                except Exception:
                    pass
            return False
        except Exception as e:
            self._last_error = str(e)
            return False

    def _split_message(self, content: str, max_length: int) -> list[str]:
        """Split a long message into chunks.

        Args:
            content: Full message content
            max_length: Maximum length per message

        Returns:
            List of message parts
        """
        if len(content) <= max_length:
            return [content]

        parts = []
        while content:
            if len(content) <= max_length:
                parts.append(content)
                break

            # Try to split at newline
            split_pos = content.rfind("\n", 0, max_length)
            if split_pos == -1:
                # No newline, split at space
                split_pos = content.rfind(" ", 0, max_length)
            if split_pos == -1:
                # No space, hard split
                split_pos = max_length

            parts.append(content[:split_pos])
            content = content[split_pos:].lstrip()

        return parts

    async def _handle_start(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Handle /start command."""
        if not update.effective_chat or not update.effective_user:
            return

        user_id = str(update.effective_user.id)

        # Check permissions
        if not self.is_allowed(user_id):
            await update.message.reply_text(
                "Sorry, you are not authorized to use this bot."
            )
            return

        await update.message.reply_text(self.telegram_config.start_message)

    async def _handle_help(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Handle /help command."""
        if not update.effective_chat or not update.effective_user:
            return

        user_id = str(update.effective_user.id)

        if not self.is_allowed(user_id):
            return

        await update.message.reply_text(self.telegram_config.help_message)

    async def _handle_message(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Handle incoming text messages."""
        if not update.effective_chat or not update.effective_user or not update.message:
            return

        user_id = str(update.effective_user.id)
        chat_id = str(update.effective_chat.id)

        # Check permissions
        if not self.is_allowed(user_id):
            return

        # Create channel message
        message = ChannelMessage(
            channel=self.name,
            sender_id=chat_id,  # Use chat_id for replies
            sender_name=update.effective_user.full_name,
            content=update.message.text or "",
            message_id=str(update.message.message_id),
            reply_to_id=str(update.message.reply_to_message.message_id)
                if update.message.reply_to_message else None,
            timestamp=update.message.date or datetime.now(),
            metadata={
                "user_id": user_id,
                "username": update.effective_user.username,
                "chat_type": update.effective_chat.type,
            },
        )

        # Show typing indicator while processing
        await context.bot.send_chat_action(
            chat_id=int(chat_id),
            action="typing",
        )

        # Handle the message (via base class)
        await self.handle_message(message)

    async def _handle_photo(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Handle incoming photo messages."""
        if not update.effective_chat or not update.effective_user or not update.message:
            return

        user_id = str(update.effective_user.id)
        chat_id = str(update.effective_chat.id)

        # Check permissions
        if not self.is_allowed(user_id):
            return

        # Get the largest photo (best quality)
        photo = update.message.photo[-1]  # Last one is largest

        # Download the photo
        try:
            file = await context.bot.get_file(photo.file_id)
            photo_bytes = await file.download_as_bytearray()

            # Create attachment
            attachment = MediaAttachment(
                type="image",
                data=bytes(photo_bytes),
                media_type="image/jpeg",  # Telegram converts all photos to JPEG
                file_id=photo.file_id,
            )

            # Create channel message with attachment
            message = ChannelMessage(
                channel=self.name,
                sender_id=chat_id,
                sender_name=update.effective_user.full_name,
                content=update.message.caption or "Please analyze this image.",
                message_id=str(update.message.message_id),
                reply_to_id=str(update.message.reply_to_message.message_id)
                    if update.message.reply_to_message else None,
                timestamp=update.message.date or datetime.now(),
                metadata={
                    "user_id": user_id,
                    "username": update.effective_user.username,
                    "chat_type": update.effective_chat.type,
                },
                attachments=[attachment],
            )

            # Show typing indicator
            await context.bot.send_chat_action(
                chat_id=int(chat_id),
                action="typing",
            )

            # Handle the message
            await self.handle_message(message)

        except Exception as e:
            self._last_error = str(e)
            await update.message.reply_text(f"Sorry, I couldn't process that image: {e}")

    async def _handle_document(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Handle incoming document messages."""
        if not update.effective_chat or not update.effective_user or not update.message:
            return

        user_id = str(update.effective_user.id)
        chat_id = str(update.effective_chat.id)

        # Check permissions
        if not self.is_allowed(user_id):
            return

        document = update.message.document
        if not document:
            return

        # Check file size (limit to 20MB)
        if document.file_size and document.file_size > 20 * 1024 * 1024:
            await update.message.reply_text("Sorry, files larger than 20MB are not supported.")
            return

        # Get MIME type
        mime_type = document.mime_type or "application/octet-stream"

        # Check supported types
        supported_types = [
            "application/pdf",
            "image/jpeg", "image/png", "image/gif", "image/webp",
            "text/plain", "text/markdown", "text/csv",
        ]

        if not any(mime_type.startswith(t.split("/")[0]) for t in supported_types):
            await update.message.reply_text(
                f"Sorry, I can only process images, PDFs, and text files. "
                f"Received: {mime_type}"
            )
            return

        # Download the document
        try:
            file = await context.bot.get_file(document.file_id)
            doc_bytes = await file.download_as_bytearray()

            # Determine attachment type
            if mime_type.startswith("image/"):
                attachment_type = "image"
            elif mime_type == "application/pdf":
                attachment_type = "document"
            else:
                attachment_type = "document"

            # Create attachment
            attachment = MediaAttachment(
                type=attachment_type,
                data=bytes(doc_bytes),
                media_type=mime_type,
                filename=document.file_name,
                file_id=document.file_id,
            )

            # Create channel message with attachment
            message = ChannelMessage(
                channel=self.name,
                sender_id=chat_id,
                sender_name=update.effective_user.full_name,
                content=update.message.caption or f"Please analyze this file: {document.file_name or 'document'}",
                message_id=str(update.message.message_id),
                reply_to_id=str(update.message.reply_to_message.message_id)
                    if update.message.reply_to_message else None,
                timestamp=update.message.date or datetime.now(),
                metadata={
                    "user_id": user_id,
                    "username": update.effective_user.username,
                    "chat_type": update.effective_chat.type,
                    "filename": document.file_name,
                    "file_size": document.file_size,
                },
                attachments=[attachment],
            )

            # Show typing indicator
            await context.bot.send_chat_action(
                chat_id=int(chat_id),
                action="typing",
            )

            # Handle the message
            await self.handle_message(message)

        except Exception as e:
            self._last_error = str(e)
            await update.message.reply_text(f"Sorry, I couldn't process that file: {e}")

    async def get_bot_info(self) -> dict[str, Any] | None:
        """Get information about the bot.

        Returns:
            Bot info dict or None if not connected
        """
        if not self._bot:
            return None

        try:
            info = await self._bot.get_me()
            return {
                "id": info.id,
                "username": info.username,
                "first_name": info.first_name,
                "can_join_groups": info.can_join_groups,
                "can_read_all_group_messages": info.can_read_all_group_messages,
            }
        except Exception:
            return None
