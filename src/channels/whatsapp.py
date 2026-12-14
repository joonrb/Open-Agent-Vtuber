"""WhatsApp Business Cloud API channel adapter.

Provides integration with WhatsApp via Meta's Cloud API.

Setup:
1. Create a Meta Developer account: https://developers.facebook.com/
2. Create an app and add WhatsApp product
3. Get your Phone Number ID and Access Token from the dashboard
4. Set up a webhook to receive messages

For testing, Meta provides a test phone number and sandbox.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Awaitable

import httpx

from .base import BaseChannel, ChannelConfig, ChannelMessage, ChannelStatus


@dataclass
class WhatsAppConfig(ChannelConfig):
    """WhatsApp Business Cloud API configuration."""
    # Required credentials
    phone_number_id: str = ""  # Your WhatsApp Business Phone Number ID
    access_token: str = ""      # Permanent or temporary access token

    # Webhook settings (for receiving messages)
    webhook_verify_token: str = ""  # Token to verify webhook setup
    app_secret: str = ""            # App secret for signature verification

    # API settings
    api_version: str = "v18.0"
    api_base: str = "https://graph.facebook.com"

    # Server settings for webhook
    webhook_host: str = "0.0.0.0"
    webhook_port: int = 8080
    webhook_path: str = "/webhook"

    # Message settings
    max_message_length: int = 4096


class WhatsAppChannel(BaseChannel):
    """WhatsApp Business Cloud API channel adapter.

    Supports:
    - Sending text messages
    - Receiving messages via webhook
    - Message templates (for initiating conversations)
    - Read receipts

    Usage:
        config = WhatsAppConfig(
            name="whatsapp",
            phone_number_id="YOUR_PHONE_NUMBER_ID",
            access_token="TOKEN",
            webhook_verify_token="your_verify_token",
        )
        channel = WhatsAppChannel(config, bus, on_message_callback)
        await channel.start()

    Note: This requires setting up a webhook endpoint that Meta can reach.
    For local development, use ngrok or similar to expose your webhook.
    """

    def __init__(
        self,
        config: WhatsAppConfig,
        bus,  # MessageBus
        on_message_callback: Callable[[ChannelMessage], Awaitable[str | None]] | None = None,
    ):
        """Initialize WhatsApp channel.

        Args:
            config: WhatsApp configuration
            bus: Message bus
            on_message_callback: Callback for processing messages
        """
        super().__init__(config, bus, on_message_callback)
        self.whatsapp_config = config
        self._client: httpx.AsyncClient | None = None
        self._webhook_server = None
        self._webhook_app = None

    @property
    def api_url(self) -> str:
        """Get the WhatsApp API base URL."""
        return f"{self.whatsapp_config.api_base}/{self.whatsapp_config.api_version}"

    @property
    def messages_url(self) -> str:
        """Get the messages endpoint URL."""
        return f"{self.api_url}/{self.whatsapp_config.phone_number_id}/messages"

    async def start(self) -> None:
        """Start the WhatsApp channel.

        This initializes the HTTP client and optionally starts a webhook server.
        """
        if not self.whatsapp_config.phone_number_id:
            raise ValueError("WhatsApp phone_number_id is required")
        if not self.whatsapp_config.access_token:
            raise ValueError("WhatsApp access_token is required")

        self._status = ChannelStatus.CONNECTING

        try:
            # Create HTTP client
            self._client = httpx.AsyncClient(
                headers={
                    "Authorization": f"Bearer {self.whatsapp_config.access_token}",
                    "Content-Type": "application/json",
                },
                timeout=30.0,
            )

            # Verify credentials by checking phone number
            await self._verify_credentials()

            # Start webhook server if configured
            if self.whatsapp_config.webhook_verify_token:
                await self._start_webhook_server()

            self._status = ChannelStatus.CONNECTED
            print(f"WhatsApp channel connected (Phone ID: {self.whatsapp_config.phone_number_id})")

        except Exception as e:
            self._status = ChannelStatus.ERROR
            self._last_error = str(e)
            raise

    async def stop(self) -> None:
        """Stop the WhatsApp channel."""
        if self._webhook_server:
            self._webhook_server.should_exit = True
            # Give it a moment to shut down
            await asyncio.sleep(0.5)
            self._webhook_server = None

        if self._client:
            await self._client.aclose()
            self._client = None

        self._status = ChannelStatus.DISCONNECTED

    async def send(
        self,
        recipient_id: str,
        content: str,
        reply_to_id: str | None = None,
        **kwargs: Any,
    ) -> bool:
        """Send a message to a WhatsApp user.

        Args:
            recipient_id: Phone number in international format (e.g., "1234567890")
            content: Message text
            reply_to_id: Optional message ID to reply to
            **kwargs: Additional options (template, media, etc.)

        Returns:
            True if sent successfully
        """
        if not self._client or not self.is_connected:
            return False

        try:
            # Build message payload
            payload: dict[str, Any] = {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": recipient_id,
                "type": "text",
                "text": {
                    "preview_url": False,
                    "body": content[:self.config.max_message_length],
                },
            }

            # Add reply context if provided
            if reply_to_id:
                payload["context"] = {"message_id": reply_to_id}

            # Send the message
            response = await self._client.post(self.messages_url, json=payload)
            response.raise_for_status()

            result = response.json()
            return "messages" in result and len(result["messages"]) > 0

        except httpx.HTTPStatusError as e:
            self._last_error = f"HTTP {e.response.status_code}: {e.response.text}"
            return False
        except Exception as e:
            self._last_error = str(e)
            return False

    async def send_template(
        self,
        recipient_id: str,
        template_name: str,
        language_code: str = "en_US",
        components: list[dict] | None = None,
    ) -> bool:
        """Send a template message.

        Template messages are required to initiate conversations with users
        who haven't messaged you in the last 24 hours.

        Args:
            recipient_id: Phone number
            template_name: Name of the approved template
            language_code: Template language
            components: Template components (header, body, buttons)

        Returns:
            True if sent successfully
        """
        if not self._client or not self.is_connected:
            return False

        try:
            payload: dict[str, Any] = {
                "messaging_product": "whatsapp",
                "to": recipient_id,
                "type": "template",
                "template": {
                    "name": template_name,
                    "language": {"code": language_code},
                },
            }

            if components:
                payload["template"]["components"] = components

            response = await self._client.post(self.messages_url, json=payload)
            response.raise_for_status()

            return True

        except Exception as e:
            self._last_error = str(e)
            return False

    async def mark_as_read(self, message_id: str) -> bool:
        """Mark a message as read.

        Args:
            message_id: The message ID to mark as read

        Returns:
            True if successful
        """
        if not self._client or not self.is_connected:
            return False

        try:
            payload = {
                "messaging_product": "whatsapp",
                "status": "read",
                "message_id": message_id,
            }

            response = await self._client.post(self.messages_url, json=payload)
            response.raise_for_status()

            return True

        except Exception:
            return False

    async def _verify_credentials(self) -> None:
        """Verify API credentials by fetching phone number info."""
        url = f"{self.api_url}/{self.whatsapp_config.phone_number_id}"

        response = await self._client.get(url)

        if response.status_code == 401:
            raise ValueError("Invalid access token")
        elif response.status_code == 400:
            raise ValueError("Invalid phone number ID")

        response.raise_for_status()

    async def _start_webhook_server(self) -> None:
        """Start the webhook server for receiving messages."""
        try:
            from aiohttp import web
        except ImportError:
            print("Warning: aiohttp not installed. Webhook server disabled.")
            print("Install with: pip install aiohttp")
            return

        # Create aiohttp app
        app = web.Application()
        app.router.add_get(self.whatsapp_config.webhook_path, self._handle_webhook_verify)
        app.router.add_post(self.whatsapp_config.webhook_path, self._handle_webhook_message)

        # Start server in background
        runner = web.AppRunner(app)
        await runner.setup()

        site = web.TCPSite(
            runner,
            self.whatsapp_config.webhook_host,
            self.whatsapp_config.webhook_port,
        )
        await site.start()

        self._webhook_app = app
        print(f"Webhook server started on http://{self.whatsapp_config.webhook_host}:{self.whatsapp_config.webhook_port}{self.whatsapp_config.webhook_path}")

    async def _handle_webhook_verify(self, request) -> Any:
        """Handle webhook verification from Meta."""
        from aiohttp import web

        mode = request.query.get("hub.mode")
        token = request.query.get("hub.verify_token")
        challenge = request.query.get("hub.challenge")

        if mode == "subscribe" and token == self.whatsapp_config.webhook_verify_token:
            print("Webhook verified successfully")
            return web.Response(text=challenge)

        return web.Response(status=403, text="Verification failed")

    async def _handle_webhook_message(self, request) -> Any:
        """Handle incoming webhook messages."""
        from aiohttp import web

        try:
            # Verify signature if app_secret is configured
            if self.whatsapp_config.app_secret:
                signature = request.headers.get("X-Hub-Signature-256", "")
                body = await request.read()

                if not self._verify_signature(body, signature):
                    return web.Response(status=401, text="Invalid signature")

                data = json.loads(body)
            else:
                data = await request.json()

            # Process the webhook payload
            await self._process_webhook_payload(data)

            return web.Response(text="OK")

        except Exception as e:
            self._last_error = str(e)
            return web.Response(status=500, text=str(e))

    def _verify_signature(self, payload: bytes, signature: str) -> bool:
        """Verify webhook signature."""
        if not signature.startswith("sha256="):
            return False

        expected = hmac.new(
            self.whatsapp_config.app_secret.encode(),
            payload,
            hashlib.sha256,
        ).hexdigest()

        return hmac.compare_digest(f"sha256={expected}", signature)

    async def _process_webhook_payload(self, data: dict) -> None:
        """Process incoming webhook payload."""
        # Extract messages from the payload
        if "entry" not in data:
            return

        for entry in data["entry"]:
            changes = entry.get("changes", [])

            for change in changes:
                value = change.get("value", {})

                # Get contact info
                contacts = value.get("contacts", [])
                contact_map = {c["wa_id"]: c.get("profile", {}).get("name") for c in contacts}

                # Process messages
                messages = value.get("messages", [])

                for msg in messages:
                    if msg.get("type") != "text":
                        continue  # Only handle text messages for now

                    sender_id = msg.get("from", "")
                    message_id = msg.get("id", "")
                    text = msg.get("text", {}).get("body", "")
                    timestamp = datetime.fromtimestamp(int(msg.get("timestamp", 0)))

                    # Create channel message
                    channel_msg = ChannelMessage(
                        channel=self.name,
                        sender_id=sender_id,
                        sender_name=contact_map.get(sender_id),
                        content=text,
                        message_id=message_id,
                        timestamp=timestamp,
                        metadata={
                            "wa_id": sender_id,
                            "message_type": msg.get("type"),
                        },
                    )

                    # Mark as read
                    await self.mark_as_read(message_id)

                    # Handle the message
                    await self.handle_message(channel_msg)

    async def get_business_profile(self) -> dict | None:
        """Get the WhatsApp Business profile.

        Returns:
            Business profile data or None
        """
        if not self._client:
            return None

        try:
            url = f"{self.api_url}/{self.whatsapp_config.phone_number_id}/whatsapp_business_profile"
            response = await self._client.get(url, params={"fields": "about,address,description,email,profile_picture_url,websites,vertical"})
            response.raise_for_status()
            return response.json().get("data", [{}])[0]
        except Exception:
            return None
