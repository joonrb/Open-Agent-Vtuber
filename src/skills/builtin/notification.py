"""Notification skill for system notifications and alerts.

Provides tools for sending desktop notifications.
"""

from __future__ import annotations

import platform
import subprocess
from typing import Any

from ..base import BaseSkill, skill_function


class NotificationSkill(BaseSkill):
    """System notifications: send desktop alerts and notifications.

    Uses platform-specific notification systems:
    - Linux: notify-send (libnotify)
    - macOS: osascript
    - Windows: PowerShell toast notifications

    On Linux, install: sudo apt install libnotify-bin
    """

    def __init__(self, app_name: str = "AI Agent"):
        """Initialize notification skill.

        Args:
            app_name: Application name shown in notifications
        """
        self._app_name = app_name
        self._system = platform.system().lower()

    @property
    def name(self) -> str:
        return "notification"

    @property
    def description(self) -> str:
        return "Send desktop notifications and alerts"

    @skill_function(description="Send a desktop notification")
    async def send(
        self,
        title: str,
        message: str,
        urgency: str = "normal",
    ) -> str:
        """Send a desktop notification.

        Args:
            title: Notification title
            message: Notification body text
            urgency: Urgency level (low, normal, critical)

        Returns:
            Confirmation message
        """
        try:
            if self._system == "linux":
                return await self._send_linux(title, message, urgency)
            elif self._system == "darwin":
                return await self._send_macos(title, message)
            elif self._system == "windows":
                return await self._send_windows(title, message)
            else:
                return f"Notifications not supported on {self._system}"
        except Exception as e:
            return f"Failed to send notification: {e}"

    async def _send_linux(self, title: str, message: str, urgency: str) -> str:
        """Send notification on Linux using notify-send."""
        urgency_map = {
            "low": "low",
            "normal": "normal",
            "critical": "critical",
        }
        urgency_arg = urgency_map.get(urgency, "normal")

        try:
            subprocess.run(
                [
                    "notify-send",
                    "-a", self._app_name,
                    "-u", urgency_arg,
                    title,
                    message,
                ],
                check=True,
                capture_output=True,
            )
            return f"Notification sent: {title}"
        except FileNotFoundError:
            return "notify-send not found. Install with: sudo apt install libnotify-bin"
        except subprocess.CalledProcessError as e:
            return f"Failed to send notification: {e.stderr.decode()}"

    async def _send_macos(self, title: str, message: str) -> str:
        """Send notification on macOS using osascript."""
        script = f'''
        display notification "{message}" with title "{title}" subtitle "{self._app_name}"
        '''
        try:
            subprocess.run(
                ["osascript", "-e", script],
                check=True,
                capture_output=True,
            )
            return f"Notification sent: {title}"
        except subprocess.CalledProcessError as e:
            return f"Failed to send notification: {e.stderr.decode()}"

    async def _send_windows(self, title: str, message: str) -> str:
        """Send notification on Windows using PowerShell."""
        # Escape quotes for PowerShell
        title_escaped = title.replace('"', '`"')
        message_escaped = message.replace('"', '`"')

        script = f'''
        [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
        [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null

        $template = @"
        <toast>
            <visual>
                <binding template="ToastGeneric">
                    <text>{title_escaped}</text>
                    <text>{message_escaped}</text>
                </binding>
            </visual>
        </toast>
"@

        $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
        $xml.LoadXml($template)
        $toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
        [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("{self._app_name}").Show($toast)
        '''

        try:
            subprocess.run(
                ["powershell", "-Command", script],
                check=True,
                capture_output=True,
            )
            return f"Notification sent: {title}"
        except subprocess.CalledProcessError as e:
            return f"Failed to send notification: {e.stderr.decode()}"

    @skill_function(description="Send a reminder notification after a delay")
    async def remind(
        self,
        title: str,
        message: str,
        delay_seconds: int = 60,
    ) -> str:
        """Schedule a reminder notification.

        Args:
            title: Notification title
            message: Notification body
            delay_seconds: Delay before showing (max 300 seconds)

        Returns:
            Confirmation message
        """
        import asyncio

        # Limit delay to 5 minutes
        delay_seconds = min(delay_seconds, 300)

        async def delayed_notify():
            await asyncio.sleep(delay_seconds)
            await self.send(title, message, "normal")

        # Schedule the notification
        asyncio.create_task(delayed_notify())

        minutes = delay_seconds // 60
        seconds = delay_seconds % 60
        time_str = ""
        if minutes > 0:
            time_str += f"{minutes}m "
        if seconds > 0 or minutes == 0:
            time_str += f"{seconds}s"

        return f"Reminder scheduled: '{title}' in {time_str.strip()}"

    @skill_function(description="Check if notifications are available on this system")
    async def check_available(self) -> str:
        """Check if notifications are available.

        Returns:
            Status message
        """
        if self._system == "linux":
            try:
                result = subprocess.run(
                    ["which", "notify-send"],
                    capture_output=True,
                )
                if result.returncode == 0:
                    return "Notifications available (notify-send)"
                else:
                    return "notify-send not found. Install with: sudo apt install libnotify-bin"
            except Exception:
                return "Could not check notification availability"

        elif self._system == "darwin":
            return "Notifications available (osascript)"

        elif self._system == "windows":
            return "Notifications available (PowerShell toast)"

        else:
            return f"Notifications not supported on {self._system}"
