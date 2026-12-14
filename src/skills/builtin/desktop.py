"""Desktop skill for launching applications and opening URLs.

Provides cross-platform app launching, URL opening, and basic desktop control.
"""

from __future__ import annotations

import asyncio
import os
import platform
import subprocess
import webbrowser
from pathlib import Path

from ..base import BaseSkill, skill_function


class DesktopSkill(BaseSkill):
    """Launch applications, open URLs, and control desktop actions."""

    # Common Windows app aliases → executable paths or start menu names
    WINDOWS_APP_ALIASES = {
        "chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "google chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "firefox": r"C:\Program Files\Mozilla Firefox\firefox.exe",
        "edge": "msedge",
        "microsoft edge": "msedge",
        "notepad": "notepad",
        "calculator": "calc",
        "explorer": "explorer",
        "file explorer": "explorer",
        "cmd": "cmd",
        "terminal": "wt",
        "windows terminal": "wt",
        "powershell": "powershell",
        "vscode": "code",
        "visual studio code": "code",
        "task manager": "taskmgr",
        "settings": "ms-settings:",
        "paint": "mspaint",
        "snipping tool": "snippingtool",
        "spotify": r"C:\Users\{user}\AppData\Roaming\Spotify\Spotify.exe",
        "discord": r"C:\Users\{user}\AppData\Local\Discord\Update.exe --processStart Discord.exe",
        "slack": r"C:\Users\{user}\AppData\Local\slack\slack.exe",
        "telegram": r"C:\Users\{user}\AppData\Roaming\Telegram Desktop\Telegram.exe",
        "kakao": r"C:\Program Files (x86)\Kakao\KakaoTalk\KakaoTalk.exe",
        "kakaotalk": r"C:\Program Files (x86)\Kakao\KakaoTalk\KakaoTalk.exe",
    }

    def __init__(self):
        self._system = platform.system()
        self._user = os.getenv("USERNAME") or os.getenv("USER") or ""

    @property
    def name(self) -> str:
        return "desktop"

    @property
    def description(self) -> str:
        return "Launch applications, open URLs in browser, and control desktop actions"

    def _resolve_app_path(self, app_name: str) -> str | None:
        """Resolve an app name to its executable path on Windows."""
        normalized = app_name.lower().strip()
        path = self.WINDOWS_APP_ALIASES.get(normalized)
        if path and "{user}" in path:
            path = path.replace("{user}", self._user)
        return path

    @skill_function(
        description="Open a URL in the user's default web browser. Use this when the user asks to open a website, webpage, or URL."
    )
    async def open_url(self, url: str) -> str:
        """Open a URL in the default web browser.

        Args:
            url: The URL to open (e.g., 'https://youtube.com')

        Returns:
            Success or error message
        """
        # Ensure URL has a protocol
        if not url.startswith(("http://", "https://", "file://")):
            url = "https://" + url

        try:
            webbrowser.open(url)
            return f"Opened {url} in the default browser."
        except Exception as e:
            return f"Error opening URL: {e}"

    @skill_function(
        description="Open a specific URL in Google Chrome browser. Use this when the user specifically asks to open something in Chrome."
    )
    async def open_in_chrome(self, url: str) -> str:
        """Open a URL specifically in Google Chrome.

        Args:
            url: The URL to open (e.g., 'https://youtube.com')

        Returns:
            Success or error message
        """
        if not url.startswith(("http://", "https://", "file://")):
            url = "https://" + url

        chrome_path = self._resolve_app_path("chrome")

        if self._system == "Windows" and chrome_path:
            try:
                subprocess.Popen(
                    [chrome_path, url],
                    creationflags=subprocess.DETACHED_PROCESS
                    | subprocess.CREATE_NO_WINDOW,
                )
                return f"Opened {url} in Google Chrome."
            except FileNotFoundError:
                # Fallback: try default browser
                webbrowser.open(url)
                return f"Chrome not found at expected path. Opened {url} in default browser instead."
        else:
            webbrowser.open(url)
            return f"Opened {url} in the default browser."

    @skill_function(
        description="Launch a desktop application by name. Use this when the user asks to open/launch/start an app."
    )
    async def launch_app(self, app_name: str) -> str:
        """Launch a desktop application.

        Args:
            app_name: Name of the application (e.g., 'chrome', 'notepad', 'calculator', 'vscode', 'discord')

        Returns:
            Success or error message
        """
        if self._system == "Windows":
            return await self._launch_windows(app_name)
        elif self._system == "Darwin":
            return await self._launch_macos(app_name)
        else:
            return await self._launch_linux(app_name)

    async def _launch_windows(self, app_name: str) -> str:
        """Launch an app on Windows."""
        resolved = self._resolve_app_path(app_name)

        if resolved:
            # Handle ms-settings: and similar URI schemes
            if ":" in resolved and not resolved.startswith(("C:", "D:", "\\")):
                try:
                    os.startfile(resolved)
                    return f"Opened {app_name}."
                except Exception as e:
                    return f"Error opening {app_name}: {e}"

            try:
                subprocess.Popen(
                    resolved,
                    shell=True,
                    creationflags=subprocess.DETACHED_PROCESS
                    | subprocess.CREATE_NO_WINDOW,
                )
                return f"Launched {app_name}."
            except Exception as e:
                return f"Error launching {app_name}: {e}"
        else:
            # Try running the app name directly (might be in PATH)
            try:
                subprocess.Popen(
                    app_name,
                    shell=True,
                    creationflags=subprocess.DETACHED_PROCESS
                    | subprocess.CREATE_NO_WINDOW,
                )
                return f"Launched {app_name}."
            except Exception as e:
                return f"Could not find or launch '{app_name}'. Error: {e}"

    async def _launch_macos(self, app_name: str) -> str:
        """Launch an app on macOS."""
        try:
            process = await asyncio.create_subprocess_exec(
                "open", "-a", app_name,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await process.communicate()
            if process.returncode == 0:
                return f"Launched {app_name}."
            return f"Error: {stderr.decode().strip()}"
        except Exception as e:
            return f"Error launching {app_name}: {e}"

    async def _launch_linux(self, app_name: str) -> str:
        """Launch an app on Linux."""
        try:
            subprocess.Popen(
                [app_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return f"Launched {app_name}."
        except Exception as e:
            return f"Error launching {app_name}: {e}"

    @skill_function(
        description="Open a file or folder with its default application. Use this when the user asks to open a document, image, folder, etc."
    )
    async def open_file(self, path: str) -> str:
        """Open a file or folder with the default application.

        Args:
            path: File or folder path to open

        Returns:
            Success or error message
        """
        target = Path(path).resolve()

        if not target.exists():
            return f"Error: Path does not exist: {path}"

        try:
            if self._system == "Windows":
                os.startfile(str(target))
            elif self._system == "Darwin":
                subprocess.Popen(["open", str(target)])
            else:
                subprocess.Popen(["xdg-open", str(target)])
            return f"Opened {target}."
        except Exception as e:
            return f"Error opening {path}: {e}"

    @skill_function(
        description="List available/known application names that can be launched."
    )
    async def list_apps(self) -> str:
        """List known application aliases that can be launched.

        Returns:
            List of available app names
        """
        if self._system == "Windows":
            apps = sorted(set(self.WINDOWS_APP_ALIASES.keys()))
            return "Known apps: " + ", ".join(apps)
        return "App listing is currently only supported on Windows. Try launching by name directly."
