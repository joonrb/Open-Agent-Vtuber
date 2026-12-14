"""Built-in skills for common agent operations."""

from .filesystem import FileSystemSkill
from .shell import ShellSkill
from .web import WebSkill
from .memory import MemorySkill
from .clipboard import ClipboardSkill
from .notes import NotesSkill
from .notification import NotificationSkill
from .screenshot import ScreenshotSkill
from .code import CodeSkill
from .calendar_skill import CalendarSkill
from .email_skill import EmailSkill
from .gmail_api_skill import GmailAPISkill
from .example_custom_skill import WeatherSkill
from .telegram_user import TelegramUserSkill
from .desktop import DesktopSkill

__all__ = [
    # Core skills
    "FileSystemSkill",
    "ShellSkill",
    "WebSkill",
    "MemorySkill",
    # New skills
    "ClipboardSkill",
    "NotesSkill",
    "NotificationSkill",
    "ScreenshotSkill",
    "CodeSkill",
    "CalendarSkill",
    "EmailSkill",
    "GmailAPISkill",
    "WeatherSkill",
    "TelegramUserSkill",
    "DesktopSkill",
]
