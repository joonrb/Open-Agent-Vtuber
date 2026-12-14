"""Calendar skill for managing events via Google Calendar or CalDAV.

Provides tools for calendar operations.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from dataclasses import dataclass

from ..base import BaseSkill, skill_function

# Try to import Google Calendar library
try:
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    GOOGLE_AVAILABLE = True
except ImportError:
    GOOGLE_AVAILABLE = False

# Try to import CalDAV library
try:
    import caldav
    CALDAV_AVAILABLE = True
except ImportError:
    CALDAV_AVAILABLE = False


@dataclass
class CalendarEvent:
    """Represents a calendar event."""
    id: str
    title: str
    start: datetime
    end: datetime
    description: str = ""
    location: str = ""
    all_day: bool = False


class CalendarSkill(BaseSkill):
    """Calendar management: create, read, update, delete events.

    Supports:
    - Google Calendar (requires OAuth setup)
    - CalDAV (Nextcloud, iCloud, etc.)

    For Google Calendar:
    1. Create a project at https://console.cloud.google.com/
    2. Enable Calendar API
    3. Create OAuth credentials
    4. Download credentials.json to workspace

    For CalDAV:
    - Provide URL, username, password
    """

    GOOGLE_SCOPES = ["https://www.googleapis.com/auth/calendar"]

    def __init__(
        self,
        provider: str = "google",
        workspace: Path | str | None = None,
        # CalDAV settings
        caldav_url: str | None = None,
        caldav_username: str | None = None,
        caldav_password: str | None = None,
    ):
        """Initialize calendar skill.

        Args:
            provider: Calendar provider (google, caldav)
            workspace: Workspace directory for credentials
            caldav_url: CalDAV server URL
            caldav_username: CalDAV username
            caldav_password: CalDAV password
        """
        self._provider = provider.lower()
        self._workspace = Path(workspace) if workspace else Path.home() / ".agent"

        # CalDAV settings
        self._caldav_url = caldav_url
        self._caldav_username = caldav_username
        self._caldav_password = caldav_password

        # Cached clients
        self._google_service = None
        self._caldav_client = None
        self._caldav_calendar = None

    @property
    def name(self) -> str:
        return "calendar"

    @property
    def description(self) -> str:
        return "Manage calendar events (create, list, update, delete)"

    def _get_google_service(self):
        """Get authenticated Google Calendar service."""
        if not GOOGLE_AVAILABLE:
            raise RuntimeError(
                "Google Calendar libraries not installed. Run:\n"
                "pip install google-auth-oauthlib google-api-python-client"
            )

        if self._google_service:
            return self._google_service

        creds = None
        token_path = self._workspace / "google_token.json"
        credentials_path = self._workspace / "credentials.json"

        # Load existing token
        if token_path.exists():
            creds = Credentials.from_authorized_user_file(str(token_path), self.GOOGLE_SCOPES)

        # Refresh or get new credentials
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not credentials_path.exists():
                    raise RuntimeError(
                        f"Google credentials not found at {credentials_path}\n"
                        "Download from Google Cloud Console and save as credentials.json"
                    )
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(credentials_path), self.GOOGLE_SCOPES
                )
                creds = flow.run_local_server(port=0)

            # Save token
            token_path.write_text(creds.to_json())

        self._google_service = build("calendar", "v3", credentials=creds)
        return self._google_service

    def _get_caldav_calendar(self):
        """Get CalDAV calendar client."""
        if not CALDAV_AVAILABLE:
            raise RuntimeError(
                "CalDAV library not installed. Run: pip install caldav"
            )

        if self._caldav_calendar:
            return self._caldav_calendar

        if not all([self._caldav_url, self._caldav_username, self._caldav_password]):
            raise RuntimeError("CalDAV credentials not configured")

        self._caldav_client = caldav.DAVClient(
            url=self._caldav_url,
            username=self._caldav_username,
            password=self._caldav_password,
        )

        principal = self._caldav_client.principal()
        calendars = principal.calendars()

        if not calendars:
            raise RuntimeError("No calendars found")

        self._caldav_calendar = calendars[0]
        return self._caldav_calendar

    @skill_function(description="List upcoming calendar events")
    async def list_events(
        self,
        days: int = 7,
        max_results: int = 10,
    ) -> str:
        """List upcoming events.

        Args:
            days: Number of days to look ahead
            max_results: Maximum events to return

        Returns:
            List of upcoming events
        """
        try:
            if self._provider == "google":
                return await self._list_google_events(days, max_results)
            elif self._provider == "caldav":
                return await self._list_caldav_events(days, max_results)
            else:
                return f"Unknown calendar provider: {self._provider}"
        except Exception as e:
            return f"Failed to list events: {e}"

    async def _list_google_events(self, days: int, max_results: int) -> str:
        """List Google Calendar events."""
        service = self._get_google_service()

        now = datetime.utcnow().isoformat() + "Z"
        end = (datetime.utcnow() + timedelta(days=days)).isoformat() + "Z"

        events_result = service.events().list(
            calendarId="primary",
            timeMin=now,
            timeMax=end,
            maxResults=max_results,
            singleEvents=True,
            orderBy="startTime",
        ).execute()

        events = events_result.get("items", [])

        if not events:
            return f"No upcoming events in the next {days} days."

        lines = [f"Upcoming events ({len(events)}):\n"]
        for event in events:
            start = event["start"].get("dateTime", event["start"].get("date"))
            title = event.get("summary", "No title")
            location = event.get("location", "")

            # Parse and format date
            if "T" in start:
                dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
                time_str = dt.strftime("%a %b %d, %I:%M %p")
            else:
                time_str = start + " (all day)"

            line = f"• {time_str}: {title}"
            if location:
                line += f" @ {location}"
            lines.append(line)

        return "\n".join(lines)

    async def _list_caldav_events(self, days: int, max_results: int) -> str:
        """List CalDAV events."""
        calendar = self._get_caldav_calendar()

        start = datetime.now()
        end = start + timedelta(days=days)

        events = calendar.date_search(start=start, end=end, expand=True)

        if not events:
            return f"No upcoming events in the next {days} days."

        lines = [f"Upcoming events:\n"]
        for event in events[:max_results]:
            ical = event.icalendar_component
            summary = str(ical.get("summary", "No title"))
            dtstart = ical.get("dtstart")

            if dtstart:
                dt = dtstart.dt
                if hasattr(dt, 'strftime'):
                    time_str = dt.strftime("%a %b %d, %I:%M %p")
                else:
                    time_str = str(dt)
            else:
                time_str = "Unknown time"

            lines.append(f"• {time_str}: {summary}")

        return "\n".join(lines)

    @skill_function(description="Create a new calendar event")
    async def create_event(
        self,
        title: str,
        start_time: str,
        end_time: str = "",
        description: str = "",
        location: str = "",
    ) -> str:
        """Create a calendar event.

        Args:
            title: Event title
            start_time: Start time (ISO format or natural like "2024-01-15 14:00")
            end_time: End time (defaults to 1 hour after start)
            description: Event description
            location: Event location

        Returns:
            Confirmation message
        """
        try:
            # Parse times
            start_dt = self._parse_datetime(start_time)
            if end_time:
                end_dt = self._parse_datetime(end_time)
            else:
                end_dt = start_dt + timedelta(hours=1)

            if self._provider == "google":
                return await self._create_google_event(
                    title, start_dt, end_dt, description, location
                )
            elif self._provider == "caldav":
                return await self._create_caldav_event(
                    title, start_dt, end_dt, description, location
                )
            else:
                return f"Unknown provider: {self._provider}"

        except Exception as e:
            return f"Failed to create event: {e}"

    async def _create_google_event(
        self,
        title: str,
        start: datetime,
        end: datetime,
        description: str,
        location: str,
    ) -> str:
        """Create Google Calendar event."""
        service = self._get_google_service()

        event = {
            "summary": title,
            "location": location,
            "description": description,
            "start": {"dateTime": start.isoformat(), "timeZone": "UTC"},
            "end": {"dateTime": end.isoformat(), "timeZone": "UTC"},
        }

        result = service.events().insert(calendarId="primary", body=event).execute()

        return f"Event created: {title} on {start.strftime('%Y-%m-%d %H:%M')}"

    async def _create_caldav_event(
        self,
        title: str,
        start: datetime,
        end: datetime,
        description: str,
        location: str,
    ) -> str:
        """Create CalDAV event."""
        calendar = self._get_caldav_calendar()

        # Create iCalendar event
        vcal = f"""BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//AI Agent//Calendar//EN
BEGIN:VEVENT
DTSTART:{start.strftime('%Y%m%dT%H%M%S')}
DTEND:{end.strftime('%Y%m%dT%H%M%S')}
SUMMARY:{title}
DESCRIPTION:{description}
LOCATION:{location}
END:VEVENT
END:VCALENDAR"""

        calendar.add_event(vcal)

        return f"Event created: {title} on {start.strftime('%Y-%m-%d %H:%M')}"

    @skill_function(description="Delete a calendar event")
    async def delete_event(self, event_id: str) -> str:
        """Delete a calendar event.

        Args:
            event_id: Event ID to delete

        Returns:
            Confirmation message
        """
        try:
            if self._provider == "google":
                service = self._get_google_service()
                service.events().delete(calendarId="primary", eventId=event_id).execute()
                return f"Event deleted: {event_id}"
            else:
                return "Delete not yet implemented for this provider"
        except Exception as e:
            return f"Failed to delete event: {e}"

    @skill_function(description="Search for events by keyword")
    async def search_events(
        self,
        query: str,
        days: int = 30,
    ) -> str:
        """Search for events.

        Args:
            query: Search query
            days: Days to search within

        Returns:
            Matching events
        """
        if self._provider == "google":
            try:
                service = self._get_google_service()

                now = datetime.utcnow().isoformat() + "Z"
                end = (datetime.utcnow() + timedelta(days=days)).isoformat() + "Z"

                events_result = service.events().list(
                    calendarId="primary",
                    timeMin=now,
                    timeMax=end,
                    q=query,
                    singleEvents=True,
                    orderBy="startTime",
                ).execute()

                events = events_result.get("items", [])

                if not events:
                    return f"No events found matching '{query}'"

                lines = [f"Events matching '{query}':\n"]
                for event in events:
                    start = event["start"].get("dateTime", event["start"].get("date"))
                    title = event.get("summary", "No title")
                    lines.append(f"• {start[:10]}: {title}")

                return "\n".join(lines)

            except Exception as e:
                return f"Search failed: {e}"
        else:
            return "Search not yet implemented for this provider"

    def _parse_datetime(self, time_str: str) -> datetime:
        """Parse datetime string."""
        formats = [
            "%Y-%m-%d %H:%M",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%d",
            "%m/%d/%Y %H:%M",
            "%m/%d/%Y",
        ]

        for fmt in formats:
            try:
                return datetime.strptime(time_str, fmt)
            except ValueError:
                continue

        raise ValueError(f"Could not parse datetime: {time_str}")

    @skill_function(description="Get today's agenda")
    async def today(self) -> str:
        """Get today's events.

        Returns:
            Today's schedule
        """
        return await self.list_events(days=1, max_results=20)

    @skill_function(description="Check calendar setup status")
    async def check_setup(self) -> str:
        """Check if calendar is configured.

        Returns:
            Setup status
        """
        if self._provider == "google":
            credentials_path = self._workspace / "credentials.json"
            token_path = self._workspace / "google_token.json"

            status = ["Google Calendar setup status:"]
            status.append(f"  Credentials file: {'✓' if credentials_path.exists() else '✗'} {credentials_path}")
            status.append(f"  Token file: {'✓' if token_path.exists() else '✗'} {token_path}")
            status.append(f"  Library installed: {'✓' if GOOGLE_AVAILABLE else '✗'}")

            if not GOOGLE_AVAILABLE:
                status.append("\nInstall with: pip install google-auth-oauthlib google-api-python-client")

            return "\n".join(status)

        elif self._provider == "caldav":
            status = ["CalDAV setup status:"]
            status.append(f"  URL configured: {'✓' if self._caldav_url else '✗'}")
            status.append(f"  Username configured: {'✓' if self._caldav_username else '✗'}")
            status.append(f"  Password configured: {'✓' if self._caldav_password else '✗'}")
            status.append(f"  Library installed: {'✓' if CALDAV_AVAILABLE else '✗'}")

            if not CALDAV_AVAILABLE:
                status.append("\nInstall with: pip install caldav")

            return "\n".join(status)

        return f"Unknown provider: {self._provider}"
