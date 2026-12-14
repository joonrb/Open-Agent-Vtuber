"""Gmail API skill for reading and sending emails via HTTPS.

Uses Gmail API instead of SMTP/IMAP, which works even when SMTP ports are blocked.
Requires OAuth2 credentials from Google Cloud Console.
"""

from __future__ import annotations

import base64
import json
import logging
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any
from dataclasses import dataclass

from ..base import BaseSkill, skill_function

logger = logging.getLogger(__name__)

# Try to import Google API libraries
try:
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    GMAIL_API_AVAILABLE = True
except ImportError:
    GMAIL_API_AVAILABLE = False


# Gmail API scopes
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/gmail.modify",
]


@dataclass
class GmailMessage:
    """Represents a Gmail message."""
    id: str
    thread_id: str
    subject: str
    sender: str
    to: str
    date: datetime | None
    snippet: str
    body: str = ""
    is_read: bool = True


class GmailAPISkill(BaseSkill):
    """Gmail operations via Gmail API (HTTPS-based, no SMTP needed).

    This skill uses the Gmail API which works over HTTPS, bypassing
    any SMTP port blocks that may exist on your network.

    Setup:
    1. Go to https://console.cloud.google.com/
    2. Create a new project (or select existing)
    3. Enable the Gmail API:
       - Go to "APIs & Services" > "Library"
       - Search for "Gmail API" and enable it
    4. Create OAuth credentials:
       - Go to "APIs & Services" > "Credentials"
       - Click "Create Credentials" > "OAuth client ID"
       - Select "Desktop app"
       - Download the JSON file
    5. Save as credentials.json in your workspace (~/.agent/credentials.json)
    6. First run will open browser for authorization
    """

    def __init__(
        self,
        workspace: Path | str | None = None,
        credentials_file: str = "credentials.json",
        token_file: str = "gmail_token.json",
    ):
        """Initialize Gmail API skill.

        Args:
            workspace: Workspace directory for credentials
            credentials_file: Name of OAuth credentials file
            token_file: Name of token file to store auth
        """
        self._workspace = Path(workspace) if workspace else Path.home() / ".agent"
        self._credentials_path = self._workspace / credentials_file
        self._token_path = self._workspace / token_file
        self._service = None

    @property
    def name(self) -> str:
        return "gmail"

    @property
    def description(self) -> str:
        return "Read and send Gmail emails via API (HTTPS)"

    def _get_service(self):
        """Get authenticated Gmail API service."""
        if not GMAIL_API_AVAILABLE:
            raise RuntimeError(
                "Gmail API libraries not installed. Run:\n"
                "pip install google-auth-oauthlib google-api-python-client"
            )

        if self._service:
            return self._service

        creds = None

        # Load existing token
        if self._token_path.exists():
            try:
                creds = Credentials.from_authorized_user_file(str(self._token_path), SCOPES)
            except Exception as e:
                logger.warning(f"Failed to load token: {e}")

        # Refresh or get new credentials
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                except Exception as e:
                    logger.warning(f"Failed to refresh token: {e}")
                    creds = None

            if not creds:
                if not self._credentials_path.exists():
                    raise RuntimeError(
                        f"Gmail credentials not found at {self._credentials_path}\n"
                        "Download OAuth credentials from Google Cloud Console:\n"
                        "1. Go to https://console.cloud.google.com/\n"
                        "2. APIs & Services > Credentials\n"
                        "3. Create OAuth client ID (Desktop app)\n"
                        "4. Download and save as credentials.json"
                    )

                flow = InstalledAppFlow.from_client_secrets_file(
                    str(self._credentials_path), SCOPES
                )
                creds = flow.run_local_server(port=0)

            # Save token for next time
            self._workspace.mkdir(parents=True, exist_ok=True)
            self._token_path.write_text(creds.to_json())

        self._service = build("gmail", "v1", credentials=creds)
        return self._service

    def _parse_message(self, msg: dict, include_body: bool = False) -> GmailMessage:
        """Parse Gmail API message into GmailMessage."""
        headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}

        # Parse date
        date = None
        if "date" in headers:
            try:
                from email.utils import parsedate_to_datetime
                date = parsedate_to_datetime(headers["date"])
            except Exception:
                pass

        # Get body if requested
        body = ""
        if include_body:
            body = self._extract_body(msg.get("payload", {}))

        # Check if read
        labels = msg.get("labelIds", [])
        is_read = "UNREAD" not in labels

        return GmailMessage(
            id=msg["id"],
            thread_id=msg.get("threadId", ""),
            subject=headers.get("subject", "(No subject)"),
            sender=headers.get("from", "Unknown"),
            to=headers.get("to", ""),
            date=date,
            snippet=msg.get("snippet", ""),
            body=body,
            is_read=is_read,
        )

    def _extract_body(self, payload: dict) -> str:
        """Extract plain text body from message payload."""
        if "body" in payload and payload["body"].get("data"):
            return base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="replace")

        if "parts" in payload:
            for part in payload["parts"]:
                if part.get("mimeType") == "text/plain":
                    if "body" in part and part["body"].get("data"):
                        return base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", errors="replace")
                # Recursively check nested parts
                if "parts" in part:
                    body = self._extract_body(part)
                    if body:
                        return body

        return ""

    @skill_function(description="List recent emails from inbox")
    async def list_inbox(
        self,
        limit: int = 10,
        unread_only: bool = False,
    ) -> str:
        """List recent emails.

        Args:
            limit: Maximum emails to return
            unread_only: Only show unread emails

        Returns:
            List of emails
        """
        try:
            service = self._get_service()

            # Build query
            query = "in:inbox"
            if unread_only:
                query += " is:unread"

            # List messages
            results = service.users().messages().list(
                userId="me",
                q=query,
                maxResults=limit,
            ).execute()

            messages = results.get("messages", [])

            if not messages:
                return "No emails found."

            # Get message details
            emails = []
            for msg_ref in messages:
                msg = service.users().messages().get(
                    userId="me",
                    id=msg_ref["id"],
                    format="metadata",
                    metadataHeaders=["From", "Subject", "Date"],
                ).execute()
                emails.append(self._parse_message(msg))

            lines = [f"Recent emails ({len(emails)}):\n"]
            for em in emails:
                date_str = em.date.strftime("%m/%d %H:%M") if em.date else "Unknown"
                sender_short = em.sender.split("<")[0].strip()[:30]
                subject_short = em.subject[:50] or "(No subject)"
                unread_marker = "●" if not em.is_read else " "
                lines.append(f"{unread_marker} [{date_str}] {sender_short}")
                lines.append(f"  {subject_short}")
                lines.append(f"  ID: {em.id}")
                lines.append("")

            return "\n".join(lines)

        except HttpError as e:
            return f"Gmail API error: {e}"
        except Exception as e:
            return f"Failed to list emails: {e}"

    @skill_function(description="Read a specific email by ID")
    async def read_email(self, email_id: str) -> str:
        """Read a specific email.

        Args:
            email_id: Email ID from list_inbox

        Returns:
            Full email content
        """
        try:
            service = self._get_service()

            msg = service.users().messages().get(
                userId="me",
                id=email_id,
                format="full",
            ).execute()

            email_msg = self._parse_message(msg, include_body=True)

            lines = [
                f"**Subject:** {email_msg.subject}",
                f"**From:** {email_msg.sender}",
                f"**To:** {email_msg.to}",
                f"**Date:** {email_msg.date}",
                "",
                "**Body:**",
                email_msg.body[:3000] if email_msg.body else "(No body)",
            ]

            return "\n".join(lines)

        except HttpError as e:
            return f"Gmail API error: {e}"
        except Exception as e:
            return f"Failed to read email: {e}"

    @skill_function(description="Send an email")
    async def send(
        self,
        to: str,
        subject: str,
        body: str,
        cc: str = "",
        bcc: str = "",
    ) -> str:
        """Send an email via Gmail API.

        Args:
            to: Recipient email address
            subject: Email subject
            body: Email body (plain text)
            cc: CC recipients (comma-separated)
            bcc: BCC recipients (comma-separated)

        Returns:
            Confirmation message
        """
        try:
            service = self._get_service()

            # Get sender email
            profile = service.users().getProfile(userId="me").execute()
            sender_email = profile["emailAddress"]

            # Create message
            msg = MIMEMultipart()
            msg["From"] = sender_email
            msg["To"] = to
            msg["Subject"] = subject

            if cc:
                msg["Cc"] = cc
            if bcc:
                msg["Bcc"] = bcc

            msg.attach(MIMEText(body, "plain"))

            # Encode message
            raw = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")

            # Send
            result = service.users().messages().send(
                userId="me",
                body={"raw": raw},
            ).execute()

            return f"Email sent to {to}: {subject} (ID: {result['id']})"

        except HttpError as e:
            error_details = json.loads(e.content.decode())
            error_msg = error_details.get("error", {}).get("message", str(e))
            return f"Gmail API error: {error_msg}"
        except Exception as e:
            return f"Failed to send email: {e}"

    @skill_function(description="Search emails")
    async def search(
        self,
        query: str,
        limit: int = 10,
    ) -> str:
        """Search emails using Gmail search syntax.

        Args:
            query: Search query (supports Gmail search operators)
                   Examples: "from:someone@example.com", "subject:meeting", "is:unread"
            limit: Maximum results

        Returns:
            Matching emails
        """
        try:
            service = self._get_service()

            results = service.users().messages().list(
                userId="me",
                q=query,
                maxResults=limit,
            ).execute()

            messages = results.get("messages", [])

            if not messages:
                return f"No emails found matching: {query}"

            emails = []
            for msg_ref in messages:
                msg = service.users().messages().get(
                    userId="me",
                    id=msg_ref["id"],
                    format="metadata",
                    metadataHeaders=["From", "Subject", "Date"],
                ).execute()
                emails.append(self._parse_message(msg))

            lines = [f"Emails matching '{query}' ({len(emails)}):\n"]
            for em in emails:
                date_str = em.date.strftime("%m/%d") if em.date else "?"
                sender_short = em.sender.split("<")[0].strip()[:25]
                lines.append(f"• [{date_str}] {sender_short}: {em.subject[:40]}")
                lines.append(f"  ID: {em.id}")

            return "\n".join(lines)

        except HttpError as e:
            return f"Gmail API error: {e}"
        except Exception as e:
            return f"Search failed: {e}"

    @skill_function(description="Get unread email count")
    async def unread_count(self) -> str:
        """Get number of unread emails.

        Returns:
            Unread count
        """
        try:
            service = self._get_service()

            results = service.users().messages().list(
                userId="me",
                q="is:unread in:inbox",
            ).execute()

            count = results.get("resultSizeEstimate", 0)
            return f"Unread emails: {count}"

        except HttpError as e:
            return f"Gmail API error: {e}"
        except Exception as e:
            return f"Failed to get unread count: {e}"

    @skill_function(description="Mark email as read")
    async def mark_read(self, email_id: str) -> str:
        """Mark an email as read.

        Args:
            email_id: Email ID

        Returns:
            Confirmation message
        """
        try:
            service = self._get_service()

            service.users().messages().modify(
                userId="me",
                id=email_id,
                body={"removeLabelIds": ["UNREAD"]},
            ).execute()

            return f"Marked email {email_id} as read"

        except HttpError as e:
            return f"Gmail API error: {e}"
        except Exception as e:
            return f"Failed to mark as read: {e}"

    @skill_function(description="Mark email as unread")
    async def mark_unread(self, email_id: str) -> str:
        """Mark an email as unread.

        Args:
            email_id: Email ID

        Returns:
            Confirmation message
        """
        try:
            service = self._get_service()

            service.users().messages().modify(
                userId="me",
                id=email_id,
                body={"addLabelIds": ["UNREAD"]},
            ).execute()

            return f"Marked email {email_id} as unread"

        except HttpError as e:
            return f"Gmail API error: {e}"
        except Exception as e:
            return f"Failed to mark as unread: {e}"

    @skill_function(description="Delete an email (move to trash)")
    async def delete(self, email_id: str) -> str:
        """Delete an email (moves to trash).

        Args:
            email_id: Email ID

        Returns:
            Confirmation message
        """
        try:
            service = self._get_service()

            service.users().messages().trash(
                userId="me",
                id=email_id,
            ).execute()

            return f"Moved email {email_id} to trash"

        except HttpError as e:
            return f"Gmail API error: {e}"
        except Exception as e:
            return f"Failed to delete email: {e}"

    @skill_function(description="List email labels/folders")
    async def list_labels(self) -> str:
        """List available labels/folders.

        Returns:
            List of labels
        """
        try:
            service = self._get_service()

            results = service.users().labels().list(userId="me").execute()
            labels = results.get("labels", [])

            lines = ["Gmail labels:"]
            for label in sorted(labels, key=lambda x: x["name"]):
                label_type = label.get("type", "user")
                if label_type == "system":
                    lines.append(f"  • {label['name']} (system)")
                else:
                    lines.append(f"  • {label['name']}")

            return "\n".join(lines)

        except HttpError as e:
            return f"Gmail API error: {e}"
        except Exception as e:
            return f"Failed to list labels: {e}"

    @skill_function(description="Check Gmail API setup status")
    async def check_setup(self) -> str:
        """Check if Gmail API is configured.

        Returns:
            Setup status
        """
        status = ["Gmail API setup status:"]
        status.append(f"  Library installed: {'✓' if GMAIL_API_AVAILABLE else '✗'}")
        status.append(f"  Credentials file: {'✓' if self._credentials_path.exists() else '✗'} {self._credentials_path}")
        status.append(f"  Token file: {'✓' if self._token_path.exists() else '✗'} {self._token_path}")

        if not GMAIL_API_AVAILABLE:
            status.append("\nInstall with: pip install google-auth-oauthlib google-api-python-client")
            return "\n".join(status)

        if self._token_path.exists():
            try:
                service = self._get_service()
                profile = service.users().getProfile(userId="me").execute()
                status.append(f"  Connected as: {profile['emailAddress']}")
                status.append("  Connection: ✓ Working")
            except Exception as e:
                status.append(f"  Connection: ✗ {e}")
        else:
            status.append("  Connection: Not authenticated yet")
            status.append("\nRun any Gmail command to start OAuth flow")

        return "\n".join(status)
