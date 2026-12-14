"""Email skill for reading and sending emails via IMAP/SMTP.

Provides tools for email operations.
"""

from __future__ import annotations

import email
import imaplib
import smtplib
import ssl
from datetime import datetime
from email.header import decode_header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any
from dataclasses import dataclass

from ..base import BaseSkill, skill_function


@dataclass
class EmailMessage:
    """Represents an email message."""
    id: str
    subject: str
    sender: str
    to: str
    date: datetime | None
    body: str
    is_read: bool = False


class EmailSkill(BaseSkill):
    """Email operations: read, send, search emails via IMAP/SMTP.

    Supports:
    - Gmail (requires App Password)
    - Outlook/Office 365
    - Generic IMAP/SMTP servers

    For Gmail:
    1. Enable 2-factor authentication
    2. Create an App Password: https://myaccount.google.com/apppasswords
    3. Use the App Password as the password
    """

    # Common provider settings
    PROVIDERS = {
        "gmail": {
            "imap_host": "imap.gmail.com",
            "imap_port": 993,
            "smtp_host": "smtp.gmail.com",
            "smtp_port": 587,
        },
        "outlook": {
            "imap_host": "outlook.office365.com",
            "imap_port": 993,
            "smtp_host": "smtp.office365.com",
            "smtp_port": 587,
        },
        "yahoo": {
            "imap_host": "imap.mail.yahoo.com",
            "imap_port": 993,
            "smtp_host": "smtp.mail.yahoo.com",
            "smtp_port": 587,
        },
    }

    def __init__(
        self,
        email_address: str | None = None,
        password: str | None = None,
        provider: str = "gmail",
        imap_host: str | None = None,
        imap_port: int | None = None,
        smtp_host: str | None = None,
        smtp_port: int | None = None,
    ):
        """Initialize email skill.

        Args:
            email_address: Email address
            password: Email password (or app password)
            provider: Email provider (gmail, outlook, yahoo, custom)
            imap_host: Custom IMAP host
            imap_port: Custom IMAP port
            smtp_host: Custom SMTP host
            smtp_port: Custom SMTP port
        """
        self._email = email_address
        self._password = password

        # Get provider settings
        if provider in self.PROVIDERS:
            settings = self.PROVIDERS[provider]
            self._imap_host = imap_host or settings["imap_host"]
            self._imap_port = imap_port or settings["imap_port"]
            self._smtp_host = smtp_host or settings["smtp_host"]
            self._smtp_port = smtp_port or settings["smtp_port"]
        else:
            self._imap_host = imap_host
            self._imap_port = imap_port or 993
            self._smtp_host = smtp_host
            self._smtp_port = smtp_port or 587

        self._imap_connection = None

    @property
    def name(self) -> str:
        return "email"

    @property
    def description(self) -> str:
        return "Read and send emails"

    def _check_credentials(self) -> None:
        """Check if credentials are configured."""
        if not self._email or not self._password:
            raise RuntimeError(
                "Email credentials not configured. "
                "Provide email_address and password to EmailSkill."
            )

    def _get_imap_connection(self) -> imaplib.IMAP4_SSL:
        """Get IMAP connection."""
        self._check_credentials()

        if self._imap_connection:
            try:
                self._imap_connection.noop()
                return self._imap_connection
            except Exception:
                self._imap_connection = None

        context = ssl.create_default_context()
        conn = imaplib.IMAP4_SSL(self._imap_host, self._imap_port, ssl_context=context)
        conn.login(self._email, self._password)

        self._imap_connection = conn
        return conn

    def _decode_header_value(self, value: str) -> str:
        """Decode email header value."""
        if not value:
            return ""

        decoded_parts = []
        for part, encoding in decode_header(value):
            if isinstance(part, bytes):
                decoded_parts.append(part.decode(encoding or "utf-8", errors="replace"))
            else:
                decoded_parts.append(part)

        return " ".join(decoded_parts)

    def _parse_email(self, msg_data: bytes, msg_id: str) -> EmailMessage:
        """Parse raw email data into EmailMessage."""
        msg = email.message_from_bytes(msg_data)

        # Get headers
        subject = self._decode_header_value(msg.get("Subject", ""))
        sender = self._decode_header_value(msg.get("From", ""))
        to = self._decode_header_value(msg.get("To", ""))
        date_str = msg.get("Date", "")

        # Parse date
        date = None
        if date_str:
            try:
                date = email.utils.parsedate_to_datetime(date_str)
            except Exception:
                pass

        # Get body
        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                if content_type == "text/plain":
                    try:
                        body = part.get_payload(decode=True).decode("utf-8", errors="replace")
                        break
                    except Exception:
                        continue
        else:
            try:
                body = msg.get_payload(decode=True).decode("utf-8", errors="replace")
            except Exception:
                body = str(msg.get_payload())

        return EmailMessage(
            id=msg_id,
            subject=subject,
            sender=sender,
            to=to,
            date=date,
            body=body[:2000],  # Truncate body
        )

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
            conn = self._get_imap_connection()
            conn.select("INBOX")

            # Search criteria
            if unread_only:
                _, msg_ids = conn.search(None, "UNSEEN")
            else:
                _, msg_ids = conn.search(None, "ALL")

            ids = msg_ids[0].split()
            # Get most recent
            ids = ids[-limit:][::-1]

            if not ids:
                return "No emails found."

            emails = []
            for msg_id in ids:
                _, msg_data = conn.fetch(msg_id, "(RFC822)")
                if msg_data[0]:
                    email_msg = self._parse_email(msg_data[0][1], msg_id.decode())
                    emails.append(email_msg)

            lines = [f"Recent emails ({len(emails)}):\n"]
            for em in emails:
                date_str = em.date.strftime("%m/%d %H:%M") if em.date else "Unknown"
                sender_short = em.sender.split("<")[0].strip()[:30]
                subject_short = em.subject[:50] or "(No subject)"
                lines.append(f"• [{date_str}] {sender_short}")
                lines.append(f"  {subject_short}")
                lines.append(f"  ID: {em.id}")
                lines.append("")

            return "\n".join(lines)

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
            conn = self._get_imap_connection()
            conn.select("INBOX")

            _, msg_data = conn.fetch(email_id.encode(), "(RFC822)")
            if not msg_data[0]:
                return f"Email not found: {email_id}"

            email_msg = self._parse_email(msg_data[0][1], email_id)

            lines = [
                f"**Subject:** {email_msg.subject}",
                f"**From:** {email_msg.sender}",
                f"**To:** {email_msg.to}",
                f"**Date:** {email_msg.date}",
                "",
                "**Body:**",
                email_msg.body,
            ]

            return "\n".join(lines)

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
        """Send an email.

        Args:
            to: Recipient email address
            subject: Email subject
            body: Email body (plain text)
            cc: CC recipients (comma-separated)
            bcc: BCC recipients (comma-separated)

        Returns:
            Confirmation message
        """
        self._check_credentials()

        try:
            # Create message
            msg = MIMEMultipart()
            msg["From"] = self._email
            msg["To"] = to
            msg["Subject"] = subject

            if cc:
                msg["Cc"] = cc
            if bcc:
                msg["Bcc"] = bcc

            msg.attach(MIMEText(body, "plain"))

            # Connect and send
            context = ssl.create_default_context()

            with smtplib.SMTP(self._smtp_host, self._smtp_port) as server:
                server.starttls(context=context)
                server.login(self._email, self._password)

                # Build recipient list
                recipients = [to]
                if cc:
                    recipients.extend([addr.strip() for addr in cc.split(",")])
                if bcc:
                    recipients.extend([addr.strip() for addr in bcc.split(",")])

                server.sendmail(self._email, recipients, msg.as_string())

            return f"Email sent to {to}: {subject}"

        except Exception as e:
            return f"Failed to send email: {e}"

    @skill_function(description="Search emails by subject or sender")
    async def search(
        self,
        query: str,
        limit: int = 10,
        folder: str = "INBOX",
    ) -> str:
        """Search emails.

        Args:
            query: Search query (searches subject and sender)
            limit: Maximum results
            folder: Mail folder to search

        Returns:
            Matching emails
        """
        try:
            conn = self._get_imap_connection()
            conn.select(folder)

            # Search in subject and from
            _, msg_ids = conn.search(None, f'(OR SUBJECT "{query}" FROM "{query}")')

            ids = msg_ids[0].split()
            ids = ids[-limit:][::-1]

            if not ids:
                return f"No emails found matching '{query}'"

            emails = []
            for msg_id in ids:
                _, msg_data = conn.fetch(msg_id, "(RFC822)")
                if msg_data[0]:
                    email_msg = self._parse_email(msg_data[0][1], msg_id.decode())
                    emails.append(email_msg)

            lines = [f"Emails matching '{query}' ({len(emails)}):\n"]
            for em in emails:
                date_str = em.date.strftime("%m/%d") if em.date else "?"
                sender_short = em.sender.split("<")[0].strip()[:25]
                lines.append(f"• [{date_str}] {sender_short}: {em.subject[:40]}")

            return "\n".join(lines)

        except Exception as e:
            return f"Search failed: {e}"

    @skill_function(description="List mail folders")
    async def list_folders(self) -> str:
        """List available mail folders.

        Returns:
            List of folders
        """
        try:
            conn = self._get_imap_connection()
            _, folders = conn.list()

            lines = ["Mail folders:"]
            for folder in folders:
                # Parse folder name from response
                folder_str = folder.decode() if isinstance(folder, bytes) else str(folder)
                # Extract folder name (last quoted string)
                parts = folder_str.split('"')
                if len(parts) >= 2:
                    name = parts[-2]
                    lines.append(f"  • {name}")

            return "\n".join(lines)

        except Exception as e:
            return f"Failed to list folders: {e}"

    @skill_function(description="Mark email as read")
    async def mark_read(self, email_id: str) -> str:
        """Mark an email as read.

        Args:
            email_id: Email ID

        Returns:
            Confirmation message
        """
        try:
            conn = self._get_imap_connection()
            conn.select("INBOX")
            conn.store(email_id.encode(), "+FLAGS", "\\Seen")
            return f"Marked email {email_id} as read"
        except Exception as e:
            return f"Failed to mark as read: {e}"

    @skill_function(description="Delete an email")
    async def delete(self, email_id: str) -> str:
        """Delete an email.

        Args:
            email_id: Email ID

        Returns:
            Confirmation message
        """
        try:
            conn = self._get_imap_connection()
            conn.select("INBOX")
            conn.store(email_id.encode(), "+FLAGS", "\\Deleted")
            conn.expunge()
            return f"Deleted email {email_id}"
        except Exception as e:
            return f"Failed to delete email: {e}"

    @skill_function(description="Get unread email count")
    async def unread_count(self) -> str:
        """Get number of unread emails.

        Returns:
            Unread count
        """
        try:
            conn = self._get_imap_connection()
            conn.select("INBOX")
            _, msg_ids = conn.search(None, "UNSEEN")
            count = len(msg_ids[0].split()) if msg_ids[0] else 0
            return f"Unread emails: {count}"
        except Exception as e:
            return f"Failed to get unread count: {e}"

    @skill_function(description="Check email setup status")
    async def check_setup(self) -> str:
        """Check if email is configured.

        Returns:
            Setup status
        """
        status = ["Email setup status:"]
        status.append(f"  Email configured: {'✓' if self._email else '✗'}")
        status.append(f"  Password configured: {'✓' if self._password else '✗'}")
        status.append(f"  IMAP host: {self._imap_host or 'not set'}")
        status.append(f"  SMTP host: {self._smtp_host or 'not set'}")

        if self._email and self._password:
            try:
                conn = self._get_imap_connection()
                conn.noop()
                status.append("  Connection: ✓ Connected")
            except Exception as e:
                status.append(f"  Connection: ✗ {e}")

        return "\n".join(status)
