"""Web skill for fetching and searching the internet.

Provides HTTP fetching and basic web capabilities.
"""

from __future__ import annotations

import json
import logging
import re
from urllib.parse import urlparse

import httpx

from ..base import BaseSkill, skill_function

logger = logging.getLogger(__name__)

# Try to import trafilatura for article extraction
try:
    import trafilatura
    TRAFILATURA_AVAILABLE = True
except ImportError:
    TRAFILATURA_AVAILABLE = False


class WebSkill(BaseSkill):
    """Web operations: fetch pages, make HTTP requests."""

    def __init__(
        self,
        timeout: float = 30.0,
        max_response_size: int = 100000,
        blocked_domains: list[str] | None = None,
    ):
        """Initialize web skill.

        Args:
            timeout: Request timeout in seconds
            max_response_size: Maximum response size in bytes
            blocked_domains: Domains to block
        """
        self.timeout = timeout
        self.max_response_size = max_response_size
        self.blocked_domains = blocked_domains or []

    @property
    def name(self) -> str:
        return "web"

    @property
    def description(self) -> str:
        return "Fetch web pages and make HTTP requests"

    def _is_blocked(self, url: str) -> bool:
        """Check if URL domain is blocked."""
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()

            for blocked in self.blocked_domains:
                if domain == blocked or domain.endswith(f".{blocked}"):
                    return True

            return False
        except:
            return True

    def _strip_html(self, html: str) -> str:
        """Convert HTML to plain text."""
        # Remove script and style elements
        html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)

        # Remove HTML tags
        text = re.sub(r"<[^>]+>", " ", html)

        # Decode common entities
        text = text.replace("&nbsp;", " ")
        text = text.replace("&amp;", "&")
        text = text.replace("&lt;", "<")
        text = text.replace("&gt;", ">")
        text = text.replace("&quot;", '"')

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    @skill_function(description="Fetch a web page and return its content")
    async def fetch(self, url: str, as_text: bool = True) -> str:
        """Fetch content from a URL.

        Args:
            url: URL to fetch
            as_text: If True, strip HTML and return plain text

        Returns:
            Page content
        """
        if self._is_blocked(url):
            return f"Error: Domain is blocked: {url}"

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=True,
            ) as client:
                response = await client.get(url)
                response.raise_for_status()

                content = response.text

                # Truncate if too large
                if len(content) > self.max_response_size:
                    content = content[:self.max_response_size] + "\n... (truncated)"

                if as_text:
                    content = self._strip_html(content)

                return content

        except httpx.TimeoutException:
            return f"Error: Request timed out: {url}"
        except httpx.HTTPStatusError as e:
            return f"Error: HTTP {e.response.status_code}: {url}"
        except Exception as e:
            return f"Error fetching URL: {e}"

    @skill_function(description="Make an HTTP request with custom method and data")
    async def request(
        self,
        url: str,
        method: str = "GET",
        data: str = "",
        headers: str = "",
    ) -> str:
        """Make an HTTP request.

        Args:
            url: URL to request
            method: HTTP method (GET, POST, PUT, DELETE)
            data: Request body (JSON string for POST/PUT)
            headers: Headers as JSON string

        Returns:
            Response status and body
        """
        if self._is_blocked(url):
            return f"Error: Domain is blocked: {url}"

        method = method.upper()
        if method not in ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"):
            return f"Error: Invalid method: {method}"

        try:
            # Parse headers
            request_headers = {}
            if headers:
                try:
                    request_headers = json.loads(headers)
                except json.JSONDecodeError:
                    return "Error: Invalid headers JSON"

            # Parse body
            request_data = None
            json_data = None
            if data:
                try:
                    json_data = json.loads(data)
                except json.JSONDecodeError:
                    request_data = data  # Use as form data

            async with httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=True,
            ) as client:
                response = await client.request(
                    method=method,
                    url=url,
                    headers=request_headers,
                    json=json_data,
                    data=request_data,
                )

                body = response.text
                if len(body) > self.max_response_size:
                    body = body[:self.max_response_size] + "\n... (truncated)"

                return f"Status: {response.status_code}\n\n{body}"

        except Exception as e:
            return f"Error making request: {e}"

    @skill_function(description="Download a file from a URL")
    async def download(self, url: str, save_path: str) -> str:
        """Download a file from URL.

        Args:
            url: URL to download
            save_path: Path to save the file

        Returns:
            Success message or error
        """
        if self._is_blocked(url):
            return f"Error: Domain is blocked: {url}"

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout * 2,  # Longer timeout for downloads
                follow_redirects=True,
            ) as client:
                response = await client.get(url)
                response.raise_for_status()

                # Write to file
                from pathlib import Path
                path = Path(save_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(response.content)

                size = len(response.content)
                return f"Downloaded {size} bytes to {save_path}"

        except Exception as e:
            return f"Error downloading: {e}"

    @skill_function(description="Check if a URL is accessible")
    async def ping(self, url: str) -> str:
        """Check if a URL is accessible.

        Args:
            url: URL to check

        Returns:
            Status information
        """
        if self._is_blocked(url):
            return f"blocked: {url}"

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.head(url, follow_redirects=True)
                return f"ok: {response.status_code}"
        except Exception as e:
            return f"error: {e}"

    @skill_function(description="Extract article content from a URL (news, blog posts, etc.)")
    async def read_article(self, url: str, include_metadata: bool = True) -> str:
        """Extract and read the main article content from a web page.

        This is optimized for news articles, blog posts, and similar content.
        It extracts the main text content, removing ads, navigation, and other clutter.

        Args:
            url: URL of the article to read
            include_metadata: Include title, author, date if available

        Returns:
            Extracted article content
        """
        if self._is_blocked(url):
            return f"Error: Domain is blocked: {url}"

        if not TRAFILATURA_AVAILABLE:
            # Fallback to basic fetch if trafilatura not available
            logger.warning("trafilatura not available, using basic fetch")
            return await self.fetch(url, as_text=True)

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=True,
            ) as client:
                response = await client.get(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:120.0) Gecko/20100101 Firefox/120.0"
                    },
                )
                response.raise_for_status()
                html = response.text

            # Extract article using trafilatura
            extracted = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=True,
                include_links=False,
                output_format="txt",
                favor_precision=True,
            )

            if not extracted:
                # Fallback to basic extraction
                return await self.fetch(url, as_text=True)

            result_parts = []

            # Get metadata if requested
            if include_metadata:
                metadata = trafilatura.extract_metadata(html)
                if metadata:
                    if metadata.title:
                        result_parts.append(f"**{metadata.title}**")
                    meta_info = []
                    if metadata.author:
                        meta_info.append(f"By: {metadata.author}")
                    if metadata.date:
                        meta_info.append(f"Date: {metadata.date}")
                    if metadata.sitename:
                        meta_info.append(f"Source: {metadata.sitename}")
                    if meta_info:
                        result_parts.append(" | ".join(meta_info))
                    result_parts.append(f"URL: {url}")
                    result_parts.append("")  # Empty line

            result_parts.append(extracted)

            content = "\n".join(result_parts)

            # Truncate if too long
            if len(content) > self.max_response_size:
                content = content[:self.max_response_size] + "\n\n... (article truncated)"

            return content

        except httpx.TimeoutException:
            return f"Error: Request timed out: {url}"
        except httpx.HTTPStatusError as e:
            return f"Error: HTTP {e.response.status_code}: {url}"
        except Exception as e:
            logger.exception(f"Error extracting article from {url}")
            return f"Error reading article: {e}"

    @skill_function(description="Search and read: search for a topic and read the top result")
    async def search_and_read(self, query: str) -> str:
        """Search for a topic and automatically read the top article.

        This combines search + article extraction in one step.
        Useful for getting detailed information on a topic.

        Args:
            query: Search query

        Returns:
            Content from the top search result
        """
        # Note: When using Claude with --web-search, prefer Claude's native search
        # This is a fallback using DuckDuckGo directly
        try:
            search_url = "https://html.duckduckgo.com/html/"

            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    search_url,
                    data={"q": query},
                    headers={
                        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:120.0) Gecko/20100101 Firefox/120.0"
                    },
                )
                response.raise_for_status()

                # Extract first result URL
                import urllib.parse
                html = response.text

                # Find first result link
                pattern = r'<a rel="nofollow" class="result__a" href="([^"]+)"'
                match = re.search(pattern, html)

                if not match:
                    return f"No search results found for: {query}"

                result_url = match.group(1)

                # DuckDuckGo uses redirect URLs, extract actual URL
                if "uddg=" in result_url:
                    uddg_match = re.search(r'uddg=([^&]+)', result_url)
                    if uddg_match:
                        result_url = urllib.parse.unquote(uddg_match.group(1))

                # Now read the article
                article_content = await self.read_article(result_url)

                return f"**Search query:** {query}\n\n{article_content}"

        except Exception as e:
            return f"Error in search_and_read: {e}"
