"""Screenshot skill for capturing screen and OCR.

Provides tools for taking screenshots and extracting text.
"""

from __future__ import annotations

import base64
import io
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from ..base import BaseSkill, skill_function

# Try to import image libraries
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False


class ScreenshotSkill(BaseSkill):
    """Screenshot operations: capture screen, OCR text extraction.

    Dependencies:
    - PIL/Pillow: pip install Pillow
    - pytesseract: pip install pytesseract
    - tesseract-ocr: sudo apt install tesseract-ocr

    On Linux, also needs: sudo apt install gnome-screenshot or scrot
    """

    def __init__(self, workspace: Path | str | None = None):
        """Initialize screenshot skill.

        Args:
            workspace: Directory to save screenshots
        """
        self._workspace = Path(workspace) if workspace else Path.home() / ".agent"
        self._screenshots_dir = self._workspace / "screenshots"
        self._system = platform.system().lower()

    @property
    def name(self) -> str:
        return "screenshot"

    @property
    def description(self) -> str:
        return "Capture screenshots and extract text via OCR"

    def _ensure_dir(self) -> Path:
        """Ensure screenshots directory exists."""
        self._screenshots_dir.mkdir(parents=True, exist_ok=True)
        return self._screenshots_dir

    @skill_function(description="Take a screenshot of the entire screen")
    async def capture(
        self,
        filename: str = "",
        region: str = "",
    ) -> str:
        """Capture a screenshot.

        Args:
            filename: Optional filename (auto-generated if empty)
            region: Optional region "x,y,width,height" (full screen if empty)

        Returns:
            Path to saved screenshot or error message
        """
        self._ensure_dir()

        # Generate filename if not provided
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"screenshot_{timestamp}.png"

        if not filename.endswith(".png"):
            filename += ".png"

        output_path = self._screenshots_dir / filename

        try:
            if self._system == "linux":
                return await self._capture_linux(output_path, region)
            elif self._system == "darwin":
                return await self._capture_macos(output_path, region)
            elif self._system == "windows":
                return await self._capture_windows(output_path, region)
            else:
                return f"Screenshots not supported on {self._system}"
        except Exception as e:
            return f"Failed to capture screenshot: {e}"

    async def _capture_linux(self, output_path: Path, region: str) -> str:
        """Capture screenshot on Linux."""
        # Try different screenshot tools
        tools = ["gnome-screenshot", "scrot", "import"]

        for tool in tools:
            try:
                if tool == "gnome-screenshot":
                    cmd = ["gnome-screenshot", "-f", str(output_path)]
                    if region:
                        cmd.extend(["-a"])  # Area selection
                elif tool == "scrot":
                    cmd = ["scrot", str(output_path)]
                    if region:
                        x, y, w, h = map(int, region.split(","))
                        cmd = ["scrot", "-a", f"{x},{y},{w},{h}", str(output_path)]
                elif tool == "import":
                    # ImageMagick's import
                    cmd = ["import", "-window", "root", str(output_path)]

                result = subprocess.run(cmd, capture_output=True, timeout=10)

                if result.returncode == 0 and output_path.exists():
                    return f"Screenshot saved: {output_path}"

            except FileNotFoundError:
                continue
            except subprocess.TimeoutExpired:
                continue

        return "No screenshot tool available. Install gnome-screenshot or scrot."

    async def _capture_macos(self, output_path: Path, region: str) -> str:
        """Capture screenshot on macOS."""
        cmd = ["screencapture", "-x", str(output_path)]

        if region:
            x, y, w, h = map(int, region.split(","))
            cmd = ["screencapture", "-x", "-R", f"{x},{y},{w},{h}", str(output_path)]

        try:
            subprocess.run(cmd, check=True, timeout=10)
            return f"Screenshot saved: {output_path}"
        except subprocess.CalledProcessError as e:
            return f"Screenshot failed: {e}"

    async def _capture_windows(self, output_path: Path, region: str) -> str:
        """Capture screenshot on Windows using PowerShell."""
        if not PIL_AVAILABLE:
            return "Pillow not available. Install with: pip install Pillow"

        try:
            # Use PowerShell to get screen dimensions and capture
            script = '''
            Add-Type -AssemblyName System.Windows.Forms
            $screen = [System.Windows.Forms.Screen]::PrimaryScreen
            $bitmap = New-Object System.Drawing.Bitmap($screen.Bounds.Width, $screen.Bounds.Height)
            $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
            $graphics.CopyFromScreen($screen.Bounds.Location, [System.Drawing.Point]::Empty, $screen.Bounds.Size)
            $bitmap.Save("OUTPUTPATH")
            '''
            script = script.replace("OUTPUTPATH", str(output_path))

            subprocess.run(
                ["powershell", "-Command", script],
                check=True,
                capture_output=True,
                timeout=10,
            )

            if output_path.exists():
                return f"Screenshot saved: {output_path}"
            else:
                return "Screenshot capture failed"

        except Exception as e:
            return f"Screenshot failed: {e}"

    @skill_function(description="Extract text from an image using OCR")
    async def ocr(
        self,
        image_path: str,
        language: str = "eng",
    ) -> str:
        """Extract text from an image using OCR.

        Args:
            image_path: Path to the image file
            language: OCR language (eng, deu, fra, etc.)

        Returns:
            Extracted text
        """
        if not PIL_AVAILABLE:
            return "Pillow not available. Install with: pip install Pillow"

        if not TESSERACT_AVAILABLE:
            return "pytesseract not available. Install with: pip install pytesseract\nAlso install tesseract: sudo apt install tesseract-ocr"

        path = Path(image_path)
        if not path.exists():
            # Check in screenshots directory
            alt_path = self._screenshots_dir / image_path
            if alt_path.exists():
                path = alt_path
            else:
                return f"Image not found: {image_path}"

        try:
            image = Image.open(path)
            text = pytesseract.image_to_string(image, lang=language)

            if not text.strip():
                return "No text detected in image."

            return f"Extracted text:\n\n{text.strip()}"

        except Exception as e:
            return f"OCR failed: {e}"

    @skill_function(description="Take a screenshot and immediately extract text via OCR")
    async def capture_and_ocr(self, language: str = "eng") -> str:
        """Capture screenshot and extract text.

        Args:
            language: OCR language

        Returns:
            Extracted text from screenshot
        """
        # Capture screenshot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ocr_capture_{timestamp}.png"

        capture_result = await self.capture(filename=filename)

        if not capture_result.startswith("Screenshot saved:"):
            return capture_result

        # Extract the path from the result
        screenshot_path = self._screenshots_dir / filename

        # Run OCR
        return await self.ocr(str(screenshot_path), language)

    @skill_function(description="List saved screenshots")
    async def list_screenshots(self, limit: int = 20) -> str:
        """List saved screenshots.

        Args:
            limit: Maximum number to list

        Returns:
            List of screenshot files
        """
        self._ensure_dir()

        screenshots = sorted(
            self._screenshots_dir.glob("*.png"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:limit]

        if not screenshots:
            return "No screenshots saved."

        lines = [f"Screenshots ({len(screenshots)}):"]
        for ss in screenshots:
            size = ss.stat().st_size // 1024
            mtime = datetime.fromtimestamp(ss.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            lines.append(f"  - {ss.name} ({size}KB, {mtime})")

        return "\n".join(lines)

    @skill_function(description="Delete a screenshot")
    async def delete_screenshot(self, filename: str) -> str:
        """Delete a screenshot.

        Args:
            filename: Screenshot filename

        Returns:
            Confirmation message
        """
        path = self._screenshots_dir / filename

        if not path.exists():
            return f"Screenshot not found: {filename}"

        path.unlink()
        return f"Deleted: {filename}"
