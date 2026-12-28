"""SRT file parsing and generation utilities."""

import logging
import re
from dataclasses import dataclass, replace
from datetime import timedelta

from subtitle_translator._vendor import srt

logger = logging.getLogger(__name__)

_RLE = "\u202b"  # RIGHT-TO-LEFT EMBEDDING
_PDF = "\u202c"  # POP DIRECTIONAL FORMATTING
_HTML_TAG_RE = re.compile(r"<[^<>]+>")
_TOKEN_RE = re.compile(r"(?:<[^<>]+>|[^\s<]+|<)+")
_OPENING_TAG_ONLY_RE = re.compile(r"^(?:<(?!/)[^<>]+>)+$")
_CLOSING_TAG_ONLY_RE = re.compile(r"^(?:</[^<>]+>)+$")


def _visible_length(text: str) -> int:
    """Character count excluding HTML tags and RTL directional markers."""
    stripped = _HTML_TAG_RE.sub("", text)
    return len(stripped.replace(_RLE, "").replace(_PDF, ""))


def _has_outer_rtl_wrapper(line: str) -> bool:
    """True when the entire line is wrapped in a single matching U+202B..U+202C pair."""
    if not (line.startswith(_RLE) and line.endswith(_PDF)):
        return False
    depth = 0
    for index, ch in enumerate(line):
        if ch == _RLE:
            depth += 1
        elif ch == _PDF:
            depth -= 1
            if depth == 0 and index < len(line) - 1:
                return False
            if depth < 0:
                return False
    return depth == 0


def _tokenize_line(line: str) -> list[str]:
    """Split a subtitle line on whitespace without breaking inside <...> HTML tags."""
    raw = _TOKEN_RE.findall(line)
    tokens: list[str] = []
    pending_prefix: list[str] = []
    for token in raw:
        if _OPENING_TAG_ONLY_RE.match(token):
            pending_prefix.append(token)
        elif _CLOSING_TAG_ONLY_RE.match(token) and tokens and not pending_prefix:
            tokens[-1] = f"{tokens[-1]} {token}"
        else:
            if pending_prefix:
                token = f"{' '.join(pending_prefix)} {token}"
                pending_prefix.clear()
            tokens.append(token)
    if pending_prefix:
        prefix = " ".join(pending_prefix)
        if tokens:
            tokens[-1] = f"{tokens[-1]} {prefix}"
        else:
            tokens.append(prefix)
    return tokens


def _wrap_single_line(line: str, max_chars_per_line: int) -> list[str]:
    """Wrap one subtitle line while preserving all words, HTML tags, and RTL markers."""
    wrapped_rtl = _has_outer_rtl_wrapper(line)
    inner = line[1:-1] if wrapped_rtl else line

    if _visible_length(inner) <= max_chars_per_line:
        return [line]

    tokens = _tokenize_line(inner)
    if not tokens:
        return [line]

    lines: list[str] = []
    current: list[str] = []
    current_visible = 0

    for token in tokens:
        token_visible = _visible_length(token)
        added_len = token_visible + (1 if current else 0)
        if current and current_visible + added_len > max_chars_per_line:
            lines.append(" ".join(current))
            current = [token]
            current_visible = token_visible
        else:
            current.append(token)
            current_visible += added_len

    if current:
        lines.append(" ".join(current))

    if wrapped_rtl:
        return [f"{_RLE}{item}{_PDF}" for item in lines]
    return lines


@dataclass
class SubtitleEntry:
    """A single subtitle entry with timing and content."""

    index: int
    start: timedelta
    end: timedelta
    content: str
    proprietary: str = ""  # For any proprietary data in the subtitle

    def to_srt_subtitle(self) -> srt.Subtitle:
        """Convert to srt library Subtitle object."""
        return srt.Subtitle(
            index=self.index,
            start=self.start,
            end=self.end,
            content=self.content,
            proprietary=self.proprietary,
        )

    @classmethod
    def from_srt_subtitle(cls, sub: srt.Subtitle) -> "SubtitleEntry":
        """Create from srt library Subtitle object."""
        return cls(
            index=sub.index,
            start=sub.start,
            end=sub.end,
            content=sub.content,
            proprietary=sub.proprietary if hasattr(sub, "proprietary") else "",
        )


class SRTParserError(Exception):
    """Exception raised for SRT parsing errors."""

    def __init__(self, message: str, line_number: int | None = None):
        super().__init__(message)
        self.message = message
        self.line_number = line_number


class SRTParser:
    """Parser for SRT subtitle files."""

    def __init__(self):
        """Initialize the SRT parser."""
        pass

    def parse(self, content: str) -> list[SubtitleEntry]:
        """
        Parse SRT content into a list of SubtitleEntry objects.

        Args:
            content: Raw SRT file content as string

        Returns:
            List of SubtitleEntry objects

        Raises:
            SRTParserError: If parsing fails
        """
        try:
            # Use the srt library to parse
            subtitles = list(srt.parse(content))
            return [SubtitleEntry.from_srt_subtitle(sub) for sub in subtitles]
        except srt.SRTParseError as e:
            raise SRTParserError(f"Failed to parse SRT content: {str(e)}") from e
        except Exception as e:
            raise SRTParserError(f"Unexpected error parsing SRT: {str(e)}") from e

    def compose(self, entries: list[SubtitleEntry]) -> str:
        """
        Compose SubtitleEntry objects back into SRT format.

        Args:
            entries: List of SubtitleEntry objects

        Returns:
            SRT formatted string
        """
        subtitles = [entry.to_srt_subtitle() for entry in entries]
        return srt.compose(subtitles)

    def composed_numbers(self, entries: list[SubtitleEntry]) -> dict[int, int]:
        """The number each entry's cue gets from ``compose``, by the entry's own index.

        Composing sorts the cues, leaves out the empty ones and counts from one.
        """
        cues = [(entry.index, entry.to_srt_subtitle()) for entry in entries]
        kept = {id(cue) for cue in srt.sort_and_reindex([cue for _, cue in cues], in_place=True)}
        return {index: cue.index for index, cue in cues if id(cue) in kept}

    def with_positions(self, entries: list[SubtitleEntry]) -> list[SubtitleEntry]:
        """Entries whose indexes can serve as unique integer positions.

        A cue may carry no index (the timing line comes first), and a file may repeat or
        mis-type its numbers. When every index is a distinct integer the entries are returned
        as they are; otherwise each cue gets its place in the file, counted from one. Composing
        renumbers the cues anyway, so the output does not depend on the old numbers.
        """
        indexes = [entry.index for entry in entries]
        if all(isinstance(i, int) and not isinstance(i, bool) for i in indexes) and len(
            set(indexes)
        ) == len(indexes):
            return entries
        return [replace(entry, index=place) for place, entry in enumerate(entries, start=1)]

    def extract_lines_for_translation(self, entries: list[SubtitleEntry]) -> list[dict[str, str]]:
        """
        Extract subtitle content for translation.

        Converts subtitle entries into the format needed for the translation API.

        Args:
            entries: List of SubtitleEntry objects

        Returns:
            List of {"index": "X", "content": "text"} dictionaries
        """
        return [{"index": str(entry.index), "content": entry.content} for entry in entries]

    def apply_translations(
        self,
        entries: list[SubtitleEntry],
        translations: list[dict[str, str]],
        is_rtl: bool = False,
    ) -> list[SubtitleEntry]:
        """
        Apply translated content back to subtitle entries.

        Args:
            entries: Original list of SubtitleEntry objects
            translations: List of {"index": "X", "content": "translated"} dictionaries
            is_rtl: Whether to add RTL markers for right-to-left languages

        Returns:
            New list of SubtitleEntry objects with translated content
        """
        # Build a mapping from index to translated content
        translation_map = {t["index"]: t["content"] for t in translations}

        translated_entries = []
        for entry in entries:
            translated_content = translation_map.get(str(entry.index), entry.content)

            # Add RTL markers if needed
            if is_rtl:
                translated_content = self._add_rtl_markers(translated_content)

            translated_entries.append(
                SubtitleEntry(
                    index=entry.index,
                    start=entry.start,
                    end=entry.end,
                    content=translated_content,
                    proprietary=entry.proprietary,
                )
            )

        return translated_entries

    def _add_rtl_markers(self, text: str) -> str:
        """Add Right-to-Left directional markers to text."""
        return add_rtl_markers(text)

    def validate_srt(self, content: str) -> tuple[bool, str | None]:
        """
        Validate SRT content.

        Args:
            content: Raw SRT file content

        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            subtitles = list(srt.parse(content))
            if not subtitles:
                return False, "No subtitles found in content"
            return True, None
        except srt.SRTParseError as e:
            return False, f"Invalid SRT format: {str(e)}"
        except Exception as e:
            return False, f"Validation error: {str(e)}"

    def get_subtitle_count(self, content: str) -> int:
        """
        Get the number of subtitles in SRT content.

        Args:
            content: Raw SRT file content

        Returns:
            Number of subtitles, or 0 if parsing fails
        """
        try:
            return len(list(srt.parse(content)))
        except Exception:
            return 0

    def split_long_subtitles(
        self,
        entries: list[SubtitleEntry],
        max_chars_per_line: int = 42,
        max_lines: int = 2,
    ) -> list[SubtitleEntry]:
        """
        Split subtitles that are too long into multiple lines.

        Wraps lines exceeding ``max_chars_per_line`` visible characters without
        dropping overflow lines, splitting inside HTML tags, or unbalancing
        RTL U+202B/U+202C markers.

        Args:
            entries: List of SubtitleEntry objects
            max_chars_per_line: Maximum visible characters per line
            max_lines: Soft preferred line count (overflow lines are preserved, never truncated)

        Returns:
            List of SubtitleEntry objects with content wrapped if needed
        """
        if max_chars_per_line <= 0:
            return list(entries)

        processed = []
        for entry in entries:
            wrapped_lines: list[str] = []
            for raw_line in entry.content.split("\n"):
                wrapped_lines.extend(_wrap_single_line(raw_line, max_chars_per_line))

            new_content = "\n".join(wrapped_lines)
            if new_content == entry.content:
                processed.append(entry)
                continue

            processed.append(
                SubtitleEntry(
                    index=entry.index,
                    start=entry.start,
                    end=entry.end,
                    content=new_content,
                    proprietary=entry.proprietary,
                )
            )

        return processed


def add_rtl_markers(text: str) -> str:
    """
    Add Right-to-Left directional markers to text.

    Args:
        text: Text content

    Returns:
        Text with RTL markers added
    """
    RLE = "\u202b"  # RIGHT-TO-LEFT EMBEDDING
    PDF = "\u202c"  # POP DIRECTIONAL FORMATTING

    lines = text.split("\n")
    marked_lines = []

    for line in lines:
        if line.strip():
            marked_lines.append(f"{RLE}{line}{PDF}")
        else:
            marked_lines.append(line)

    return "\n".join(marked_lines)


def get_srt_parser() -> SRTParser:
    """Factory function to get an SRT parser instance."""
    return SRTParser()
