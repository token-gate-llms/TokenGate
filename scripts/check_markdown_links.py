#!/usr/bin/env python3
"""Check that relative links in Markdown files point to existing files.

Walks a repository for ``*.md`` files and verifies every relative link target
found in Markdown links/images, reference link definitions, and HTML
``<img>``/``<a>``/``<source>`` tags.  External URLs, same-file anchors, and
targets inside fenced code blocks or inline code spans are ignored.

Exits 0 when every relative link resolves inside the repository and exists on
disk; exits 1 with one error line per broken link otherwise.
"""

from __future__ import annotations

import argparse
import html.parser
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

SKIP_DIRS = frozenset(
    {".git", ".venv", "venv", "__pycache__", "build", "dist", "node_modules"}
)

# HTML tags whose URL attribute should be checked.
HTML_TAG_ATTRS = {"img": "src", "a": "href", "source": "src"}

# A URL scheme such as ``https:``, ``mailto:``, ``data:`` or ``javascript:``.
SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")

# A reference link definition at the start of a line: ``[id]: target``.
REFERENCE_DEF_RE = re.compile(r"^ {0,3}\[([^\]]+)\]:[ \t]*(.*)$")

# An opening code fence: three or more backticks or tildes, at most 3 spaces in.
FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True)
class Link:
    """A link target extracted from a Markdown file."""

    target: str
    line: int


@dataclass(frozen=True)
class BrokenLink:
    """A relative link whose target is missing or escapes the repo root."""

    md_path: str
    line: int
    raw_target: str
    resolved_path: str


class LinkTagParser(html.parser.HTMLParser):
    """Collect link targets from HTML ``<img>``, ``<a>`` and ``<source>`` tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[Link] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Record the URL attribute of a supported HTML tag."""
        attr_name = HTML_TAG_ATTRS.get(tag.lower())
        if attr_name is None:
            return
        for name, value in attrs:
            if name.lower() == attr_name and value and value.strip():
                line, _column = self.getpos()
                self.links.append(Link(target=value.strip(), line=line))
                return


def iter_markdown_files(root: Path) -> list[Path]:
    """Return all ``*.md`` files under *root*, skipping vendor/build folders."""
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if name.endswith(".md"):
                files.append(Path(dirpath) / name)
    return files


def _fence_open(line: str) -> tuple[str, int] | None:
    """Return ``(fence_char, fence_length)`` if *line* opens a code fence."""
    match = FENCE_OPEN_RE.match(line)
    if match is None:
        return None
    marker, info = match.group(1), match.group(2)
    if marker[0] == "`" and "`" in info:
        # CommonMark: backtick fence info strings may not contain backticks.
        return None
    return marker[0], len(marker)


def _fence_close(line: str, char: str, length: int) -> bool:
    """Return True if *line* closes a fence of *char* with at least *length*."""
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3:
        return False
    run = len(stripped) - len(stripped.lstrip(char))
    return run >= length and stripped[run:].strip() == ""


def _is_escaped(text: str, index: int) -> bool:
    """Return True if the character at *index* is backslash-escaped."""
    backslashes = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 1


def strip_inline_code(line: str) -> str:
    """Replace inline code spans in *line* with spaces, keeping column layout."""
    chars = list(line)
    index = 0
    while index < len(line):
        if line[index] != "`" or _is_escaped(line, index):
            index += 1
            continue
        run_end = index
        while run_end < len(line) and line[run_end] == "`":
            run_end += 1
        run_length = run_end - index
        search = run_end
        close_end = -1
        while search < len(line):
            if line[search] != "`":
                search += 1
                continue
            candidate_end = search
            while candidate_end < len(line) and line[candidate_end] == "`":
                candidate_end += 1
            if candidate_end - search == run_length:
                close_end = candidate_end
                break
            search = candidate_end
        if close_end == -1:
            # Unmatched backtick runs are literal text in CommonMark.
            index = run_end
            continue
        for pos in range(index, close_end):
            chars[pos] = " "
        index = close_end
    return "".join(chars)


def prepare_lines(text: str) -> list[str]:
    """Blank fenced code blocks and inline code spans, preserving line numbers."""
    prepared: list[str] = []
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        if fence is not None:
            char, length = fence
            if _fence_close(line, char, length):
                fence = None
            prepared.append("")
            continue
        opened = _fence_open(line)
        if opened is not None:
            fence = opened
            prepared.append("")
            continue
        prepared.append(strip_inline_code(line))
    return prepared


def _find_closing_bracket(text: str, start: int) -> int | None:
    """Return the index of the ``]`` matching ``text[start] == '['``."""
    depth = 0
    index = start
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return None


def _parse_inline_destination(text: str, start: int) -> tuple[str, int] | None:
    """Parse ``(target "title")`` after a link's closing ``]``.

    *start* must point at the opening ``(``.  Supports ``<target>``, optional
    quoted or parenthesised titles, and balanced parentheses in the target.
    Returns ``(target, index_after_closing_paren)`` or None if malformed.
    """
    if start >= len(text) or text[start] != "(":
        return None
    index = start + 1
    while index < len(text) and text[index] in " \t":
        index += 1

    if index < len(text) and text[index] == "<":
        close = index + 1
        while close < len(text) and text[close] != ">":
            if text[close] == "\\":
                close += 1
            close += 1
        if close >= len(text):
            return None
        target = text[index + 1 : close]
        index = close + 1
    else:
        dest_start = index
        depth = 0
        while index < len(text):
            char = text[index]
            if char == "\\":
                index += 2
                continue
            if char == "(":
                depth += 1
            elif char == ")":
                if depth == 0:
                    break
                depth -= 1
            elif char.isspace() and depth == 0:
                break
            index += 1
        if depth != 0:
            return None
        target = text[dest_start:index]

    after_target = index
    while after_target < len(text) and text[after_target] in " \t":
        after_target += 1
    if after_target < len(text) and text[after_target] in "\"'(":
        opener = text[after_target]
        closer = ")" if opener == "(" else opener
        after_target += 1
        while after_target < len(text) and text[after_target] != closer:
            if text[after_target] == "\\":
                after_target += 1
            after_target += 1
        if after_target >= len(text):
            return None
        after_target += 1
        while after_target < len(text) and text[after_target] in " \t":
            after_target += 1

    if after_target >= len(text) or text[after_target] != ")":
        return None
    return target, after_target + 1


def iter_inline_links(line: str, line_no: int) -> list[Link]:
    """Extract Markdown inline links/images from a single code-stripped line."""
    links: list[Link] = []
    index = 0
    while index < len(line):
        char = line[index]
        if char == "\\":
            index += 2
            continue
        if char == "[":
            close = _find_closing_bracket(line, index)
            if close is not None and close + 1 < len(line) and line[close + 1] == "(":
                parsed = _parse_inline_destination(line, close + 1)
                if parsed is not None:
                    target, end = parsed
                    raw = target.strip()
                    if raw:
                        links.append(Link(target=raw, line=line_no))
                    inner = line[index + 1 : close]
                    if "[" in inner:
                        links.extend(iter_inline_links(inner, line_no))
                    index = end
                    continue
        index += 1
    return links


def iter_reference_definitions(line: str, line_no: int) -> list[Link]:
    """Extract a reference link definition target from the start of *line*."""
    match = REFERENCE_DEF_RE.match(line)
    if match is None:
        return []
    rest = match.group(2).strip()
    if not rest:
        return []
    if rest.startswith("<"):
        close = rest.find(">")
        if close == -1:
            return []
        target = rest[1:close]
    else:
        target = rest.split()[0]
    target = target.strip()
    return [Link(target=target, line=line_no)] if target else []


def extract_links(prepared_lines: list[str]) -> list[Link]:
    """Extract all candidate link targets from prepared Markdown lines."""
    links: list[Link] = []
    for line_no, line in enumerate(prepared_lines, start=1):
        if line.strip():
            links.extend(iter_inline_links(line, line_no))
            links.extend(iter_reference_definitions(line, line_no))

    parser = LinkTagParser()
    parser.feed("\n".join(prepared_lines))
    parser.close()
    links.extend(parser.links)
    links.sort(key=lambda link: link.line)
    return links


def is_skipped_target(target: str) -> bool:
    """Return True for external URLs, protocol-relative URLs and pure anchors."""
    if not target or target.startswith("#") or target.startswith("//"):
        return True
    return SCHEME_RE.match(target) is not None


def resolve_target(raw_target: str, md_file: Path, root: Path) -> Path | None:
    """Resolve a relative target to an absolute path, or None if skipped.

    Strips ``#fragment`` and ``?query``, URL-unquotes the path, anchors
    root-relative targets (leading ``/``) at *root* and other targets at
    *md_file*'s directory.
    """
    if is_skipped_target(raw_target):
        return None
    path_part = raw_target.split("#", 1)[0].split("?", 1)[0]
    path_part = unquote(path_part)
    if not path_part:
        return None
    if path_part.startswith("/"):
        base = root
        path_part = path_part.lstrip("/")
    else:
        base = md_file.parent
    return Path(os.path.normpath(os.path.join(str(base), path_part)))


def _display_path(path: Path, root: Path) -> str:
    """Return *path* relative to *root* using forward slashes."""
    return Path(os.path.relpath(str(path), str(root))).as_posix()


def check_file(md_file: Path, root: Path) -> tuple[int, list[BrokenLink]]:
    """Check one Markdown file.

    Returns ``(checked_link_count, broken_links)``.
    """
    text = md_file.read_text(encoding="utf-8")
    links = extract_links(prepare_lines(text))
    md_rel = _display_path(md_file, root)
    checked = 0
    broken: list[BrokenLink] = []
    for link in links:
        resolved = resolve_target(link.target, md_file, root)
        if resolved is None:
            continue
        checked += 1
        if not resolved.is_relative_to(root) or not resolved.exists():
            broken.append(
                BrokenLink(
                    md_path=md_rel,
                    line=link.line,
                    raw_target=link.target,
                    resolved_path=_display_path(resolved, root),
                )
            )
    return checked, broken


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Check relative links in Markdown files."
    )
    parser.add_argument(
        "--root",
        default=".",
        help="repository root to scan for *.md files (default: .)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the link checker and return the process exit code."""
    args = parse_args(argv)
    root = Path(os.path.abspath(args.root))
    if not root.is_dir():
        print(f"error: root is not a directory: {args.root}", file=sys.stderr)
        return 2

    md_files = iter_markdown_files(root)
    total_links = 0
    broken: list[BrokenLink] = []
    for md_file in md_files:
        checked, file_broken = check_file(md_file, root)
        total_links += checked
        broken.extend(file_broken)

    if broken:
        for item in broken:
            print(
                f"{item.md_path}:{item.line}: broken link {item.raw_target} "
                f"(missing {item.resolved_path})",
                file=sys.stderr,
            )
        print(
            f"Checked {len(md_files)} markdown file(s), {total_links} link(s): "
            f"{len(broken)} broken.",
            file=sys.stderr,
        )
        return 1

    print(
        f"Checked {len(md_files)} markdown file(s), {total_links} link(s): "
        "all links OK."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
