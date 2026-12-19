import argparse
import re
import sys
from pathlib import Path
from urllib.parse import unquote

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "build", "dist"}
FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
INLINE_CODE_RE = re.compile(r"(`+).*?\1")
MD_LINK_RE = re.compile(r"\]\((?:<([^>\n]+)>|((?:[^()\s\n]+|\([^()\s\n]*\))+))")
REF_LINK_RE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(?:<([^>\n]+)>|(\S+))")
HTML_ATTR_RE = re.compile(
    r"<(?:a|img|source)\b[^>]*?\b(?:href|src)\s*=\s*[\"']([^\"'\n]+)[\"']",
    re.IGNORECASE,
)
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def iter_markdown_files(root: Path) -> list[Path]:
    files = [
        path
        for path in root.rglob("*.md")
        if not any(part in SKIP_DIRS for part in path.relative_to(root).parts)
    ]
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def extract_targets(text: str) -> list[tuple[int, str]]:
    targets = []
    fence = None
    for lineno, line in enumerate(text.splitlines(), 1):
        if fence is not None:
            if re.match(rf"^\s{{0,3}}{re.escape(fence[0])}{{{len(fence)},}}\s*$", line):
                fence = None
            continue
        m = FENCE_RE.match(line)
        if m:
            fence = m.group(1)
            continue
        cleaned = INLINE_CODE_RE.sub("", line)
        for pattern in (MD_LINK_RE, REF_LINK_RE):
            for match in pattern.finditer(cleaned):
                targets.append((lineno, match.group(1) or match.group(2)))
        for match in HTML_ATTR_RE.finditer(cleaned):
            targets.append((lineno, match.group(1)))
    return targets


def check_repo(root: Path) -> list[str]:
    root = root.resolve()
    errors = []
    for md_file in iter_markdown_files(root):
        rel_md = md_file.relative_to(root).as_posix()
        for lineno, raw_target in extract_targets(md_file.read_text(encoding="utf-8")):
            target = raw_target.strip()
            if not target or target.startswith("#") or SCHEME_RE.match(target):
                continue
            path_part = unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not path_part:
                continue
            candidate = (
                root / path_part.lstrip("/")
                if path_part.startswith("/")
                else md_file.parent / path_part
            ).resolve()
            if not candidate.is_relative_to(root) or not candidate.exists():
                errors.append(f"{rel_md}:{lineno}: broken link '{raw_target}'")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check relative links in Markdown files.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args(argv)
    errors = check_repo(args.root)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
