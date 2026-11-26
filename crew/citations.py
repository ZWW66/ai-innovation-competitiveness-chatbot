"""Check that every markdown link in an answer points to a chunk we actually retrieved."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable
from urllib.parse import urlsplit, urlunsplit

# [text](url) -- text has no "]", url has no ")" or whitespace.
MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")

NO_CITATION_NOTE = "_Citation check: this answer contains no source links._"
REMOVED_NOTE = (
    "_Citation check: removed {n} link(s) that were not among the retrieved sources; "
    "the link text was kept._"
)


def normalize_url(url: str) -> str:
    """Lowercase scheme and domain, drop a trailing slash. Path/query case is kept."""
    parts = urlsplit((url or "").strip())
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, parts.fragment))


@dataclass
class CitationReport:
    text: str
    kept: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)


def validate_citations(answer: str, retrieved_links: Iterable[str]) -> CitationReport:
    allowed = {normalize_url(link) for link in retrieved_links if link}
    report = CitationReport(text=answer)

    def check(match: re.Match) -> str:
        text, url = match.group(1), match.group(2)
        if normalize_url(url) in allowed:
            report.kept.append(url)
            return match.group(0)
        report.removed.append(url)
        return text  # keep the words, drop the unverifiable URL

    cleaned = MARKDOWN_LINK.sub(check, answer)
    if report.removed:
        cleaned = cleaned.rstrip() + "\n\n" + REMOVED_NOTE.format(n=len(report.removed))
    elif not report.kept:
        cleaned = cleaned.rstrip() + "\n\n" + NO_CITATION_NOTE
    report.text = cleaned
    return report
