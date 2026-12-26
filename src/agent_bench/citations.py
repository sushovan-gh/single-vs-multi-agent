"""Citation extraction and validation against the topic's real source files.

Evaluating research summaries honestly requires checking whether inline
citations actually reference real files in the topic directory rather than
hallucinated names or generic placeholders like "[source 1]".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Matches bracketed citations containing one or more .txt filenames, e.g.:
# [grid_storage.txt], [source: grid_storage.txt], [a.txt, b.txt]
_BRACKET_RE = re.compile(r"\[([^\]\n]{1,160})\]")
_TXT_NAME_RE = re.compile(r"([A-Za-z0-9_.-]+\.txt)", re.IGNORECASE)


@dataclass(frozen=True)
class CitationReport:
    """Breakdown of valid vs invalid citations found in a summary."""

    all_cited_files: tuple[str, ...]
    valid_cited_files: tuple[str, ...]
    invalid_cited_files: tuple[str, ...]
    total_citation_mentions: int

    @property
    def distinct_valid_count(self) -> int:
        return len(self.valid_cited_files)

    @property
    def has_invalid_citations(self) -> bool:
        return len(self.invalid_cited_files) > 0


def extract_citations(summary: str, available_files: list[str]) -> CitationReport:
    """Extract .txt citations from bracketed tags and validate against real files.

    Matching is case-insensitive on basename so minor casing slips don't get
    misclassified, while fabricated filenames are explicitly flagged in
    `invalid_cited_files`.
    """
    canonical_by_lower = {name.lower(): name for name in available_files}

    mentions: list[str] = []
    valid_ordered: list[str] = []
    invalid_ordered: list[str] = []
    seen_all: list[str] = []

    for bracket_match in _BRACKET_RE.finditer(summary):
        inner = bracket_match.group(1)
        for file_match in _TXT_NAME_RE.finditer(inner):
            raw_name = file_match.group(1)
            lower = raw_name.lower()
            mentions.append(raw_name)
            if lower in canonical_by_lower:
                canon = canonical_by_lower[lower]
                if canon not in valid_ordered:
                    valid_ordered.append(canon)
                if canon not in seen_all:
                    seen_all.append(canon)
            else:
                if raw_name not in invalid_ordered:
                    invalid_ordered.append(raw_name)
                if raw_name not in seen_all:
                    seen_all.append(raw_name)

    return CitationReport(
        all_cited_files=tuple(seen_all),
        valid_cited_files=tuple(valid_ordered),
        invalid_cited_files=tuple(invalid_ordered),
        total_citation_mentions=len(mentions),
    )
