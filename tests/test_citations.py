"""Unit tests for inline citation extraction and validation."""

from __future__ import annotations

from agent_bench.citations import extract_citations


def test_extract_valid_and_invalid_citations() -> None:
    available = ["a_one.txt", "b_two.txt", "c_three.txt", "d_four.txt", "e_five.txt"]
    summary = (
        "Claim one [a_one.txt]. Claim two [source: B_TWO.TXT, c_three.txt]. "
        "Repeat [a_one.txt]. Bad citation [made_up.txt]."
    )
    report = extract_citations(summary, available)
    assert report.valid_cited_files == ("a_one.txt", "b_two.txt", "c_three.txt")
    assert report.invalid_cited_files == ("made_up.txt",)
    assert report.distinct_valid_count == 3
    assert report.total_citation_mentions == 5
    assert report.has_invalid_citations is True


def test_no_citations() -> None:
    report = extract_citations("A summary without any bracketed source files.", ["a.txt"])
    assert report.distinct_valid_count == 0
    assert report.has_invalid_citations is False
