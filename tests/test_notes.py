"""Unit tests for the v2 notes logic (no Ollama needed)."""

from __future__ import annotations

from pathlib import Path

from agent_bench.notes import clean_file_notes, merge_notes, order_files, parse_compact_plan
from agent_bench.tools import LocalDocumentStore


def test_parse_compact_plan_reads_short_keys() -> None:
    plan = parse_compact_plan('{"q": ["Why A?", "How B?"], "k": ["a cost", "b risk"]}', topic_title="T", topic_prompt="P")
    assert plan.sub_questions == ["Why A?", "How B?"]
    assert plan.search_queries == ["a cost", "b risk"]
    assert plan.used_fallback is False


def test_parse_compact_plan_accepts_v1_keys_and_fences() -> None:
    raw = '```json\n{"sub_questions": ["Q1"], "search_queries": ["k1"]}\n```'
    plan = parse_compact_plan(raw, topic_title="T", topic_prompt="P")
    assert plan.sub_questions == ["Q1"]
    assert plan.search_queries == ["k1"]


def test_parse_compact_plan_falls_back_on_truncated_json() -> None:
    plan = parse_compact_plan('{"q": ["What are the main trade-offs of', topic_title="Title", topic_prompt="Prompt")
    assert plan.used_fallback is True
    assert plan.sub_questions == ["Prompt"]
    assert plan.search_queries == ["Title"]


def test_clean_file_notes_recites_every_bullet_with_its_own_file() -> None:
    raw = (
        "**Key findings:**\n"
        "- Cool roofs cut peak roof temperature by 20-30 C [cool_roofs.txt]\n"
        "* Albedo of white membranes is 0.7-0.85 ([other_file.txt])\n"
        "2. Glare complaints are rare\n"
        "- ok\n"
    )
    notes = clean_file_notes(raw, "cool_roofs.txt")
    assert notes == [
        "Cool roofs cut peak roof temperature by 20-30 C [cool_roofs.txt]",
        "Albedo of white membranes is 0.7-0.85 [cool_roofs.txt]",
        "Glare complaints are rare [cool_roofs.txt]",
    ]


def test_clean_file_notes_handles_none_truncation_dupes_and_cap() -> None:
    assert clean_file_notes("NONE", "a.txt") == []
    raw = "\n".join(
        ["- Fact one is here [a.txt]", "- fact ONE is here.", "- Fact two is here", "- Fact three is here", "- Half a sent"]
    )
    notes = clean_file_notes(raw, "a.txt", truncated=True, max_notes=2)
    assert notes == ["Fact one is here [a.txt]", "Fact two is here [a.txt]"]


def test_merge_notes_keeps_file_order_and_dedupes_across_files() -> None:
    merged = merge_notes(
        {
            "b.txt": ["Shared fact about cost [b.txt]", "Only in b [b.txt]"],
            "a.txt": ["Shared fact about cost [a.txt]", "Only in a [a.txt]"],
            "c.txt": [],
        },
        ["a.txt", "b.txt", "c.txt"],
    )
    assert merged.splitlines() == [
        "- Shared fact about cost [a.txt]",
        "- Only in a [a.txt]",
        "- Only in b [b.txt]",
    ]
    assert merge_notes({}, ["a.txt"]) == ""


def test_order_files_ranks_matches_first_and_keeps_all_files(tmp_path: Path) -> None:
    (tmp_path / "alpha.txt").write_text("generic text about nothing", encoding="utf-8")
    (tmp_path / "beta.txt").write_text("desalination energy kilowatt hours per cubic meter", encoding="utf-8")
    (tmp_path / "gamma.txt").write_text("other unrelated words here", encoding="utf-8")
    order = order_files(LocalDocumentStore(tmp_path), ["desalination energy"])
    assert order[0] == "beta.txt"
    assert sorted(order) == ["alpha.txt", "beta.txt", "gamma.txt"]
