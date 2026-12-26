"""Unit tests for LocalDocumentStore BM25 search and ResearchToolkit."""

from __future__ import annotations

import json
from pathlib import Path

from agent_bench.tools import LocalDocumentStore, ResearchToolkit


def test_bm25_search_and_read_doc(tmp_path: Path) -> None:
    (tmp_path / "alpha.txt").write_text("Lithium iron phosphate LFP batteries offer 85-90% efficiency.", encoding="utf-8")
    (tmp_path / "beta.txt").write_text("Pumped hydro uses two water reservoirs and reversible turbines.", encoding="utf-8")
    (tmp_path / "gamma.txt").write_text("Iron-air batteries target 100-hour multi-day storage.", encoding="utf-8")

    store = LocalDocumentStore(tmp_path)
    assert store.filenames == ["alpha.txt", "beta.txt", "gamma.txt"]

    hits = store.search_docs("pumped hydro turbines", top_k=3)
    assert hits[0].filename == "beta.txt"
    assert hits[0].score > hits[1].score

    toolkit = ResearchToolkit(store)
    search_out = toolkit.search_docs("iron-air storage")
    assert "gamma.txt" in search_out

    text = toolkit.read_doc("alpha.txt")
    assert "LFP batteries" in text
    assert toolkit.docs_read == ["alpha.txt"]

    missing = toolkit.read_doc("nonexistent.txt")
    assert missing.startswith("ERROR:")
    assert toolkit.docs_read == ["alpha.txt"]

    save_msg = toolkit.write_summary("Final cited summary [alpha.txt].")
    assert "saved" in save_msg.lower()
    assert toolkit.final_summary == "Final cited summary [alpha.txt]."


def test_dataset_integrity() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    topics = json.loads((repo_root / "data" / "topics.json").read_text(encoding="utf-8"))
    assert len(topics) == 15
    for topic in topics:
        src_dir = repo_root / "data" / "sources" / topic["id"]
        store = LocalDocumentStore(src_dir)
        assert len(store.filenames) == 5
        assert set(store.filenames) == set(topic["source_files"])
