"""Offline tests for CLI commands using FakeEmbedder."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from conftest import FakeEmbedder, make_pdf

from local_pdf_rag import cli
from local_pdf_rag.store import VectorStore


def test_cli_index_list_query_delete(tmp_path: Path, capsys) -> None:
    pdf_path = make_pdf(
        tmp_path / "mechanics.PDF",
        ["Momentum equals mass times velocity in closed systems."],
    )
    data_dir = str(tmp_path / "store")
    original_init = VectorStore.__init__

    def fake_init(self, data_dir="data", embedder=None):
        original_init(self, data_dir=data_dir, embedder=embedder or FakeEmbedder())

    with patch.object(VectorStore, "__init__", fake_init):
        assert cli.main(["index", str(pdf_path), "--data-dir", data_dir]) == 0
        assert "Indexed mechanics.PDF" in capsys.readouterr().out

        assert cli.main(["list", "--data-dir", data_dir]) == 0
        assert "mechanics.PDF" in capsys.readouterr().out

        assert (
            cli.main(["query", "mass velocity", "--mode", "hybrid", "--data-dir", data_dir]) == 0
        )
        assert "[mechanics.PDF, p. 1]" in capsys.readouterr().out

        assert cli.main(["delete", "mechanics.PDF", "--data-dir", data_dir]) == 0
        assert "Deleted mechanics.PDF" in capsys.readouterr().out


def test_cli_query_with_rerank_flag(tmp_path: Path, capsys) -> None:
    class FakeReranker:
        def score(self, query: str, texts: list[str]) -> list[float]:
            return [1.0 for _ in texts]

    pdf_path = make_pdf(tmp_path / "notes.pdf", ["Force equals mass times acceleration."])
    data_dir = str(tmp_path / "store")
    original_init = VectorStore.__init__

    def fake_init(self, data_dir="data", embedder=None):
        original_init(self, data_dir=data_dir, embedder=embedder or FakeEmbedder())

    with (
        patch.object(VectorStore, "__init__", fake_init),
        patch.object(cli, "CrossEncoderReranker", FakeReranker),
    ):
        assert cli.main(["index", str(pdf_path), "--data-dir", data_dir]) == 0
        assert (
            cli.main(
                ["query", "force", "--rerank", "--data-dir", data_dir]
            )
            == 0
        )
        assert "[notes.pdf, p. 1]" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("command", "expected_status", "message_fragments"),
    [
        (["list"], 0, ("empty", "library")),
        (["query", "momentum"], 0, ("no matching chunks",)),
        (["index", "missing.pdf"], 1, ("not found", "missing.pdf")),
        (["delete", "missing.pdf"], 1, ("not found", "missing.pdf")),
    ],
    ids=["empty-list", "empty-query", "missing-index-input", "missing-delete-source"],
)
def test_cli_on_empty_library(
    tmp_path: Path, monkeypatch, capsys, command, expected_status, message_fragments
) -> None:
    monkeypatch.chdir(tmp_path)
    with patch("local_pdf_rag.store.SentenceTransformerEmbedder", FakeEmbedder):
        status = cli.main([*command, "--data-dir", str(tmp_path / "store")])

    assert status == expected_status
    captured = capsys.readouterr()
    output = captured.out if expected_status == 0 else f"{captured.out}\n{captured.err}"
    for fragment in message_fragments:
        assert fragment in output.lower()
