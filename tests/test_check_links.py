from pathlib import Path

from scripts.check_links import check_repo, main


def test_repo_markdown_links_are_valid():
    root = Path(__file__).resolve().parent.parent
    assert check_repo(root) == []


def test_catches_broken_relative_and_html_links(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "ok.png").write_bytes(b"png")
    (tmp_path / "README.md").write_text(
        "\n".join(
            [
                "[ok](docs/guide.md#section)",
                "[ext](https://example.com/missing.md)",
                "[anchor](#local)",
                "`[inline-code](missing.md)`",
                "```markdown",
                "[fenced](missing.md)",
                "```",
                '<img src="assets/ok.png">',
                '<img src="assets/missing.png">',
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "docs" / "guide.md").write_text(
        "[up](../README.md)\n[broken](../nope.md)\n",
        encoding="utf-8",
    )

    assert check_repo(tmp_path) == [
        "README.md:9: broken link 'assets/missing.png'",
        "docs/guide.md:2: broken link '../nope.md'",
    ]


def test_cli_exit_code_and_output(tmp_path, capsys):
    readme = tmp_path / "README.md"
    readme.write_text("[broken](missing.md)\n", encoding="utf-8")

    assert main(["--root", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert "README.md:1: broken link 'missing.md'" in captured.err

    (tmp_path / "missing.md").write_text("# present\n", encoding="utf-8")
    assert main(["--root", str(tmp_path)]) == 0
