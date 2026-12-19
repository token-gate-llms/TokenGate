"""Tests for scripts/check_markdown_links.py.

Run directly with ``python3 -m tests.docs.test_markdown_links`` or via pytest.
Uses only the standard library (no torch or pytest import required).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_markdown_links.py"


class MarkdownLinkCheckerTest(unittest.TestCase):
    """End-to-end tests that invoke the checker on temporary repositories."""

    def make_repo(self, files: dict[str, str]) -> Path:
        """Create a temporary repo populated with *rel_path -> content*."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for rel_path, content in files.items():
            path = root / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")
        return root

    def run_checker(self, root: Path) -> subprocess.CompletedProcess[str]:
        """Run the checker script against *root* and capture its output."""
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )

    def assert_passes(self, proc: subprocess.CompletedProcess[str]) -> None:
        """Assert the checker succeeded and reported all links OK."""
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )
        self.assertIn("all links OK", proc.stdout)
        self.assertEqual(proc.stderr, "")

    def assert_fails(
        self, proc: subprocess.CompletedProcess[str], expected_error: str
    ) -> None:
        """Assert the checker failed and reported *expected_error*."""
        self.assertEqual(
            proc.returncode,
            1,
            msg=f"stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )
        self.assertIn(expected_error, proc.stderr)

    def test_valid_relative_links(self) -> None:
        root = self.make_repo(
            {
                "README.md": """
                    # Docs

                    [guide](docs/guide.md)
                    ![logo](assets/logo.png)
                    [ref link][guide]
                    [angle](<docs/guide.md>)
                    [title](docs/guide.md "Guide")
                    [single title](docs/guide.md 'Guide')
                    [paren title](docs/guide.md (Guide))
                    [balanced](docs/guide(1).md)
                    [root](/docs/guide.md)
                    [![logo](assets/logo.png)](docs/guide.md)

                    [guide]: docs/guide.md
                """,
                "docs/guide.md": "# Guide\n",
                "docs/guide(1).md": "# Guide 1\n",
                "assets/logo.png": "not really a png\n",
            }
        )
        proc = self.run_checker(root)
        self.assert_passes(proc)
        self.assertIn("11 link(s)", proc.stdout)

    def test_valid_html_img_src(self) -> None:
        root = self.make_repo(
            {
                "README.md": """
                    # Title

                    <img src="assets/logo.png" width="60%" alt="Logo">
                """,
                "assets/logo.png": "not really a png\n",
            }
        )
        proc = self.run_checker(root)
        self.assert_passes(proc)
        self.assertIn("1 link(s)", proc.stdout)

    def test_valid_html_a_and_source(self) -> None:
        root = self.make_repo(
            {
                "README.md": """
                    <a href="docs/guide.md">Guide</a>
                    <source src="assets/logo.png" type="image/png">
                """,
                "docs/guide.md": "# Guide\n",
                "assets/logo.png": "not really a png\n",
            }
        )
        self.assert_passes(self.run_checker(root))

    def test_broken_markdown_link(self) -> None:
        root = self.make_repo({"README.md": "See [missing](missing.md).\n"})
        proc = self.run_checker(root)
        self.assert_fails(
            proc,
            "README.md:1: broken link missing.md (missing missing.md)",
        )

    def test_broken_markdown_image(self) -> None:
        root = self.make_repo({"README.md": "![diagram](assets/missing.png)\n"})
        proc = self.run_checker(root)
        self.assert_fails(
            proc,
            "README.md:1: broken link assets/missing.png (missing assets/missing.png)",
        )

    def test_broken_html_img(self) -> None:
        root = self.make_repo(
            {"README.md": '<p><img src="images/missing.png" alt="x"></p>\n'}
        )
        proc = self.run_checker(root)
        self.assert_fails(
            proc,
            "README.md:1: broken link images/missing.png (missing images/missing.png)",
        )

    def test_broken_reference_style_link(self) -> None:
        root = self.make_repo(
            {
                "README.md": """
                    # Guide

                    See [the guide][guide].

                    [guide]: missing.md
                """
            }
        )
        proc = self.run_checker(root)
        self.assert_fails(
            proc,
            "README.md:5: broken link missing.md (missing missing.md)",
        )

    def test_strips_fragment_and_query(self) -> None:
        root = self.make_repo(
            {
                "README.md": """
                    [section](docs/guide.md#install)
                    [query](docs/guide.md?plain=1)
                    [both](docs/guide.md?plain=1#install)
                    [unquot ed](docs/my%20guide.md)
                """,
                "docs/guide.md": "# Guide\n",
                "docs/my guide.md": "# Guide\n",
            }
        )
        self.assert_passes(self.run_checker(root))

        with self.subTest("missing target with fragment"):
            broken_root = self.make_repo(
                {"README.md": "[section](missing.md#install)\n"}
            )
            proc = self.run_checker(broken_root)
            self.assert_fails(
                proc,
                "README.md:1: broken link missing.md#install (missing missing.md)",
            )

    def test_ignores_external_and_anchor_targets(self) -> None:
        root = self.make_repo(
            {
                "README.md": """
                    [web](https://example.com/page)
                    [secure](http://example.com)
                    [mail](mailto:team@example.com)
                    [phone](tel:+123456)
                    [data](data:image/png;base64,AAAA)
                    [js](javascript:void(0))
                    [anchor](#quick-start)
                    [protocol relative](//example.com/shared)

                    [ref]: https://example.com/ref
                """
            }
        )
        proc = self.run_checker(root)
        self.assert_passes(proc)
        self.assertIn("0 link(s)", proc.stdout)

    def test_ignores_code_fences_and_inline_code(self) -> None:
        root = self.make_repo(
            {
                "README.md": """
                    # Code examples

                    ```python
                    broken = "[bad](missing-backtick.md)"
                    also = "![bad](missing-image.png)"
                    ```

                    ~~~markdown
                    [bad](missing-tilde.md)
                    ~~~

                    ````markdown
                    ```
                    [bad](missing-four-backtick.md)
                    ```
                    ````

                    Inline `[not a link](missing-inline.md)` and
                    ``[also not](missing-double.md)`` are ignored.
                """
            }
        )
        proc = self.run_checker(root)
        self.assert_passes(proc)
        self.assertIn("0 link(s)", proc.stdout)

    def test_fence_length_respected_and_links_after_fence_checked(self) -> None:
        root = self.make_repo(
            {
                "README.md": """
                    ````markdown
                    ```
                    [ignored](missing-one.md)
                    ```
                    ````

                    [real](missing-two.md)
                """
            }
        )
        proc = self.run_checker(root)
        self.assert_fails(
            proc,
            "README.md:7: broken link missing-two.md (missing missing-two.md)",
        )
        self.assertNotIn("missing-one.md", proc.stderr)

    def test_rejects_paths_escaping_repo_root(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        parent = Path(tmp.name)
        root = parent / "repo"
        (root / "docs").mkdir(parents=True)
        (parent / "outside.md").write_text("# Outside\n", encoding="utf-8")
        (root / "README.md").write_text("[up](../outside.md)\n", encoding="utf-8")
        (root / "docs" / "page.md").write_text(
            "[up](../../outside.md)\n", encoding="utf-8"
        )

        proc = self.run_checker(root)
        self.assert_fails(
            proc,
            "README.md:1: broken link ../outside.md (missing ../outside.md)",
        )
        self.assertIn(
            "docs/page.md:1: broken link ../../outside.md (missing ../outside.md)",
            proc.stderr,
        )

    def test_root_relative_links(self) -> None:
        root = self.make_repo(
            {
                "docs/page.md": """
                    [guide](/docs/guide.md)

                    [broken](/missing.md)
                """,
                "docs/guide.md": "# Guide\n",
            }
        )
        proc = self.run_checker(root)
        self.assert_fails(
            proc,
            "docs/page.md:3: broken link /missing.md (missing missing.md)",
        )
        self.assertNotIn("docs/guide.md", proc.stderr)

    def test_skips_ignored_directories(self) -> None:
        root = self.make_repo(
            {
                "README.md": "# Root\n",
                ".git/bad.md": "[x](missing.md)\n",
                ".venv/bad.md": "[x](missing.md)\n",
                "venv/bad.md": "[x](missing.md)\n",
                "__pycache__/bad.md": "[x](missing.md)\n",
                "build/bad.md": "[x](missing.md)\n",
                "dist/bad.md": "[x](missing.md)\n",
                "node_modules/pkg/bad.md": "[x](missing.md)\n",
            }
        )
        proc = self.run_checker(root)
        self.assert_passes(proc)
        self.assertIn("Checked 1 markdown file(s)", proc.stdout)


if __name__ == "__main__":
    unittest.main()
