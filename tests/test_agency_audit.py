"""Agency-agents audit fixes: AppSec, accessibility, data-viz, research.

Specialists applied (msitarzewski/agency-agents): Code Reviewer, AppSec
Engineer, Accessibility Auditor, UX Architect, Data Visualization Engineer,
Research Synthesist. Each test names the finding it locks in.
"""
from __future__ import annotations

import gzip
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from news_scanner.http import FetchError, _decompress, fetch  # noqa: E402
from news_scanner.models import Article, Digest, Story  # noqa: E402
from news_scanner.parse import parse_feed  # noqa: E402
from news_scanner.render import render_html, render_markdown  # noqa: E402
from news_scanner.util import safe_http_url  # noqa: E402
from news_scanner.web import render_web  # noqa: E402

NOW = datetime(2026, 9, 30, 8, 0, tzinfo=timezone(timedelta(hours=3)))


def make_digest(url="https://news.example/a/1", analysis=None):
    art = Article(source_id="s", source_name="KUNA", lang="en",
                  title="Cabinet approves decree", url=url,
                  summary="s", published=NOW, tier=1)
    story = Story(key="k", score=1.0, articles=[art])
    return Digest(date="2026-09-30", generated_at=NOW, window_hours=24,
                  stories=[story], analyses=[analysis or {}], synthesis={},
                  source_health=[],
                  stats={"analysed_stories": 1, "total_articles": 1,
                         "outlets_reporting": 1},
                  llm_provider="gemini", errors=[])


class TestSafeUrl(unittest.TestCase):
    def test_rejects_dangerous_schemes_and_obfuscation(self):
        for bad in ("javascript:alert(1)", "java\tscript:alert(1)",
                    " data:text/html,<script>", "vbscript:x", "file:///etc/passwd",
                    "https://bank.example@evil.example/", "//evil.example/x",
                    "https://", ""):
            self.assertEqual(safe_http_url(bad), "", bad)

    def test_keeps_real_links(self):
        self.assertEqual(safe_http_url("https://kuna.net.kw/a?id=1"),
                         "https://kuna.net.kw/a?id=1")

    def test_feed_javascript_link_is_dropped(self):
        xml = b"""<rss><channel><item><title>Bad link story here</title>
        <link>javascript:alert(1)</link></item>
        <item><title>Good link story here</title>
        <link>https://news.example/good</link></item></channel></rss>"""
        arts = parse_feed(xml, source_id="s", source_name="S", lang="en",
                          section="", tier=1)
        self.assertEqual([a.url for a in arts], ["https://news.example/good"])

    def test_renderers_never_emit_unsafe_href(self):
        d = make_digest(url="javascript:alert(1)")
        for page in (render_web(d), render_html(d), render_markdown(d)):
            self.assertNotIn("javascript:", page)

    def test_fetch_refuses_non_http(self):
        with self.assertRaises(FetchError):
            fetch("file:///etc/passwd")

    def test_gzip_bomb_capped(self):
        bomb = gzip.compress(b"0" * (40 * 1024 * 1024))
        with self.assertRaises(FetchError):
            _decompress(bomb, "gzip")


class TestWebAudit(unittest.TestCase):
    def setUp(self):
        self.page = render_web(make_digest(analysis={
            "summary_en": "Signed.", "between_the_lines_en": "Timing is pressure.",
            "_source": "llm"}))

    def test_between_the_lines_actually_renders(self):  # code-reviewer: dead code
        self.assertIn("Between the lines", self.page)
        self.assertIn("Timing is pressure.", self.page)

    def test_accessibility_landmarks_and_motion(self):  # a11y auditor / UX
        self.assertIn('class="skip-link" href="#stories"', self.page)
        self.assertIn("<main>", self.page)
        self.assertIn(":focus-visible", self.page)
        self.assertIn("prefers-reduced-motion", self.page)
        self.assertIn('for="q">Search stories</label>', self.page)
        self.assertNotIn('for="q" hidden', self.page)

    def test_security_headers(self):  # AppSec
        self.assertIn("Content-Security-Policy", self.page)
        self.assertIn('name="referrer" content="no-referrer"', self.page)

    def test_bars_carry_share_and_text_alternative(self):  # data-viz
        self.assertIn("1 · 100%", self.page)
        self.assertIn('role="img" aria-label="KUNA: 1 articles, 100%', self.page)

    def test_coverage_boundaries_stated(self):  # research synthesist
        self.assertIn("coverage &amp; limits", self.page)
        self.assertIn("1 of 1 stories (100%) rest on a single outlet", self.page)


if __name__ == "__main__":
    unittest.main()
