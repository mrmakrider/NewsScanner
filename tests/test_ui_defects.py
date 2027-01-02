"""UI audit 2027-01-01: six readability defects, locked in as tests."""
from __future__ import annotations

import sys
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from news_scanner.models import Article, Digest, Story  # noqa: E402
from news_scanner.render import _bilingual, dedupe_ref_articles, render_markdown  # noqa: E402
from news_scanner.strategy import (  # noqa: E402
    build_watchlist, is_watchable_subject, make_predictions,
    render_strategic_markdown, scenarios_are_uniform, trend_velocity,
)
from news_scanner.web import render_web  # noqa: E402

NOW = datetime(2027, 1, 1, 8, 0, tzinfo=timezone(timedelta(hours=3)))


def art(source, title, url="https://news.example/1"):
    return Article(source_id=source, source_name=source, lang="ar",
                   title=title, url=url, summary="s", published=NOW, tier=1)


def digest(analysis, articles=None):
    story = Story(key="k", score=1.0,
                  articles=articles or [art("الأنباء", "خبر مهم اليوم")])
    return Digest(date="2027-01-01", generated_at=NOW, window_hours=24,
                  stories=[story], analyses=[analysis], synthesis={},
                  source_health=[],
                  stats={"analysed_stories": 1, "total_articles": 1,
                         "outlets_reporting": 1, "major_stories": 0},
                  llm_provider="none", errors=[])


EXTRACTIVE = {
    "_source": "extractive",
    "summary_en": "نص الملخص نفسه من المصدر.",
    "summary_ar": "نص الملخص نفسه من المصدر.",
    "why_it_matters_en": "Analysed without an AI provider.",
    "why_it_matters_ar": "تم التحليل دون مزود ذكاء اصطناعي.",
    "between_the_lines_en": "Not available — no AI provider.",
    "between_the_lines_ar": "غير متاح — لم يتم إعداد مزود ذكاء اصطناعي.",
    "confidence": "low",
    "confidence_reason": "Extractive mode — no model was used.",
    "watch_next_en": "No predictive watchlist is generated.",
}


class TestDuplicatedSummary(unittest.TestCase):
    def test_bilingual_collapses_identical_fields(self):
        self.assertEqual(_bilingual("Same text.", "Same text."), "Same text.")
        self.assertEqual(_bilingual("نص واحد", "نص واحد"), "نص واحد")
        self.assertIn("\n\n", _bilingual("English.", "عربي."))

    def test_summary_printed_once_on_web_and_markdown(self):
        d = digest(dict(EXTRACTIVE))
        # once visible + once in the data-search attribute
        self.assertEqual(render_web(d).count("<p dir=\"rtl\">نص الملخص نفسه من المصدر.</p>"), 1)
        self.assertEqual(render_markdown(d).count("نص الملخص نفسه من المصدر."), 1)


class TestExtractiveBoilerplate(unittest.TestCase):
    def test_boilerplate_said_once_not_per_story(self):
        d = digest(dict(EXTRACTIVE))
        for page in (render_web(d), render_markdown(d)):
            self.assertIn("Between the lines", page)  # the one note
            self.assertNotIn("Analysed without an AI provider.", page)
            self.assertNotIn("غير متاح — لم يتم إعداد مزود ذكاء اصطناعي.", page)
            self.assertNotIn("No predictive watchlist is generated.", page)


class TestReferences(unittest.TestCase):
    def test_same_outlet_near_duplicate_deduped(self):
        articles = [
            art("الأنباء", "وزير العدل: حرص كويتي دائم على ترسيخ مبادئ القانون الدولي الإنساني", "https://a.example/1"),
            art("الأنباء", "وزير العدل: حرص كويتي دائم على ترسيخ مبادئ القانون الدولي الإنساني ونشر ثقافته", "https://a.example/2"),
            art("الرأي", "السميط: حرص دائم على ترسيخ مبادئ القانون الدولي الإنساني", "https://b.example/1"),
            art("الجريدة", "السميط يترأس اجتماع اللجنة الوطنية للقانون الدولي الإنساني", "https://c.example/1"),
        ]
        kept = dedupe_ref_articles(articles)
        self.assertEqual(len(kept), 3)
        page = render_web(digest(dict(EXTRACTIVE), articles))
        self.assertIn("References (3 articles from 3 outlets)", page)


def trend(subject, direction="rising", today=2, ratio=2.0):
    return {"subject": subject, "kind": "entities", "today": today,
            "recent_rate": 1.0, "baseline_rate": 0.2, "ratio": ratio,
            "direction": direction}


class TestWatchlistJunk(unittest.TestCase):
    def test_generic_and_slogan_subjects_filtered(self):
        for junk in ("PLAY BIG", "Prosecution", "Municipality", "Court"):
            self.assertFalse(is_watchable_subject(junk), junk)
        for real in ("Kuwait Cabinet", "Jahra", "New Year", "GCC"):
            self.assertTrue(is_watchable_subject(real), real)
        trends = [trend("PLAY BIG", "new"), trend("Prosecution", "new"),
                  trend("Municipality"), trend("Jahra")]
        watch = build_watchlist(trends, [], date(2027, 1, 1))
        self.assertEqual([w["subject"] for w in watch], ["Jahra"])
        preds = make_predictions(trends, date(2027, 1, 1))
        self.assertEqual([p["subject"] for p in preds], ["Jahra"])


class TestCoolingTrend(unittest.TestCase):
    def test_rising_with_zero_today_is_cooling(self):
        hist = [{"date": f"2026-12-{i + 1:02d}", "entities": {"Cuba": 0},
                 "categories": {}, "topics": {}, "stories": []}
                for i in range(17)]
        hist[-1]["entities"] = {"Cuba": 3}
        hist[-2]["entities"] = {"Cuba": 2}
        cur = {"date": "2027-01-01", "entities": {"Cuba": 0},
               "categories": {}, "topics": {}, "stories": []}
        rows = {r["subject"]: r for r in trend_velocity(hist, cur)}
        self.assertEqual(rows["Cuba"]["direction"], "cooling")
        self.assertEqual(rows["Cuba"]["today"], 0)


class TestUniformScenarios(unittest.TestCase):
    def brief(self):
        block = {
            "title": "Story A", "horizon_days": 14,
            "takeaway_en": "Most likely base path.",
            "scenarios": [
                {"branch": "base", "probability": 0.52, "trigger": "t"},
                {"branch": "upside", "probability": 0.21, "trigger": "t"},
                {"branch": "downside", "probability": 0.28, "trigger": "t"},
            ],
        }
        other = {**block, "title": "Story B"}
        return {"disclaimer": "d", "scenarios": [block, other],
                "trend_velocity": {"entities": []}, "signals": [],
                "watchlist": [], "glossary": {}, "calibration": {}}

    def test_uniform_detected_and_collapsed_in_markdown(self):
        brief = self.brief()
        self.assertTrue(scenarios_are_uniform(brief["scenarios"]))
        text = "\n".join(render_strategic_markdown(brief))
        self.assertIn("same provisional probabilities", text)
        self.assertEqual(text.count("52%"), 1)
        self.assertIn("Story A", text)
        self.assertIn("Story B", text)


if __name__ == "__main__":
    unittest.main()

class EditorNoteTotalsTest(unittest.TestCase):
    def test_note_distinguishes_total_from_listed(self):
        from news_scanner.analyze import extractive_synthesis
        from news_scanner.models import Article, Story
        s = Story(); s.add(Article(source_id="a", source_name="A", lang="en",
            title="Kuwait story", url="https://example.com/1", summary="x"))
        synth = extractive_synthesis([s], "bilingual", total_stories=232)
        self.assertIn("232 distinct", synth["editor_note_en"])
        self.assertIn("1 listed and analysed", synth["editor_note_en"])
        self.assertIn("232", synth["editor_note_ar"])
