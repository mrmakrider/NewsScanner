import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from news_scanner.models import Article, Digest, Story
from news_scanner.strategy import (
    ach_lite, backtest_velocity, base_rates, build_watchlist,
    calibration_summary, leading_signals, load_prediction_log,
    make_predictions, merge_predictions, plain_probability,
    premortem, probability_word, render_strategic_markdown,
    resolve_predictions, revise_predictions, save_prediction_log,
    snapshot_from_digest, snapshot_from_stories, story_scenarios,
    strategic_brief, trend_velocity,
)
from news_scanner.web import render_web
from datetime import datetime, timezone


def edition(day, entities, stories=None):
    return {"date": day, "story_count": len(stories or []),
            "stories": stories or [], "entities": entities,
            "categories": {}, "topics": {}}


def history(n=20, rising="Cabinet"):
    out = []
    base = date(2026, 12, 1)
    for i in range(n):
        ents = {"Amir": 3, rising: 1 if i < n - 3 else 5}
        out.append(edition((base + timedelta(days=i)).isoformat(), ents))
    return out


class TestVelocity(unittest.TestCase):
    def test_rising_and_fading(self):
        hist = history()
        cur = edition("2026-12-21", {"Amir": 3, "Cabinet": 6})
        rows = {r["subject"]: r for r in trend_velocity(hist, cur)}
        self.assertEqual(rows["Cabinet"]["direction"], "rising")
        self.assertGreater(rows["Cabinet"]["ratio"], 1.5)

    def test_smoothed_ratio_not_explosive(self):
        hist = [edition(f"2026-12-{i+1:02d}", {"X": 0}) for i in range(17)]
        hist[-1]["entities"] = {"X": 1}
        cur = edition("2026-12-21", {"X": 2})
        rows = trend_velocity(hist, cur)
        if rows and rows[0]["ratio"] is not None:
            self.assertLess(rows[0]["ratio"], 10)


class TestScenarios(unittest.TestCase):
    def record(self):
        return {"title": "Cabinet approves project", "score": 20,
                "outlet_count": 4, "category": "Government & Politics",
                "entities": ["Cabinet"], "corroboration": 0.8,
                "framing": {"uncertainty": 1, "alarm": 0, "urgency": 1}}

    def test_probabilities_sum_to_one_and_provisional(self):
        block = story_scenarios(self.record(), {})
        self.assertTrue(block["provisional"])
        self.assertAlmostEqual(
            sum(b["probability"] for b in block["scenarios"]), 1.0, places=3)
        for b in block["scenarios"]:
            self.assertTrue(b["trigger"] and b["falsifier"])
        self.assertTrue(block["second_order_effects"])

    def test_ach_runner_up(self):
        block = story_scenarios(self.record(), {})
        ach = ach_lite(self.record(), block)
        self.assertNotEqual(ach["leading"], ach["runner_up"])
        self.assertEqual(len(ach["hypotheses"]), 3)


class TestPredictions(unittest.TestCase):
    def trends(self):
        return [{"subject": "Cabinet", "kind": "entities", "today": 5,
                 "recent_rate": 5.0, "baseline_rate": 1.0, "ratio": 4.0,
                 "direction": "rising"}]

    def test_base_rate_anchor_and_coverage_label(self):
        base = {"overall": 0.4, "rising": 0.6, "samples": 50}
        preds = make_predictions(self.trends(), date(2027, 1, 1), base=base)
        self.assertEqual(preds[0]["prediction_type"], "coverage")
        self.assertEqual(preds[0]["basis"]["base_rate_anchor"], 0.6)
        self.assertIn("coverage", preds[0]["plain_en"])
        self.assertTrue(preds[0]["plain_ar"])
        self.assertTrue(0.3 <= preds[0]["probability"] <= 0.75)

    def test_resolution_and_brier(self):
        pred = make_predictions(self.trends(), date(2027, 1, 1))[0]
        editions = [edition(f"2027-01-{d:02d}", {"Cabinet": 3})
                    for d in range(2, 9)]
        log = resolve_predictions([pred], editions, as_of="2027-01-09")
        self.assertEqual(log[0]["status"], "resolved")
        self.assertEqual(log[0]["outcome"], 1)
        self.assertAlmostEqual(
            log[0]["brier"], (log[0]["probability"] - 1) ** 2, places=3)

    def test_thin_window_stays_open(self):
        pred = make_predictions(self.trends(), date(2027, 1, 1))[0]
        log = resolve_predictions([pred], [edition("2027-01-02", {})],
                                  as_of="2027-01-09")
        self.assertEqual(log[0]["status"], "open")

    def test_revisions_append_not_rewrite(self):
        pred = make_predictions(self.trends(), date(2027, 1, 1))[0]
        original = pred["probability"]
        log = revise_predictions([pred], edition("2027-01-02", {"Cabinet": 4}),
                                 date(2027, 1, 2))
        self.assertEqual(log[0]["probability"], original)
        self.assertEqual(len(log[0]["revisions"]), 1)
        log = revise_predictions(log, edition("2027-01-02", {"Cabinet": 4}),
                                 date(2027, 1, 2))
        self.assertEqual(len(log[0]["revisions"]), 1)  # once per edition

    def test_log_roundtrip_and_merge_dedupe(self):
        pred = make_predictions(self.trends(), date(2027, 1, 1))[0]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "predictions.json"
            save_prediction_log(path, [pred])
            loaded = load_prediction_log(path)
        self.assertEqual(loaded[0]["id"], pred["id"])
        self.assertEqual(len(merge_predictions(loaded, [pred])), 1)


class TestCalibration(unittest.TestCase):
    def test_unproven_verdict_and_skill(self):
        self.assertIn("unproven", calibration_summary([])["verdict"])
        log = [{"status": "resolved", "probability": 0.7, "outcome": 1,
                "brier": 0.09},
               {"status": "resolved", "probability": 0.3, "outcome": 0,
                "brier": 0.09}]
        summary = calibration_summary(log)
        self.assertIsNotNone(summary["brier_skill_vs_base_rate"])
        self.assertTrue(summary["buckets"])


class TestPlainLanguage(unittest.TestCase):
    def test_probability_words_and_lights(self):
        self.assertEqual(probability_word(0.8)["en"], "very likely")
        self.assertEqual(probability_word(0.5)["light"], "🟡")
        self.assertIn("likely", plain_probability(0.65))
        self.assertIn("%", plain_probability(0.65))


class TestBrief(unittest.TestCase):
    def test_full_brief_on_synthetic_history(self):
        hist = history()
        stories = []
        for i in range(6):
            s = Story()
            s.add(Article(source_id="x", source_name="X", lang="en",
                          title=f"Cabinet project update {i}",
                          url=f"https://example.com/{i}"))
            s.score = 20 - i
            s.entities = [{"name": "Cabinet"}]
            s.corroboration = {"score": 0.7, "label": "moderate"}
            stories.append(s)
        cur = snapshot_from_stories(stories, "2026-12-21",
                                    ["Government & Politics"] * 6)
        brief = strategic_brief(cur, hist, today=date(2026, 12, 21))
        self.assertTrue(brief["scenarios"])
        self.assertTrue(brief["scenarios"][0]["takeaway_en"])
        self.assertTrue(brief["scenarios"][0]["takeaway_ar"])
        self.assertTrue(brief["premortem"])
        self.assertIn("coverage prediction", brief["glossary"])
        self.assertTrue(brief["plain_summary_en"])
        self.assertTrue(brief["plain_summary_ar"])
        md = "\n".join(render_strategic_markdown(brief))
        self.assertIn("In short", md)
        self.assertIn("What would make this outlook wrong", md)
        # Web renders strategic section with glossary tooltips.
        digest = Digest(date="2026-12-21",
                        generated_at=datetime(2026, 12, 21, tzinfo=timezone.utc),
                        window_hours=24, stories=stories,
                        analyses=[{} for _ in stories], strategic=brief)
        page = render_web(digest)
        self.assertIn("Strategic outlook", page)
        self.assertIn("<abbr", page)

    def test_base_rates_and_backtest(self):
        br = base_rates(history())
        self.assertGreater(br["samples"], 0)
        bt = backtest_velocity(history())
        self.assertIn("rising_sustain_rate", bt)

    def test_snapshot_from_old_digest(self):
        snap = snapshot_from_digest({
            "date": "2026-12-01",
            "stories": [{"score": 5, "outlet_count": 2, "category": "Sport",
                         "articles": [{"title": "Cabinet meets"}]}]})
        self.assertEqual(snap["story_count"], 1)
        self.assertIsNone(snap["stories"][0]["corroboration"])


if __name__ == "__main__":
    unittest.main()
