"""Tests for news_scanner.insights and its pipeline integration."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from news_scanner.analyze import extractive_analysis, extractive_synthesis
from news_scanner.dedupe import build_stories, cluster_articles, score_components, score_story
from news_scanner.insights import (
    corroboration,
    edition_topics,
    enrich_stories,
    entity_conflict,
    entity_timeline,
    extract_entities,
    extractive_summary,
    framing_signals,
    headline_conflict,
    idf_weighted_similarity,
    numeric_conflict,
    rank_sentences,
)
from news_scanner.models import Article, Story

BASE = datetime(2027, 1, 1, 6, 0, tzinfo=timezone.utc)


def art(title, source="a", lang="en", tier=2, hours=0, summary="", section="local"):
    return Article(source_id=source, source_name=source.upper(), lang=lang,
                   title=title, url=f"https://example.com/{source}/{abs(hash(title)) % 99999}",
                   section=section, summary=summary, tier=tier,
                   published=BASE + timedelta(hours=hours))


def story(*articles):
    s = Story()
    for a in articles:
        s.add(a)
    return s


class EntityTests(unittest.TestCase):
    def test_arabic_alias_resolves_to_canonical(self):
        names = [e["name"] for e in extract_entities(
            "مجلس الوزراء وافق على مشروع مدينة الحرير في بوبيان")]
        self.assertIn("Kuwait Cabinet", names)
        self.assertIn("Bubiyan", names)

    def test_english_and_arabic_same_entity(self):
        en = {e["name"] for e in extract_entities("The cabinet met on Thursday")}
        ar = {e["name"] for e in extract_entities("اجتمع مجلس الوزراء الخميس")}
        self.assertIn("Kuwait Cabinet", en & ar)

    def test_capitalised_phrase_and_sentence_start_guard(self):
        names = [e["name"] for e in extract_entities(
            "Officials said the Bubiyan Port Authority signed the deal.")]
        self.assertTrue(any("Bubiyan" in n for n in names))
        self.assertNotIn("Officials", names)

    def test_empty_text(self):
        self.assertEqual(extract_entities(""), [])


class TopicTests(unittest.TestCase):
    def test_distinctive_term_outranks_boilerplate(self):
        stories = [
            story(art("Kuwait cabinet approves Bubiyan port tender", "a"),
                  art("Cabinet approves Bubiyan port tender in Kuwait", "b")),
            story(art("Kuwait cabinet discusses school exams", "a"),
                  art("Cabinet discusses school exams in Kuwait", "b")),
            story(art("Kuwait cabinet reviews Bubiyan hospital budget", "a")),
        ]
        terms = [t["term"] for t in edition_topics(stories)]
        self.assertIn("bubiyan", terms)
        topics = {t["term"]: t for t in edition_topics(stories)}
        self.assertEqual(topics["bubiyan"]["stories"], 2)

    def test_idf_weighted_similarity_rewards_rare_tokens(self):
        weights = {"rare": 3.0, "common": 1.0, "other": 1.0}
        rare = idf_weighted_similarity({"rare", "x"}, {"rare", "y"}, weights)
        common = idf_weighted_similarity({"common", "x"}, {"common", "y"}, weights)
        self.assertGreater(rare, common)


class CorroborationTests(unittest.TestCase):
    def test_single_source_label(self):
        result = corroboration(story(art("Cabinet approves tender", "a")))
        self.assertEqual(result["label"], "single-source")
        self.assertEqual(result["outlets"], 1)

    def test_multi_outlet_bilingual_scores_higher(self):
        single = corroboration(story(art("Cabinet approves tender", "a")))
        multi = corroboration(story(
            art("Cabinet approves Bubiyan tender", "a", tier=1, hours=0),
            art("Bubiyan tender approved by cabinet", "b", tier=2, hours=3),
            art("مجلس الوزراء يوافق على مناقصة بوبيان", "c", lang="ar",
                tier=3, hours=6),
        ))
        self.assertGreater(multi["score"], single["score"])
        self.assertEqual(multi["languages"], ["ar", "en"])
        self.assertEqual(multi["time_spread_hours"], 6.0)
        self.assertIn("outlets", multi["components"])
        self.assertTrue(multi["reasons"])

    def test_identical_headlines_reduce_independence(self):
        same = corroboration(story(
            art("Cabinet approves tender", "a"),
            art("Cabinet approves tender", "b")))
        varied = corroboration(story(
            art("Cabinet approves tender", "a"),
            art("Tender wins cabinet approval", "b")))
        self.assertLess(same["components"]["headline_independence"],
                        varied["components"]["headline_independence"])


class FramingTests(unittest.TestCase):
    def test_arabic_alarm_lexicon(self):
        result = framing_signals("أزمة وخطر وذعر في الأسواق، تحذير من انهيار")
        self.assertEqual(result["dominant"], "alarm")
        self.assertGreaterEqual(result["counts"]["alarm"], 4)

    def test_single_hit_is_not_dominant(self):
        result = framing_signals("A warning was issued to motorists")
        self.assertIsNone(result["dominant"])
        self.assertIn("not a sentiment verdict", result["note"])

    def test_english_praise(self):
        result = framing_signals(
            "Praise for the historic achievement and success")
        self.assertEqual(result["dominant"], "praise")


class ConflictTests(unittest.TestCase):
    def test_money_conflict_en_and_ar(self):
        self.assertEqual(numeric_conflict(
            "Cabinet approves KD 2 million tender",
            "Cabinet approves KD 9 million tender")["kind"], "money")
        self.assertIsNotNone(numeric_conflict(
            "مناقصة بقيمة 2 مليون دينار", "مناقصة بقيمة 9 ملايين دينار"))

    def test_percent_and_date_conflicts(self):
        self.assertEqual(numeric_conflict(
            "Oil rises 3% today", "Oil rises 5% today")["kind"], "percent")
        self.assertEqual(numeric_conflict(
            "Registration opens 10 January",
            "Registration opens 20 January")["kind"], "date")

    def test_absence_and_rounding_do_not_veto(self):
        self.assertIsNone(numeric_conflict(
            "Cabinet approves tender", "Cabinet approves KD 9 million tender"))
        self.assertIsNone(numeric_conflict(
            "KD 2.0 million tender approved", "KD 2.1 million tender approved"))
        self.assertIsNone(numeric_conflict(
            "Oil rises 3% today", "Oil up 3 percent today"))

    def test_place_conflict(self):
        conflict = entity_conflict("Fire breaks out in Jahra warehouse",
                                   "Fire breaks out in Farwaniya warehouse")
        self.assertEqual(conflict["kind"], "place")
        self.assertIsNone(entity_conflict(
            "Fire in Jahra and Farwaniya warehouses",
            "Fire breaks out in Jahra warehouse"))

    def test_clustering_veto_keeps_conflicting_stories_apart(self):
        stories = cluster_articles([
            art("Cabinet approves KD 2 million Jahra tender project", "a"),
            art("Cabinet approves KD 9 million Jahra tender project", "b"),
        ])
        self.assertEqual(len(stories), 2)

    def test_clustering_still_merges_agreeing_stories(self):
        stories = cluster_articles([
            art("Cabinet approves KD 2 million Jahra tender project", "a"),
            art("Jahra tender project worth KD 2 million approved by cabinet", "b"),
        ])
        self.assertEqual(len(stories), 1)


class SummaryTests(unittest.TestCase):
    TEXT = ("Kuwait City, Jan 1 (KUNA) -- Officials gathered on Thursday "
            "for a regular meeting of the committee. The cabinet approved "
            "KD 5 million for the Bubiyan port project in Jahra. More "
            "details will be announced later in the day by officials. The "
            "Bubiyan port will create 2000 jobs, the minister said.")

    def test_ranked_summary_prefers_substance_over_boilerplate(self):
        summary = extractive_summary(self.TEXT, title="Cabinet approves Bubiyan port")
        self.assertIn("Bubiyan", summary)
        self.assertIn("2000 jobs", summary)

    def test_rank_sentences_explains_components(self):
        ranked = rank_sentences(self.TEXT, title="Bubiyan port")
        self.assertIn("title_overlap", ranked[0]["components"])
        self.assertGreater(ranked[0]["score"], ranked[-1]["score"])

    def test_arabic_summary(self):
        text = ("عقدت اللجنة اجتماعها اليوم الخميس بحضور ممثلي الجهات المعنية. "
                "وافق مجلس الوزراء على مشروع ميناء بوبيان بقيمة 5 ملايين دينار. "
                "وسيتم الإعلان عن مزيد من التفاصيل لاحقاً خلال اليوم.")
        summary = extractive_summary(text, title="ميناء بوبيان", count=2)
        self.assertIn("بوبيان", summary)


class TimelineTests(unittest.TestCase):
    def test_memory_records(self):
        timeline = entity_timeline([
            {"date": "2026-12-30", "entities": ["Kuwait Cabinet", "Bubiyan"]},
            {"date": "2026-12-31", "entities": ["Kuwait Cabinet"]},
            {"date": "2027-01-01", "entities": ["Kuwait Cabinet", "Bubiyan"]},
        ])
        self.assertEqual(timeline[0]["entity"], "Kuwait Cabinet")
        self.assertEqual(timeline[0]["days"], 3)
        self.assertEqual(timeline[0]["first_seen"], "2026-12-30")

    def test_search_index_records(self):
        timeline = entity_timeline([
            {"date": "2027-01-01", "title": "مجلس الوزراء يجتمع", "summary": ""},
            {"date": "2026-12-31", "title": "Cabinet meets", "summary": ""},
        ])
        names = {row["entity"]: row for row in timeline}
        self.assertEqual(names["Kuwait Cabinet"]["days"], 2)


class IntegrationTests(unittest.TestCase):
    def test_score_components_sum_to_score(self):
        s = story(art("Cabinet approves tender", "a", tier=1),
                  art("Tender approved", "b", tier=2))
        components = score_components(s)
        self.assertAlmostEqual(sum(components.values()), score_story(s), places=6)
        self.assertIn("breadth", components)

    def test_build_stories_enriches(self):
        stories = build_stories([
            art("Cabinet approves Bubiyan port tender", "a", tier=1),
            art("Bubiyan port tender approved by cabinet", "b"),
            art("مجلس الوزراء يوافق على مناقصة ميناء بوبيان", "c", lang="ar"),
        ])
        top = stories[0]
        self.assertTrue(top.score_components)
        self.assertTrue(top.corroboration["label"])
        self.assertTrue(top.entities)
        data = top.to_dict()
        self.assertIn("corroboration", data)
        self.assertIn("score_components", data)

    def test_extractive_analysis_carries_insights(self):
        s = story(art("Cabinet approves Bubiyan port tender", "a",
                      summary=SummaryTests.TEXT))
        enrich_stories([s])
        item = extractive_analysis(s, "en")
        self.assertTrue(all(isinstance(e, str) for e in item["entities"]))
        self.assertIn("corroboration", item)
        self.assertIn("framing", item)
        self.assertIn("Bubiyan", item["summary_en"])

    def test_extractive_synthesis_topics_and_corroboration(self):
        stories = build_stories([
            art("Cabinet approves Bubiyan port tender", "a"),
            art("Bubiyan port tender approved by cabinet", "b"),
            art("School exams begin in Hawalli", "a"),
        ])
        synth = extractive_synthesis(stories, "en")
        self.assertIn("edition_topics", synth)
        self.assertTrue(synth["corroboration_counts"])

    def test_headline_conflict_prefers_numeric(self):
        conflict = headline_conflict(
            "KD 2 million fire station opens in Jahra",
            "KD 9 million fire station opens in Farwaniya")
        self.assertEqual(conflict["kind"], "money")


if __name__ == "__main__":
    unittest.main()
