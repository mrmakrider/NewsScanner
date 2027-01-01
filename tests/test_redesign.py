import json, sys, tempfile, unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from news_scanner.models import Article, Digest, Story
from news_scanner.web import render_web
from news_scanner import http as http_mod
import sync_docs

NOW = datetime(2027,1,1,8,0,tzinfo=timezone(timedelta(hours=3)))
def art(i,name,title):
    return Article(source_id=f"s{i}",source_name=name,lang="ar",title=title,
        url=f"https://news.example/{i}",summary="s",published=NOW-timedelta(hours=i),tier=1)
class TestRedesign(unittest.TestCase):
    def setUp(self):
        stories=[Story(key="a",score=9,articles=[art(0,"الرأي","خبر أول"),art(1,"الأنباء","خبر أول مكرر"),art(2,"الجريدة","ثالث")]),
                 Story(key="b",score=1,articles=[art(3,"الرأي","خبر ثان")])]
        self.page=render_web(Digest(date="2027-01-01",generated_at=NOW,window_hours=24,
            stories=stories,analyses=[{"summary_ar":"ملخص"},{}],synthesis={},
            source_health=[],stats={"analysed_stories":2},llm_provider="x",errors=[]))
    def test_controls_present(self):
        for token in ['id="theme"','id="outlet"','id="major-only"','id="saved-only"','id="sort"',
                      'id="progress"','data-bookmark','data-copy','id="help"','data-outlet-list','data-major="1"']:
            self.assertIn(token,self.page)
    def test_outlet_options_from_data(self):
        self.assertIn('<option value="الرأي">الرأي</option>',self.page)
    def test_search_index(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td); (d/"2027-01-01.json").write_text(json.dumps({"stories":[
                {"category":"Sport","sources":["الرأي"],"outlet_count":1,
                 "articles":[{"title":"عنوان"}],"analysis":{"summary_ar":"ملخص"}}]}),encoding="utf-8")
            idx=sync_docs.build_search_index(d,[{"date":"2027-01-01","href":"digests/2027-01-01.html"}])
            self.assertEqual(idx["count"],1)
            self.assertEqual(idx["stories"][0]["href"],"digests/2027-01-01.html#story-S1")
    def test_search_index_bad_json_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td); (d/"2027-01-01.json").write_text("not json",encoding="utf-8")
            idx=sync_docs.build_search_index(d,[{"date":"2027-01-01","href":"x.html"}])
            self.assertEqual(idx["count"],0)
    def test_http_cache_clear(self):
        http_mod._COND_CACHE["u"]=(b"x","text/html",'"e"',"")
        http_mod.clear_http_cache(); self.assertEqual(http_mod._COND_CACHE,{})
    def test_archive_search_in_index(self):
        html=sync_docs.render_index([{"date":"2027-01-01","weekday_en":"Friday","weekday_ar":"الجمعة",
            "long_en":"01 January 2027","href":"digests/2027-01-01.html","stats":"1 stories"}],"mrmakrider/NewsScanner")
        self.assertIn('id="archive-q"',html); self.assertIn('id="theme"',html)
if __name__=="__main__": unittest.main()
