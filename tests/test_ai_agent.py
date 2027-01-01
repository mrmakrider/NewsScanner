import json, unittest
from news_scanner import ai_agent
from news_scanner.models import Article, Story

def story():
    s = Story(score=10)
    s.add(Article("a","Outlet A","en","Big headline","https://x.example/1",summary="Public summary"))
    s.add(Article("b","Outlet B","ar","عنوان","https://x.example/2"))
    return s

PAYLOAD = {"stories":[{"id":"S1","summary_en":"Sum","summary_ar":"ملخص",
 "why_it_matters_en":"Why","why_it_matters_ar":"أهمية",
 "scenarios":[{"name":"base","probability_pct":60,"what_happens_en":"Base","what_happens_ar":"أساس","trigger_en":"T"}],
 "red_team_en":"Maybe wrong","red_team_ar":"ربما"}]}

class TestAIAgent(unittest.TestCase):
    def test_no_key_fallback(self):
        self.assertEqual(ai_agent.analyse([story()], env={}), {})
    def test_disabled(self):
        self.assertEqual(ai_agent.analyse([story()], env={"GEMINI_API_KEY":"k","NEWSCANNER_AI_AGENT":"0"}), {})
    def test_gemini_mocked(self):
        calls=[]
        def post(url,payload,headers,timeout=60):
            calls.append((url,headers)); assert "k" not in url
            return {"candidates":[{"content":{"parts":[{"text":json.dumps(PAYLOAD)}]}}]}
        r=ai_agent.analyse([story()],env={"GEMINI_API_KEY":"k"},post=post)
        self.assertEqual(r["provider"],"gemini"); self.assertIn("provisional",r["label_en"])
        md="\n".join(ai_agent.render_markdown(r))
        self.assertIn("Red team",md); self.assertIn("60%",md); self.assertIn("ملخص",md)
    def test_nim_fallback_after_gemini_failure(self):
        def post(url,payload,headers,timeout=60):
            if "googleapis" in url: raise RuntimeError("429")
            self.assertIn("integrate.api.nvidia.com",url)
            return {"choices":[{"message":{"content":json.dumps(PAYLOAD)}}]}
        r=ai_agent.analyse([story()],env={"GEMINI_API_KEY":"k","NVIDIA_API_KEY":"n"},post=post,sleep=lambda s:None)
        self.assertEqual(r["provider"],"nvidia")
    def test_all_fail_fallback(self):
        def post(*a,**k): raise RuntimeError("down")
        self.assertEqual(ai_agent.analyse([story()],env={"NVIDIA_API_KEY":"n"},post=post),{})
    def test_cache(self):
        import tempfile,pathlib
        calls=[0]
        def post(url,payload,headers,timeout=60):
            calls[0]+=1
            return {"candidates":[{"content":{"parts":[{"text":json.dumps(PAYLOAD)}]}}]}
        with tempfile.TemporaryDirectory() as d:
            cp=pathlib.Path(d)/"c.json"
            ai_agent.analyse([story()],env={"GEMINI_API_KEY":"k"},post=post,cache_path=cp)
            ai_agent.analyse([story()],env={"GEMINI_API_KEY":"k"},post=post,cache_path=cp)
        self.assertEqual(calls[0],1)
    def test_prompt_public_only(self):
        p=ai_agent.build_prompt([story()])
        self.assertIn("Big headline",p); self.assertIn("do not invent",p)
if __name__=="__main__": unittest.main()
