"""Optional free AI agent: Gemini / NVIDIA NIM over public headlines only.

One batched call per edition for the major stories: summary, why it
matters, scenarios and a red-team challenge, plain EN+AR. Keys come
only from the environment (GitHub Actions secrets); no key or any
failure returns {} and the edition renders exactly as before.
Stdlib urllib only. Results are cached by content hash and the call
is rate-limited to one per edition (plus one provider fallback).
"""
from __future__ import annotations
import hashlib, html, json, logging, os, re, time, urllib.request, urllib.error
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)
GEMINI_MODEL = os.getenv("NEWSCANNER_AI_GEMINI_MODEL", "gemini-3.5-flash-lite")
NIM_MODEL = os.getenv("NEWSCANNER_AI_NIM_MODEL", "meta/llama-3.3-70b-instruct")
MAX_STORIES = 5
LABEL_EN = "AI-generated, provisional — verify before acting."
LABEL_AR = "من إنشاء الذكاء الاصطناعي، أولي — تحقق قبل التصرف."

def _providers(env=None):
    env = os.environ if env is None else env
    out = []
    if env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY"):
        out.append(("gemini", GEMINI_MODEL, env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")))
    if env.get("NVIDIA_API_KEY"):
        out.append(("nvidia", NIM_MODEL, env["NVIDIA_API_KEY"]))
    return out

def build_prompt(stories) -> str:
    lines = []
    for i, s in enumerate(stories[:MAX_STORIES], 1):
        heads = []
        for a in s.articles[:4]:
            heads.append(f"- [{a.source_name}] {a.title}" + (f" — {a.summary[:240]}" if a.summary else ""))
        lines.append(f"S{i} ({s.outlet_count} outlets)\n" + "\n".join(heads))
    return (
        "You are a strategic news analyst. Use ONLY the public headlines below; "
        "do not invent facts. Plain language, English and Arabic. Return JSON only: "
        '{"stories":[{"id":"S1","summary_en":"","summary_ar":"","why_it_matters_en":"",'
        '"why_it_matters_ar":"","scenarios":[{"name":"base|upside|downside",'
        '"probability_pct":0,"what_happens_en":"","what_happens_ar":"","trigger_en":""}],'
        '"red_team_en":"","red_team_ar":""}]}. '
        "Scenario probabilities per story sum to 100 and are provisional. "
        "Red-team: strongest reason the obvious reading could be wrong.\n\n"
        + "\n\n".join(lines))

def _post(url, payload, headers, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))

def _call(provider, model, key, prompt, post=_post):
    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        data = post(url, {"contents": [{"parts": [{"text": prompt}]}],
                          "generationConfig": {"temperature": 0.25, "responseMimeType": "application/json"}},
                    {"x-goog-api-key": key})
        return data["candidates"][0]["content"]["parts"][0]["text"]
    data = post("https://integrate.api.nvidia.com/v1/chat/completions",
                {"model": model, "temperature": 0.25, "max_tokens": 4000,
                 "messages": [{"role": "user", "content": prompt}]},
                {"Authorization": f"Bearer {key}"})
    return data["choices"][0]["message"]["content"]

def _parse(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start: raise ValueError("no JSON object")
    data = json.loads(text[start:end+1])
    stories = data.get("stories")
    if not isinstance(stories, list) or not stories: raise ValueError("no stories")
    return stories

def analyse(stories, *, env=None, cache_path=None, post=_post, sleep=time.sleep) -> dict[str, Any]:
    env = os.environ if env is None else env
    if env.get("NEWSCANNER_AI_AGENT", "1") == "0" or not stories:
        return {}
    providers = _providers(env)
    if not providers:
        return {}
    majors = sorted(stories, key=lambda s: -s.score)[:MAX_STORIES]
    prompt = build_prompt(majors)
    digest_key = hashlib.sha256(prompt.encode()).hexdigest()
    cache = {}
    if cache_path and Path(cache_path).exists():
        try: cache = json.loads(Path(cache_path).read_text())
        except Exception: cache = {}
    if digest_key in cache:
        return cache[digest_key]
    last = None
    for idx, (provider, model, key) in enumerate(providers):
        if idx: sleep(2.0)  # rate-limit between provider attempts
        try:
            result = {"provider": provider, "model": model, "label_en": LABEL_EN,
                      "label_ar": LABEL_AR, "stories": _parse(_call(provider, model, key, prompt, post)),
                      "titles": [s.primary.title for s in majors]}
            if cache_path:
                cache[digest_key] = result
                Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False))
            return result
        except Exception as exc:  # never sink the edition
            last = exc; log.warning("AI agent %s failed: %s", provider, exc)
    log.warning("AI agent unavailable: %s", last)
    return {}

def render_markdown(ai: dict) -> list[str]:
    if not ai or not ai.get("stories"): return []
    out = ["## 🤖 AI agent analysis (provisional)", "",
           f"_{ai.get('label_en','')} {ai.get('label_ar','')} ({ai.get('provider','')}/{ai.get('model','')})_", ""]
    titles = ai.get("titles") or []
    for i, s in enumerate(ai["stories"]):
        out.append(f"### {titles[i] if i < len(titles) else s.get('id','')}")
        for k in ("summary_en","summary_ar","why_it_matters_en","why_it_matters_ar"):
            if s.get(k): out += [str(s[k]), ""]
        for sc in s.get("scenarios") or []:
            out.append(f"- **{sc.get('name','')} ({sc.get('probability_pct','?')}%)** "
                       f"{sc.get('what_happens_en','')} {sc.get('what_happens_ar','')} "
                       f"Trigger: {sc.get('trigger_en','')}")
        if s.get("red_team_en") or s.get("red_team_ar"):
            out += ["", f"**Red team:** {s.get('red_team_en','')} {s.get('red_team_ar','')}"]
        out.append("")
    return out

def render_html(ai: dict) -> str:
    md = render_markdown(ai)
    if not md: return ""
    body = "".join(f"<p>{html.escape(line)}</p>" for line in md if line and not line.startswith("#"))
    return f'<section class="ai-agent"><h2>🤖 AI agent analysis (provisional)</h2>{body}</section>'
