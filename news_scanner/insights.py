"""Deterministic, explainable analysis signals (stdlib only, no paid APIs).

Everything here is a *lexical* signal over text the pipeline already holds:
entity/topic extraction, corroboration, framing lexicon hits, numeric
conflict vetoes, extractive sentence ranking and recurring-entity timelines.
None of it infers motive or truth — each result carries its breakdown so a
reader (or a test) can see exactly why a number came out as it did. That
caution matches ``analyze.extractive_*``: observable coverage only.

Arabic and English are handled together. Alias phrases from
``util.ALIASES`` map Arabic names onto canonical English tokens, so
"مجلس الوزراء" and "the cabinet" resolve to one entity; capitalised
phrases cover English proper nouns the alias table does not know.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Iterable

from .models import Story
from .util import ALIASES, distinctive_tokens, normalize_text, truncate

# --------------------------------------------------------------------------
# Entities / topics
# --------------------------------------------------------------------------

# Canonical display names for alias tokens worth surfacing as entities.
# Generic news verbs in ALIASES (approve, discuss, ...) are deliberately
# absent: they are matching anchors, not actors.
_ENTITY_DISPLAY = {
    "cabinet": "Kuwait Cabinet", "parliament": "Kuwait Parliament",
    "crown prince": "Crown Prince", "prime minister": "Prime Minister",
    "amir": "Amir", "municipality": "Municipality", "court": "Court",
    "prosecution": "Prosecution", "army": "Army",
    "national guard": "National Guard", "civil defense": "Civil Defense",
    "firefighters": "Firefighters", "police": "Police",
    "customs": "Customs", "university": "University", "gcc": "GCC",
    "security council": "UN Security Council",
    "united nations": "United Nations", "arab league": "Arab League",
    "kuwait university": "Kuwait University", "jahra": "Jahra", "ahmadi": "Ahmadi",
    "farwaniya": "Farwaniya", "hawalli": "Hawalli", "salmiya": "Salmiya",
    "mahboula": "Mahboula", "fahaheel": "Fahaheel", "mangaf": "Mangaf",
    "khaitan": "Khaitan", "fintas": "Fintas", "sulaibiya": "Sulaibiya",
    "wafra": "Wafra", "silk city": "Silk City", "bubiyan": "Bubiyan",
    "shaheed park": "Shaheed Park", "zour": "Zour", "shuaiba": "Shuaiba",
    "oil": "Oil", "bourse": "Bourse", "airport": "Airport",
    "britain": "Britain", "us": "United States", "mexico": "Mexico",
    "japan": "Japan", "china": "China", "russia": "Russia",
    "ukraine": "Ukraine", "france": "France", "germany": "Germany",
}

# English surface forms for the same entities (matched case-insensitively
# on word boundaries in the normalised text).
_EN_SURFACES = {
    "cabinet": "cabinet", "parliament": "parliament",
    "crown prince": "crown prince", "prime minister": "prime minister",
    "amir": "amir", "emir": "amir", "municipality": "municipality",
    "national guard": "national guard", "civil defense": "civil defense",
    "firefighters": "firefighters", "police": "police",
    "customs": "customs", "gcc": "gcc",
    "security council": "security council",
    "united nations": "united nations", "arab league": "arab league",
    "kuwait university": "kuwait university", "jahra": "jahra",
    "ahmadi": "ahmadi", "farwaniya": "farwaniya", "hawalli": "hawalli",
    "salmiya": "salmiya", "silk city": "silk city", "bubiyan": "bubiyan",
    "shaheed park": "shaheed park", "opec": "oil", "oil": "oil",
    "bourse": "bourse", "britain": "britain", "mexico": "mexico",
    "japan": "japan", "china": "china", "russia": "russia",
    "ukraine": "ukraine", "france": "france", "germany": "germany",
    "iran": "iran", "iraq": "iraq", "saudi arabia": "saudi arabia",
    "qatar": "qatar", "bahrain": "bahrain", "oman": "oman",
    "yemen": "yemen", "syria": "syria", "lebanon": "lebanon",
    "egypt": "egypt", "turkey": "turkey", "israel": "israel",
    "gaza": "gaza", "hormuz": "hormuz",
}
_ENTITY_DISPLAY.update({
    "iran": "Iran", "iraq": "Iraq", "saudi arabia": "Saudi Arabia",
    "qatar": "Qatar", "bahrain": "Bahrain", "oman": "Oman",
    "yemen": "Yemen", "syria": "Syria", "lebanon": "Lebanon",
    "egypt": "Egypt", "turkey": "Turkey", "israel": "Israel",
    "gaza": "Gaza", "hormuz": "Strait of Hormuz",
})

_ENTITY_DISPLAY.update({
    "mubarak port": "Mubarak Al-Kabeer Port",
    "ministry of public works": "Ministry of Public Works",
    "ministry of education": "Ministry of Education",
    "ministry of justice": "Ministry of Justice",
    "ministry of interior": "Ministry of Interior",
    "ministry of defense": "Ministry of Defense",
    "ministry of health": "Ministry of Health",
    "ministry of finance": "Ministry of Finance",
    "ministry of foreign affairs": "Ministry of Foreign Affairs",
    "ministry of electricity": "Ministry of Electricity & Water",
    "kuwait university": "Kuwait University",
    "public authority manpower": "Public Authority for Manpower",
    "environment authority": "Environment Public Authority",
})
_AR_SURFACES = {
    "ميناء مبارك الكبير": "mubarak port",
    "وزارة الأشغال": "ministry of public works",
    "وزيرة الأشغال": "ministry of public works",
    "وزير الأشغال": "ministry of public works",
    "وزارة التربية": "ministry of education",
    "وزير التربية": "ministry of education",
    "وزارة العدل": "ministry of justice",
    "وزير العدل": "ministry of justice",
    "وزارة الداخلية": "ministry of interior",
    "وزير الداخلية": "ministry of interior",
    "وزارة الدفاع": "ministry of defense",
    "وزير الدفاع": "ministry of defense",
    "وزارة الصحة": "ministry of health",
    "وزير الصحة": "ministry of health",
    "وزارة المالية": "ministry of finance",
    "وزير المالية": "ministry of finance",
    "وزارة الخارجية": "ministry of foreign affairs",
    "وزير الخارجية": "ministry of foreign affairs",
    "وزارة الكهرباء": "ministry of electricity",
    "جامعة الكويت": "kuwait university",
    "الهيئة العامة للقوى العاملة": "public authority manpower",
    "هيئة البيئة": "environment authority",
}

# Arabic alias phrases that resolve to a displayable entity, longest first
# so "مجلس الوزراء" wins over any shorter contained phrase.
_AR_ENTITY_PHRASES = sorted(
    ((phrase, canon) for phrase, canon in ALIASES.items()
     if canon in _ENTITY_DISPLAY),
    key=lambda kv: -len(kv[0]),
)

_CAP_PHRASE = re.compile(
    r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:of|the|al|bin|for)\s+"
    r"(?:[A-Z][a-z]+|[A-Z]{2,})|\s+(?:[A-Z][a-z]+|[A-Z]{2,}))*\b"
)
_CAP_STOP = {
    "the", "a", "an", "kuwait", "today", "yesterday", "tomorrow", "monday",
    "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december", "video",
    "photo", "photos", "breaking", "update", "news",
}


def extract_entities(text: str, *, limit: int = 12) -> list[dict[str, Any]]:
    """Entities mentioned in *text*: [{name, mentions, source}].

    ``source`` is ``alias`` (curated EN/AR vocabulary, resolved to one
    canonical name across languages) or ``capitalised`` (English proper
    noun heuristic). Counts are mentions, not importance.
    """
    if not text:
        return []
    norm = " " + normalize_text(text) + " "
    counts: Counter[str] = Counter()
    source: dict[str, str] = {}
    for phrase, canon in _AR_ENTITY_PHRASES:
        n = norm.count(" " + phrase + " ")
        if n:
            name = _ENTITY_DISPLAY[canon]
            counts[name] += n
            source[name] = "alias"
    for phrase, canon in _AR_SURFACES.items():
        n = norm.count(normalize_text(phrase))
        if n:
            name = _ENTITY_DISPLAY[canon]
            counts[name] += n
            source[name] = "alias"
    for surface, canon in _EN_SURFACES.items():
        n = len(re.findall(r"(?<![a-z0-9])" + re.escape(surface) +
                           r"(?![a-z0-9])", norm))
        if n:
            name = _ENTITY_DISPLAY[canon]
            counts[name] += n
            source[name] = "alias"
    for match in _CAP_PHRASE.finditer(text):
        name = " ".join(match.group(0).split())
        words = name.split()
        # A lone capitalised word at a sentence start is usually grammar,
        # not a name; multi-word phrases and acronyms are kept.
        if len(words) == 1 and not name.isupper():
            before = text[:match.start()].rstrip()
            if not before or before[-1] in ".!?؟\n":
                continue
        if name.lower().startswith("the "):
            name = name[4:]
        if name.lower() in _CAP_STOP or len(name) < 3:
            continue
        # Already resolved via the alias table, or a longer/shorter form
        # of a resolved entity ("Kuwait University" vs "University").
        if any(name.lower() in known.lower() or known.lower() in name.lower()
               for known in counts):
            continue
        counts[name] += 1
        source.setdefault(name, "capitalised")
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    return [{"name": name, "mentions": n, "source": source[name]}
            for name, n in ranked[:limit]]


def _story_text(story: Story) -> str:
    return "\n".join(
        part for art in story.articles
        for part in (art.title, art.summary) if part
    )


_TOPIC_STOP = {
    "الي", "وذلك", "ذلك", "هذا", "هذه", "العام", "العامه", "عام", "dec",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov",
    "said", "says", "kuwait", "kuwaiti", "الكويت", "الكويتي", "اليوم",
    "امس", "غدا", "خلال", "بعد", "قبل", "بين", "حول", "عبر", "ضمن",
    "لدى", "نحو", "وفق", "حسب", "مثل", "غير", "كل", "بعض", "ايضا",
    "الرييس", "رييس", "اعلنت", "اعلن", "الخميس", "الجمعه", "السبت",
    "الاحد", "الاثنين", "الثلاثاء", "الاربعاء", "اطار", "تعزيز",
    "العربيه", "الاميركي", "الامريكي", "جديد", "الجديد", "اول", "الاول",
}


def edition_topics(stories: list[Story], *, limit: int = 15) -> list[dict[str, Any]]:
    """Distinctive terms across the edition, TF-IDF-ish.

    A term in every story (kuwait, minister) is background; a term repeated
    inside a few stories is what today is actually about. Score is
    sum over stories of tf * idf with smoothed idf, so it rewards both
    frequency and distinctiveness.
    """
    # Term frequency = in how many of the story's articles the term
    # appears (tokenisers return sets, so per-article presence is the
    # honest count available).
    docs = []
    for story in stories:
        doc: Counter[str] = Counter()
        for art in story.articles:
            # Titles only: summaries add boilerplate verbs and datelines
            # that drown the actual subjects in TF-IDF.
            doc.update(distinctive_tokens(art.title))
        docs.append(doc)
    n_docs = max(len(docs), 1)
    df: Counter[str] = Counter()
    for doc in docs:
        df.update(doc.keys())
    scores: Counter[str] = Counter()
    mentions: Counter[str] = Counter()
    for doc in docs:
        total = sum(doc.values()) or 1
        for term, count in doc.items():
            if term.isdigit() or len(term) < 3:
                continue
            idf = math.log((n_docs + 1) / (df[term] + 1)) + 1.0
            scores[term] += math.log1p(count) * idf / math.log1p(total)
            mentions[term] += count
    # A topic must recur: one story's private vocabulary and function
    # words that survived tokenisation are not the edition's themes.
    ranked = sorted(
        ((t, sc) for t, sc in scores.items()
         if df[t] >= 2 and mentions[t] >= 2 and t not in _TOPIC_STOP),
        key=lambda kv: (-kv[1], kv[0]))
    return [{"term": term, "score": round(score, 4),
             "stories": df[term], "mentions": mentions[term]}
            for term, score in ranked[:limit]]


def idf_weights(stories: list[Story]) -> dict[str, float]:
    """Smoothed IDF per distinctive title token across the edition."""
    df: Counter[str] = Counter()
    for story in stories:
        toks: set[str] = set()
        for art in story.articles:
            toks |= distinctive_tokens(art.title)
        df.update(toks)
    n = max(len(stories), 1)
    return {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}


def idf_weighted_similarity(a: set[str], b: set[str],
                            weights: dict[str, float]) -> float:
    """Containment where rare shared tokens count more than boilerplate."""
    if not a or not b:
        return 0.0
    shared = sum(weights.get(t, 1.0) for t in a & b)
    smaller = min(sum(weights.get(t, 1.0) for t in a),
                  sum(weights.get(t, 1.0) for t in b))
    return shared / smaller if smaller else 0.0


# --------------------------------------------------------------------------
# Corroboration
# --------------------------------------------------------------------------

def corroboration(story: Story) -> dict[str, Any]:
    """How independently a story is corroborated, with the breakdown.

    Independent outlets matter most; identical headlines across outlets
    (wire copy republished verbatim) count for less than independently
    worded reports, and tier/language diversity and time spread add
    smaller amounts. Score is 0..1; the label is deliberately cautious —
    corroboration of *coverage*, not verification of the claim.
    """
    articles = story.articles
    outlets = {a.source_id or a.source_name for a in articles}
    tiers = {a.tier for a in articles}
    langs = {a.lang for a in articles if a.lang}
    titles = [normalize_text(a.title) for a in articles if a.title]
    distinct_titles = len(set(titles))
    headline_independence = (distinct_titles / len(titles)) if titles else 0.0
    dated = [a.published for a in articles if a.published]
    spread_h = ((max(dated) - min(dated)).total_seconds() / 3600.0
                if len(dated) > 1 else 0.0)

    parts = {
        # 1 outlet -> 0, 2 -> .5, 3 -> .67, 5 -> .8 (diminishing returns)
        "outlets": round(1.0 - 1.0 / max(len(outlets), 1), 4) if outlets else 0.0,
        "tier_diversity": round(min(len(tiers), 3) / 3.0, 4),
        "language_diversity": 1.0 if len(langs) > 1 else 0.0,
        "headline_independence": round(headline_independence, 4),
        # Reports still arriving hours apart suggest follow-up, capped.
        "time_spread": round(min(spread_h, 12.0) / 12.0, 4),
    }
    weights = {"outlets": 0.45, "tier_diversity": 0.15,
               "language_diversity": 0.15, "headline_independence": 0.15,
               "time_spread": 0.10}
    score = round(sum(parts[k] * weights[k] for k in parts), 4)
    if len(outlets) <= 1:
        label = "single-source"
    elif score >= 0.65:
        label = "strong"
    elif score >= 0.45:
        label = "moderate"
    else:
        label = "limited"
    reasons = [
        f"{len(outlets)} independent outlet(s)",
        f"{len(tiers)} tier(s), {len(langs)} language(s)",
        f"{distinct_titles}/{len(titles)} distinct headline(s)",
        f"publication spread {spread_h:.1f}h",
    ]
    return {"score": score, "label": label, "components": parts,
            "weights": weights, "outlets": len(outlets),
            "tiers": sorted(tiers), "languages": sorted(langs),
            "distinct_headlines": distinct_titles,
            "time_spread_hours": round(spread_h, 2), "reasons": reasons}


# --------------------------------------------------------------------------
# Framing / sentiment lexicon (cautious: hits, not verdicts)
# --------------------------------------------------------------------------

_FRAMING: dict[str, dict[str, list[str]]] = {
    "alarm": {"en": ["crisis", "alarm", "panic", "threat", "danger",
                     "collapse", "chaos", "fear", "warning", "emergency"],
              "ar": ["أزمة", "ذعر", "تهديد", "خطر", "انهيار", "فوضى",
                     "خوف", "تحذير", "طوارئ", "كارثة"]},
    "reassurance": {"en": ["stable", "reassure", "calm", "safe", "control",
                           "recovery", "improve", "progress"],
                    "ar": ["استقرار", "طمأنينة", "هدوء", "آمن", "سيطرة",
                           "تعاف", "تحسن", "تقدم"]},
    "blame": {"en": ["blame", "fault", "negligence", "corruption",
                     "scandal", "accuse", "fail"],
              "ar": ["لوم", "إهمال", "فساد", "فضيحة", "اتهم", "فشل",
                     "تقصير"]},
    "praise": {"en": ["praise", "achievement", "success", "honour",
                      "honor", "award", "historic"],
               "ar": ["إشادة", "إنجاز", "نجاح", "تكريم", "جائزة",
                      "تاريخي", "ثناء"]},
    "uncertainty": {"en": ["might", "possibly", "unclear",
                           "uncertain", "reportedly", "alleged"],
                    "ar": ["ربما", "غير واضح", "مزعوم", "يُقال",
                           "احتمال"]},
    "urgency": {"en": ["urgent", "immediately", "deadline", "asap",
                       "swift"],
                "ar": ["عاجل", "فوراً", "فورا", "مهلة", "سريع"]},
}


def framing_signals(text: str) -> dict[str, Any]:
    """Lexicon hits per framing category, EN+AR.

    A hit means the *word* appears — quoted speech, negation and irony
    are invisible to a lexicon — so ``dominant`` is only set with at
    least two hits and a clear margin, and the note says so.
    """
    norm = " " + normalize_text(text) + " "
    counts: dict[str, int] = {}
    matched: dict[str, list[str]] = {}
    for category, langs in _FRAMING.items():
        hits: list[str] = []
        total = 0
        for words in langs.values():
            for word in words:
                needle = normalize_text(word)
                if not needle:
                    continue
                if needle.isascii():
                    n = len(re.findall(r"(?<![a-z0-9])" + re.escape(needle) +
                                       r"(?:e?s|ed|ing)?(?![a-z0-9])", norm))
                else:
                    n = norm.count(needle)
                if n:
                    total += n
                    hits.append(word)
        if total:
            counts[category] = total
            matched[category] = hits
    dominant = None
    if counts:
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if ranked[0][1] >= 2 and (len(ranked) == 1 or
                                  ranked[0][1] > ranked[1][1]):
            dominant = ranked[0][0]
    return {"counts": counts, "matched": matched, "dominant": dominant,
            "note": "lexicon word hits only; not a sentiment verdict on "
                    "the outlet or the event"}


# --------------------------------------------------------------------------
# Numeric / entity conflict vetoes for clustering
# --------------------------------------------------------------------------

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_MULTIPLIERS = {"thousand": 1e3, "million": 1e6, "billion": 1e9,
                "ألف": 1e3, "الف": 1e3, "آلاف": 1e3, "مليون": 1e6, "ملايين": 1e6,
                "مليار": 1e9, "مليارات": 1e9,
                "k": 1e3, "m": 1e6, "bn": 1e9}
_MONEY_WORDS = ("kd", "kwd", "dinar", "dinars", "دينار", "$", "usd",
                "dollar", "dollars", "دولار", "€", "euro", "يورو")
_MONTHS = {name: i + 1 for i, name in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"])}
_MONTHS.update({name[:3]: n for name, n in list(_MONTHS.items())})
_AR_MONTHS = {"يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4,
              "مايو": 5, "يونيو": 6, "يوليو": 7, "أغسطس": 8, "اغسطس": 8,
              "سبتمبر": 9, "أكتوبر": 10, "اكتوبر": 10, "نوفمبر": 11,
              "ديسمبر": 12}


def _typed_figures(title: str) -> dict[str, set[float]]:
    """Figures in a headline, typed by what they measure.

    Only typed figures can veto a merge: a bare "3" might be a toll, a
    date or a jersey number, but "3%" vs "5%" or "KD 2 million" vs
    "KD 9 million" disagree about the same measure.
    """
    text = (title or "").translate(_DIGITS).lower()
    out: dict[str, set[float]] = defaultdict(set)
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(%|percent|per cent|بالمئة|٪)",
                         text):
        out["percent"].add(float(m.group(1).replace(",", "")))
    money_alt = "|".join(re.escape(w) for w in _MONEY_WORDS)
    mult_alt = "|".join(re.escape(w) for w in _MULTIPLIERS)
    # Currency may precede ("KD 2 million") or follow ("2 million dinars").
    for pattern in (
            r"(?:" + money_alt + r")\s*(\d[\d,]*(?:\.\d+)?)\s*(" + mult_alt + r")?",
            r"(\d[\d,]*(?:\.\d+)?)\s*(" + mult_alt + r")?\s*(?:" + money_alt + r")"):
        for m in re.finditer(pattern, text):
            value = float(m.group(1).replace(",", ""))
            if m.group(2):
                value *= _MULTIPLIERS[m.group(2)]
            out["money"].add(value)
    for m in re.finditer(r"\b(\d{1,2})\s+([a-z]{3,9})\b", text):
        if m.group(2) in _MONTHS:
            out["date"].add(_MONTHS[m.group(2)] * 100 + int(m.group(1)))
    for m in re.finditer(r"\b([a-z]{3,9})\s+(\d{1,2})\b", text):
        if m.group(1) in _MONTHS:
            out["date"].add(_MONTHS[m.group(1)] * 100 + int(m.group(2)))
    for m in re.finditer(r"(\d{1,2})\s+(" + "|".join(_AR_MONTHS) + r")", text):
        out["date"].add(_AR_MONTHS[m.group(2)] * 100 + int(m.group(1)))
    return dict(out)


def numeric_conflict(title_a: str, title_b: str) -> dict[str, Any] | None:
    """Explainable veto: same measure, disjoint values in both headlines.

    Returns None when either headline lacks the measure (absence is not
    disagreement) or when values overlap (one may be a rounded update).
    Money must differ by >10% so KD 2.0m vs KD 2.1m rounding still merges.
    """
    fa, fb = _typed_figures(title_a), _typed_figures(title_b)
    for kind in ("percent", "money", "date"):
        va, vb = fa.get(kind), fb.get(kind)
        if not va or not vb or va & vb:
            continue
        if kind == "money" and any(
                abs(x - y) <= 0.10 * max(x, y) for x in va for y in vb):
            continue
        return {"kind": kind, "a": sorted(va), "b": sorted(vb),
                "reason": f"headlines disagree on {kind}: "
                          f"{sorted(va)} vs {sorted(vb)}"}
    return None


_PLACES = {"jahra", "ahmadi", "farwaniya", "hawalli", "salmiya",
           "mahboula", "fahaheel", "mangaf", "khaitan", "fintas",
           "sulaibiya", "wafra", "iran", "iraq", "qatar", "bahrain",
           "oman", "yemen", "syria", "lebanon", "egypt", "turkey",
           "israel", "gaza", "mexico", "japan", "china", "russia",
           "ukraine", "france", "germany", "britain"}


def entity_conflict(title_a: str, title_b: str) -> dict[str, Any] | None:
    """Veto when each headline names a different place and they share none.

    "Fire in Jahra" vs "Fire in Farwaniya" are two incidents however
    similar the wording. Only curated place entities count, and a shared
    place anywhere disables the veto.
    """
    def places(title: str) -> set[str]:
        names = {e["name"].lower() for e in extract_entities(title)}
        toks = distinctive_tokens(title)
        return {p for p in _PLACES if p in names or p in toks}
    pa, pb = places(title_a), places(title_b)
    if pa and pb and not (pa & pb):
        return {"kind": "place", "a": sorted(pa), "b": sorted(pb),
                "reason": f"different places: {sorted(pa)} vs {sorted(pb)}"}
    return None


def headline_conflict(title_a: str, title_b: str) -> dict[str, Any] | None:
    """Numeric conflict first (stronger evidence), then place conflict."""
    return numeric_conflict(title_a, title_b) or entity_conflict(title_a, title_b)


# --------------------------------------------------------------------------
# Extractive sentence ranking
# --------------------------------------------------------------------------

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"[ \t]+", " ", (text or "").strip())
    return [s.strip() for s in _SENTENCE_SPLIT.split(text)
            if len(s.strip()) >= 25]


def rank_sentences(text: str, *, title: str = "") -> list[dict[str, Any]]:
    """Score sentences by position, title overlap, entities and figures.

    News writing front-loads, so position still counts — but a later
    sentence naming the actor and the figure beats a boilerplate opener
    ("Kuwait City, Jan 1 (KUNA) — ...") that first-sentences would keep.
    """
    sentences = split_sentences(text)
    title_toks = distinctive_tokens(title)
    doc_tf: Counter[str] = Counter()
    for sent in sentences:
        doc_tf.update(distinctive_tokens(sent))
    ranked = []
    for i, sent in enumerate(sentences):
        toks = distinctive_tokens(sent)
        parts = {
            "position": round(1.0 / (1.0 + i * 0.6), 4),
            "title_overlap": round(
                len(toks & title_toks) / max(len(title_toks), 1), 4),
            "entities": round(min(len(extract_entities(sent)), 3) / 3.0, 4),
            "figures": 1.0 if re.search(r"\d", sent.translate(_DIGITS)) else 0.0,
            "keyword_density": round(
                sum(doc_tf[t] for t in toks) / max(len(toks), 1) / 3.0, 4)
            if toks else 0.0,
            "length": 1.0 if 60 <= len(sent) <= 320 else 0.4,
        }
        score = (parts["position"] * 1.0 + parts["title_overlap"] * 1.2
                 + parts["entities"] * 0.5 + parts["figures"] * 0.4
                 + min(parts["keyword_density"], 1.0) * 0.5
                 + parts["length"] * 0.3)
        ranked.append({"index": i, "sentence": sent,
                       "score": round(score, 4), "components": parts})
    return sorted(ranked, key=lambda r: (-r["score"], r["index"]))


def extractive_summary(text: str, *, title: str = "", count: int = 3,
                       limit: int = 420) -> str:
    """Top-ranked sentences, restored to reading order, near-dupes dropped."""
    ranked = rank_sentences(text, title=title)
    if not ranked:
        return truncate(re.sub(r"\s+", " ", (text or "").strip()), limit)
    chosen: list[dict[str, Any]] = []
    chosen_toks: list[set[str]] = []
    for row in ranked:
        toks = distinctive_tokens(row["sentence"])
        if any(toks and len(toks & prev) / max(len(toks), 1) > 0.8
               for prev in chosen_toks):
            continue
        chosen.append(row)
        chosen_toks.append(toks)
        if len(chosen) >= count:
            break
    chosen.sort(key=lambda r: r["index"])
    return truncate(" ".join(r["sentence"] for r in chosen), limit)


# --------------------------------------------------------------------------
# Recurring entity timeline
# --------------------------------------------------------------------------

def entity_timeline(records: Iterable[dict[str, Any]], *,
                    limit: int = 20) -> list[dict[str, Any]]:
    """Per-entity appearance timeline from memory or search-index records.

    Accepts memory records (``{date, entities: [...]}``) and search-index
    stories (``{date, title, summary}``, entities extracted here), so the
    same function serves cross-day memory and the published archive.
    """
    days: dict[str, set[str]] = defaultdict(set)
    mentions: Counter[str] = Counter()
    for record in records:
        date = str(record.get("date") or "")
        if not date:
            continue
        names = [str(e).strip() for e in record.get("entities") or []
                 if str(e).strip()]
        if not names and (record.get("title") or record.get("summary")):
            names = [e["name"] for e in extract_entities(
                f"{record.get('title', '')} {record.get('summary', '')}")]
        for name in set(names):
            days[name].add(date)
            mentions[name] += 1
    out = []
    for name, dates in days.items():
        ordered = sorted(dates)
        out.append({"entity": name, "days": len(ordered),
                    "mentions": mentions[name], "first_seen": ordered[0],
                    "last_seen": ordered[-1], "dates": ordered})
    out.sort(key=lambda r: (-r["days"], -r["mentions"], r["entity"].lower()))
    return out[:limit]


# --------------------------------------------------------------------------
# Enrichment entry point
# --------------------------------------------------------------------------

def enrich_stories(stories: list[Story]) -> list[dict[str, Any]]:
    """Attach entities/framing/corroboration to each story in place.

    Returns the edition topics. Safe to call repeatedly; fields are
    recomputed from the articles each time.
    """
    for story in stories:
        text = _story_text(story)
        story.entities = extract_entities(text)
        story.framing = framing_signals(text)
        story.corroboration = corroboration(story)
    return edition_topics(stories)
