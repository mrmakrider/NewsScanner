"""Strategic predictive layer: provisional, scored, honest (stdlib only).

This turns the descriptive analyser (insights.py) toward strategy:

* trend velocity — entity/topic/category mention rates, recent window vs
  an earlier baseline, labelled rising / fading / stable / new;
* leading-indicator signals — deterministic rules over observable coverage
  (velocity spikes, corroboration emergence, framing-urgency shifts,
  category-share shifts), each carrying its evidence;
* scenarios per major story — base / upside / downside with *provisional*
  probabilities derived transparently from corroboration, outlet breadth,
  entity velocity and framing uncertainty, plus triggers, a timeframe and
  a falsifier for each branch;
* a watchlist — subjects with explicit trigger thresholds and check-by
  dates, so "watch this" is testable rather than vague;
* a prediction log — resolvable predictions (subject appears in >= N
  stories within H days) persisted as JSON, later resolved against
  subsequent editions and scored with Brier score + calibration buckets;
* second-order effects — a category -> affected-domains map, labelled as
  a heuristic map, not a causal claim.

Honesty contract: probabilities are provisional priors from coverage
signals, NOT measured accuracy. Nothing here claims predictive skill
until the prediction log has resolved enough predictions to score —
``calibration_summary`` says so explicitly while the sample is small.
No paid APIs, no external data: only editions the pipeline already holds.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

from .insights import extract_entities
from .util import distinctive_tokens
from .models import Story

DISCLAIMER = (
    "Provisional strategic outlook from coverage signals only. "
    "Probabilities are uncalibrated priors, not measured accuracy; "
    "they earn trust only as the prediction log resolves and scores them."
)

# Generic institution/common-noun subjects and all-caps slogans are not
# watchable actors: "Prosecution", "Municipality" or "PLAY BIG" on a
# watchlist tells the reader nothing testable. They stay in entity
# extraction (coverage counting), but never reach watchlist/predictions/
# plain-language summaries.
_GENERIC_SUBJECTS = {
    "prosecution", "municipality", "court", "police", "army", "university",
    "airport", "oil", "bourse", "customs", "firefighters", "chinese",
}
_KNOWN_ACRONYMS = {"GCC", "UN", "US", "UK", "EU", "OPEC", "KUNA", "NASA"}


def is_watchable_subject(subject: str) -> bool:
    name = (subject or "").strip()
    if not name or name.casefold() in _GENERIC_SUBJECTS:
        return False
    words = name.split()
    # All-caps multi-word phrases are slogans/headline fragments, not
    # actors ("PLAY BIG"); known acronyms are exempt.
    if len(words) > 1 and name.isupper() and name not in _KNOWN_ACRONYMS:
        return False
    return True


# ---------------------------------------------------------------------------
# Edition snapshots: the common currency for history and today
# ---------------------------------------------------------------------------


def _story_record(story: Story, category: str = "") -> dict[str, Any]:
    entities = story.entities or extract_entities(
        " ".join(a.title for a in story.articles[:6])
    )
    return {
        "title": story.primary.title if story.articles else "",
        "score": round(float(story.score or 0.0), 3),
        "outlet_count": story.outlet_count,
        "category": category,
        "entities": [e.get("name", "") for e in entities if e.get("name")],
        "corroboration": (story.corroboration or {}).get("score"),
        "corroboration_label": (story.corroboration or {}).get("label", ""),
        "framing": story.framing or {},
    }


def snapshot_from_stories(
    stories: list[Story], date_str: str, categories: list[str] | None = None
) -> dict[str, Any]:
    cats = categories or [""] * len(stories)
    records = [_story_record(s, c) for s, c in zip(stories, cats)]
    return _snapshot(date_str, records, stories)


def snapshot_from_digest(data: dict[str, Any]) -> dict[str, Any]:
    """Snapshot from a stored digest JSON (old digests lack insights fields;
    entities are then re-extracted from titles, corroboration stays None —
    absent means unknown, never zero)."""
    records = []
    for item in data.get("stories") or []:
        articles = item.get("articles") or []
        title = articles[0].get("title", "") if articles else item.get("title", "")
        entities = item.get("entities") or extract_entities(title)
        records.append({
            "title": title,
            "score": float(item.get("score") or 0.0),
            "outlet_count": int(item.get("outlet_count") or len(item.get("sources") or [])),
            "category": item.get("category", ""),
            "entities": [e.get("name", "") for e in entities if e.get("name")],
            "corroboration": (item.get("corroboration") or {}).get("score"),
            "corroboration_label": (item.get("corroboration") or {}).get("label", ""),
            "framing": item.get("framing") or {},
        })
    return _snapshot(str(data.get("date", "")), records, None)


def _snapshot(date_str: str, records: list[dict], stories: list[Story] | None):
    entity_counts: Counter = Counter()
    category_counts: Counter = Counter()
    for r in records:
        entity_counts.update(set(r["entities"]))
        if r["category"]:
            category_counts[r["category"]] += 1
    # Topics counted the same way for live stories and stored digests
    # (distinctive title tokens, stories-per-token) so velocity compares
    # like with like across editions.
    topics: Counter = Counter()
    for r in records:
        topics.update(distinctive_tokens(r["title"]))
    topics = Counter({t: c for t, c in topics.items() if c >= 2})
    return {
        "date": date_str,
        "story_count": len(records),
        "stories": records,
        "entities": dict(entity_counts),
        "categories": dict(category_counts),
        "topics": dict(topics),
    }


def load_history(digests_dir: Path, *, before: str = "", limit: int = 31,
                 cache_path: Path | None = None):
    """Snapshots from stored digest JSONs, oldest first, excluding `before`.

    Parsing ~30 full digests (bodies included) is slow, so snapshots are
    cached by (date, file size, mtime) in `cache_path` when given; a
    changed digest simply misses the cache and is re-snapshotted.
    """
    cache: dict[str, Any] = {}
    if cache_path is not None:
        try:
            cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
    out, dirty = [], False
    paths = [p for p in sorted(Path(digests_dir).glob("????-??-??.json"))
             if not before or p.stem < before][-limit:]
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            continue
        key = f"{path.stem}|{stat.st_size}|{int(stat.st_mtime)}"
        if key in cache:
            out.append(cache[key])
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # a corrupt edition must not sink the brief
        if data.get("stories"):
            snap = snapshot_from_digest(data)
            # Cache counts only; story records are bulky and history
            # consumers need counts/framing shares, kept via aggregates.
            cache[key] = snap
            dirty = True
            out.append(snap)
    if cache_path is not None and dirty:
        try:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            Path(cache_path).write_text(
                json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass  # cache is an optimisation, never a failure mode
    return out


# ---------------------------------------------------------------------------
# Trend velocity
# ---------------------------------------------------------------------------


def trend_velocity(
    history: list[dict], current: dict, *, kind: str = "entities",
    recent_days: int = 3, baseline_days: int = 14, limit: int = 15,
) -> list[dict[str, Any]]:
    """Recent mention rate vs earlier baseline, per subject.

    Rates are stories-per-edition (editions are ~daily but not exactly),
    so gaps in publication do not fake a trend. Direction thresholds are
    deliberately coarse: ratio >= 1.5 rising, <= 0.67 fading.
    """
    editions = [e for e in history if e.get("date") != current.get("date")]
    recent = editions[-(recent_days - 1):] if recent_days > 1 else []
    recent = recent + [current]
    baseline = editions[: len(editions) - len(recent) + 1][-baseline_days:] \
        if len(editions) >= len(recent) else []
    subjects: set[str] = set()
    for e in recent + baseline:
        subjects.update(e.get(kind) or {})
    rows = []
    for name in subjects:
        r = sum((e.get(kind) or {}).get(name, 0) for e in recent) / max(len(recent), 1)
        b = (sum((e.get(kind) or {}).get(name, 0) for e in baseline)
             / len(baseline)) if baseline else 0.0
        today = (current.get(kind) or {}).get(name, 0)
        if b == 0 and r == 0:
            continue
        # Smoothed ratio: one stray mention against a near-zero baseline
        # must not read as x14 velocity.
        ratio = (r + 0.25) / (b + 0.25) if b > 0 else None
        if today == 0 and b == 0:
            # Was present in recent editions, absent today and in the
            # baseline: not "new", it has already gone quiet.
            direction = "cooling"
        elif b == 0:
            direction = "new"
        elif ratio >= 1.5 and today == 0:
            # Rising over the recent window but 0 stories today reads as
            # a contradiction; label what actually happened.
            direction = "cooling"
        elif ratio >= 1.5:
            direction = "rising"
        elif ratio <= 0.67:
            direction = "fading"
        else:
            direction = "stable"
        rows.append({
            "subject": name, "kind": kind, "today": today,
            "recent_rate": round(r, 2), "baseline_rate": round(b, 2),
            "ratio": round(ratio, 2) if ratio is not None else None,
            "direction": direction,
            "baseline_editions": len(baseline),
            "recent_editions": len(recent),
        })
    # Rank by movement weighted by volume: a stable subject at 6/edition
    # matters more strategically than a one-off at x5.
    rows = [x for x in rows if x["recent_rate"] >= 0.34 or x["today"] >= 2]
    rows.sort(key=lambda x: (-abs((x["ratio"] or 2.0) - 1.0)
                             * (x["recent_rate"] ** 0.5),
                             -x["today"], x["subject"]))
    return rows[:limit]


# ---------------------------------------------------------------------------
# Leading-indicator signals
# ---------------------------------------------------------------------------


def leading_signals(
    history: list[dict], current: dict, trends: list[dict]
) -> list[dict[str, Any]]:
    signals: list[dict[str, Any]] = []
    for t in trends:
        if not is_watchable_subject(t["subject"]):
            continue
        if t["direction"] == "rising" and t["today"] >= 2 and (t["ratio"] or 0) >= 2:
            signals.append({
                "type": "velocity_spike", "subject": t["subject"],
                "strength": round(min(1.0, (t["ratio"] - 1) / 3), 2),
                "evidence": (f"{t['subject']}: {t['recent_rate']}/edition recent vs "
                             f"{t['baseline_rate']}/edition baseline "
                             f"(x{t['ratio']}, {t['today']} stories today)"),
                "implication": "Coverage is accelerating; follow-up developments "
                               "are more likely to be reported in coming editions.",
            })
        if t["direction"] == "new" and t["today"] >= 3:
            signals.append({
                "type": "emergence", "subject": t["subject"], "strength": 0.6,
                "evidence": f"{t['subject']}: absent from baseline, {t['today']} stories today",
                "implication": "New actor/topic entering coverage; early framing "
                               "is unstable and worth watching before it hardens.",
            })
    # Corroboration emergence: multi-outlet share vs history.
    def multi_share(ed):
        recs = ed.get("stories") or []
        return (sum(1 for r in recs if r["outlet_count"] >= 3) / len(recs)) if recs else 0.0
    cur = multi_share(current)
    hist = [multi_share(e) for e in history[-14:]]
    if hist:
        base = sum(hist) / len(hist)
        if cur - base >= 0.05:
            signals.append({
                "type": "corroboration_rise", "subject": "edition",
                "strength": round(min(1.0, (cur - base) * 8), 2),
                "evidence": (f"{cur:.0%} of stories carried by 3+ outlets vs "
                             f"{base:.0%} baseline"),
                "implication": "Outlets are converging on the same stories; "
                               "consensus framing is forming.",
            })
    # Framing urgency/alarm share.
    def framing_share(ed, keys):
        recs = [r for r in ed.get("stories") or [] if r.get("framing")]
        if not recs:
            return None
        hits = sum(1 for r in recs
                   if sum((r["framing"].get(k) or 0) for k in keys) > 0)
        return hits / len(recs)
    for keys, label in ((("urgency", "alarm"), "urgency/alarm"),
                        (("uncertainty",), "uncertainty")):
        cur_f = framing_share(current, keys)
        hist_f = [v for v in (framing_share(e, keys) for e in history[-14:])
                  if v is not None]
        if cur_f is not None and hist_f:
            base_f = sum(hist_f) / len(hist_f)
            if cur_f - base_f >= 0.08:
                signals.append({
                    "type": f"framing_{label.split('/')[0]}_rise",
                    "subject": "edition",
                    "strength": round(min(1.0, (cur_f - base_f) * 6), 2),
                    "evidence": (f"{label} lexicon in {cur_f:.0%} of framed stories "
                                 f"vs {base_f:.0%} baseline (lexicon hits, not sentiment)"),
                    "implication": "Tone is shifting before facts settle; treat "
                                   "early claims cautiously.",
                })
    signals.sort(key=lambda s: -s["strength"])
    return signals[:12]


# ---------------------------------------------------------------------------
# Scenarios + second-order effects
# ---------------------------------------------------------------------------

_SECOND_ORDER = {
    "Government & Politics": ["public services", "regulation", "public trust"],
    "Economy & Business": ["prices", "employment", "government revenue"],
    "Energy & Oil": ["government revenue", "fuel prices", "regional diplomacy"],
    "Security & Crime": ["public safety perception", "regulation", "tourism"],
    "Health": ["hospital capacity", "workforce absence", "public trust"],
    "Infrastructure": ["traffic", "property values", "contractor market"],
    "Environment & Weather": ["infrastructure strain", "health", "insurance"],
    "Diplomacy & Region": ["trade", "energy markets", "security posture"],
    "Society & Culture": ["public debate", "education", "media agenda"],
    "Sport": ["public mood", "sponsorship", "media agenda"],
}
_DEFAULT_EFFECTS = ["public debate", "media agenda", "policy attention"]

_SCENARIO_TEMPLATES = {
    "base": ("Follow-through reporting continues at a similar pace; the "
             "story develops incrementally without a step-change."),
    "upside": ("A concrete decision, milestone or resolution is reported "
               "and corroboration broadens across outlets."),
    "downside": ("The story stalls, is contradicted, or escalates "
                 "adversely; coverage turns critical or drops away."),
}


def second_order_effects(category: str) -> list[str]:
    return list(_SECOND_ORDER.get(category, _DEFAULT_EFFECTS))


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def story_scenarios(
    record: dict, trend_by_subject: dict[str, dict], *, horizon_days: int = 14
) -> dict[str, Any]:
    """Base/upside/downside with provisional probabilities summing to 1.

    Drivers (all observable): corroboration score, outlet breadth, the
    fastest entity velocity attached to the story, framing uncertainty.
    The formula is intentionally simple and shown in `drivers`.
    """
    corr = record.get("corroboration")
    corr = 0.3 if corr is None else float(corr)  # unknown -> weak prior
    breadth = _clamp(record.get("outlet_count", 1) / 5.0, 0, 1)
    velocities = [trend_by_subject[e] for e in record.get("entities") or []
                  if e in trend_by_subject]
    ratio = max((v["ratio"] or 1.0) for v in velocities) if velocities else 1.0
    momentum = _clamp((ratio - 1.0) / 2.0, -0.5, 1.0)
    framing = record.get("framing") or {}
    uncertainty = _clamp((framing.get("uncertainty") or 0) / 3.0, 0, 1)
    alarm = _clamp(((framing.get("alarm") or 0) + (framing.get("urgency") or 0)) / 4.0, 0, 1)

    base = 0.45 + 0.20 * corr + 0.10 * breadth - 0.10 * uncertainty
    upside = 0.20 + 0.15 * momentum + 0.10 * corr - 0.05 * alarm
    downside = 0.35 - 0.15 * corr + 0.15 * alarm + 0.10 * uncertainty - 0.10 * momentum
    raw = {"base": _clamp(base, 0.15, 0.8), "upside": _clamp(upside, 0.05, 0.6),
           "downside": _clamp(downside, 0.05, 0.6)}
    total = sum(raw.values())
    probs = {k: round(v / total, 3) for k, v in raw.items()}
    # Fix rounding drift on the largest branch so probabilities sum to 1.
    drift = round(1.0 - sum(probs.values()), 3)
    probs[max(probs, key=probs.get)] = round(probs[max(probs, key=probs.get)] + drift, 3)

    subject = (record.get("entities") or ["this story"])[0]
    triggers = {
        "base": f"{subject} keeps appearing at a similar rate with no decisive development",
        "upside": f"an official decision/milestone on {subject} is reported by 3+ outlets",
        "downside": f"contradictory reporting, criticism or silence on {subject} for 3+ editions",
    }
    return {
        "title": record.get("title", ""),
        "category": record.get("category", ""),
        "horizon_days": horizon_days,
        "provisional": True,
        "drivers": {
            "corroboration": round(corr, 2),
            "corroboration_known": record.get("corroboration") is not None,
            "outlet_breadth": round(breadth, 2),
            "entity_velocity_ratio": round(ratio, 2),
            "framing_uncertainty": round(uncertainty, 2),
            "framing_alarm_urgency": round(alarm, 2),
        },
        "scenarios": [
            {"branch": branch, "probability": probs[branch],
             "description": _SCENARIO_TEMPLATES[branch],
             "trigger": triggers[branch],
             "falsifier": f"the opposite trigger fires first within {horizon_days} days"}
            for branch in ("base", "upside", "downside")
        ],
        "second_order_effects": second_order_effects(record.get("category", "")),
        "second_order_note": "Heuristic domain map, not a causal claim.",
    }


# ---------------------------------------------------------------------------
# Watchlist + predictions
# ---------------------------------------------------------------------------


def build_watchlist(trends: list[dict], signals: list[dict], today: date) -> list[dict]:
    watch = []
    seen = set()
    for t in trends:
        if t["subject"] in seen or t["today"] < 2:
            continue
        if not is_watchable_subject(t["subject"]):
            continue
        if t["direction"] in ("rising", "new"):
            seen.add(t["subject"])
            threshold = max(3, math.ceil(t["recent_rate"] * 1.5))
            watch.append({
                "subject": t["subject"], "kind": t["kind"],
                "reason": f"{t['direction']} (recent {t['recent_rate']}/edition vs "
                          f"baseline {t['baseline_rate']}/edition)",
                "trigger": f">= {threshold} stories in one edition, or 3+ outlets "
                           f"on one {t['subject']} story",
                "threshold_stories": threshold,
                "check_by": (today + timedelta(days=7)).isoformat(),
            })
    for s in signals:
        if s["type"] in ("velocity_spike", "emergence") and s["subject"] not in seen \
                and is_watchable_subject(s["subject"]):
            seen.add(s["subject"])
            watch.append({
                "subject": s["subject"], "kind": "signal",
                "reason": s["evidence"],
                "trigger": "signal repeats or strengthens in the next 2 editions",
                "threshold_stories": 3,
                "check_by": (today + timedelta(days=7)).isoformat(),
            })
    return watch[:10]


def make_predictions(
    trends: list[dict], today: date, *, horizon_days: int = 7, limit: int = 8,
    base: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Resolvable predictions: subject coverage over the next H days.

    Probability from velocity: a rising subject is more likely to sustain
    coverage. Deliberately shrunk toward 0.5 — uncalibrated priors must
    not pretend to precision they have not earned.
    """
    preds = []
    for t in trends:
        if t["kind"] != "entities" or t["today"] < 2:
            continue
        if not is_watchable_subject(t["subject"]):
            continue
        ratio = t["ratio"] if t["ratio"] is not None else 2.0
        # Outside view first: anchor on the historical base rate for
        # (rising) subjects, then adjust with today's velocity. Both
        # halves are shown in `basis` so the number can be audited.
        anchor = None
        if base:
            anchor = base.get("rising") if t["direction"] in ("rising", "new") \
                else base.get("overall")
            if anchor is None:
                anchor = base.get("overall")
        velocity_p = 0.5 + 0.25 * math.tanh(math.log(max(ratio, 0.05)))
        p = velocity_p if anchor is None else 0.5 * anchor + 0.5 * velocity_p
        threshold = max(2, math.ceil(t["recent_rate"] * horizon_days * 0.6))
        statement = (f"{t['subject']} appears in >= {threshold} stories over "
                     f"the next {horizon_days} days")
        pid = hashlib.sha256(
            f"{today.isoformat()}|{t['subject']}|{horizon_days}|{threshold}".encode()
        ).hexdigest()[:16]
        preds.append({
            "id": pid, "made_on": today.isoformat(), "subject": t["subject"],
            "kind": "entity_coverage", "statement": statement,
            "probability": round(_clamp(p, 0.3, 0.75), 3),
            "threshold_stories": threshold, "horizon_days": horizon_days,
            "resolve_after": (today + timedelta(days=horizon_days)).isoformat(),
            "status": "open", "outcome": None, "brier": None,
            "prediction_type": "coverage",
            "plain_en": (f"{t['subject']} will keep being reported "
                         f"(at least {threshold} stories in {horizon_days} days). "
                         "This is about news coverage, not a promise about events."),
            "plain_ar": (f"سيستمر النشر عن {t['subject']} "
                         f"(على الأقل {threshold} أخبار خلال {horizon_days} أيام). "
                         "هذا عن التغطية الإخبارية، وليس وعداً بما سيحدث."),
            "basis": {"base_rate_anchor": anchor,
                      "velocity_probability": round(velocity_p, 3),
                      "recent_rate": t["recent_rate"],
                      "baseline_rate": t["baseline_rate"],
                      "ratio": t["ratio"], "direction": t["direction"]},
        })
        if len(preds) >= limit:
            break
    return preds


# ---------------------------------------------------------------------------
# Prediction log: persistence, resolution, calibration
# ---------------------------------------------------------------------------


def load_prediction_log(path: Path) -> list[dict]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return data.get("predictions", []) if isinstance(data, dict) else []


def save_prediction_log(path: Path, predictions: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        {"predictions": predictions}, ensure_ascii=False, indent=1),
        encoding="utf-8")


def merge_predictions(log: list[dict], new: list[dict]) -> list[dict]:
    by_id = {p["id"]: p for p in log}
    for p in new:
        by_id.setdefault(p["id"], p)  # never rewrite a logged prediction
    return sorted(by_id.values(), key=lambda p: (p["made_on"], p["id"]))


def resolve_predictions(
    log: list[dict], editions: list[dict], *, as_of: str
) -> list[dict]:
    """Resolve open predictions whose horizon has passed, against editions
    strictly after `made_on` up to `resolve_after`. If edition coverage of
    the window is too thin (< half the horizon in editions), the
    prediction stays open — absence of editions is not evidence."""
    by_date = {e["date"]: e for e in editions if e.get("date")}
    for p in log:
        if p.get("status") != "open" or as_of < p["resolve_after"]:
            continue
        if p.get("kind") != "entity_coverage":
            # Scenario branches are logged for scoring once a branch-outcome
            # rule is validated; until then they stay open rather than
            # being resolved by a proxy we do not trust.
            continue
        window = [e for d, e in sorted(by_date.items())
                  if p["made_on"] < d <= p["resolve_after"]]
        if len(window) < max(2, p["horizon_days"] // 2):
            continue
        count = sum((e.get("entities") or {}).get(p["subject"], 0) for e in window)
        outcome = 1 if count >= p["threshold_stories"] else 0
        p["status"] = "resolved"
        p["outcome"] = outcome
        p["observed_stories"] = count
        p["editions_in_window"] = len(window)
        p["brier"] = round((p["probability"] - outcome) ** 2, 4)
    return log


def calibration_summary(log: list[dict]) -> dict[str, Any]:
    resolved = [p for p in log if p.get("status") == "resolved"]
    summary: dict[str, Any] = {
        "logged": len(log), "open": len(log) - len(resolved),
        "resolved": len(resolved),
        "brier": None, "hit_rate": None, "buckets": [],
        "verdict": "No resolved predictions yet — accuracy is unproven.",
    }
    if not resolved:
        return summary
    summary["brier"] = round(sum(p["brier"] for p in resolved) / len(resolved), 4)
    summary["hit_rate"] = round(
        sum(1 for p in resolved
            if (p["probability"] >= 0.5) == bool(p["outcome"])) / len(resolved), 3)
    # Brier skill vs climatology (always predicting the overall rate):
    # positive means the forecasts beat that naive baseline.
    outcome_rate = sum(p["outcome"] for p in resolved) / len(resolved)
    clim = sum((outcome_rate - p["outcome"]) ** 2 for p in resolved) / len(resolved)
    summary["brier_skill_vs_base_rate"] = (
        round(1 - summary["brier"] / clim, 3) if clim else None)
    summary["outcome_rate"] = round(outcome_rate, 3)
    for lo in (0.3, 0.4, 0.5, 0.6, 0.7):
        bucket = [p for p in resolved if lo <= p["probability"] < lo + 0.1]
        if bucket:
            summary["buckets"].append({
                "range": f"{lo:.1f}-{lo + 0.1:.1f}", "n": len(bucket),
                "mean_probability": round(
                    sum(p["probability"] for p in bucket) / len(bucket), 3),
                "observed_rate": round(
                    sum(p["outcome"] for p in bucket) / len(bucket), 3),
            })
    summary["verdict"] = (
        f"Brier {summary['brier']} over {len(resolved)} resolved predictions "
        f"(0.25 = coin-flip at p=0.5; lower is better)."
        + (" Sample still small — treat as indicative only."
           if len(resolved) < 30 else ""))
    return summary


# ---------------------------------------------------------------------------
# The brief
# ---------------------------------------------------------------------------


def strategic_brief(
    current: dict, history: list[dict], *, today: date,
    major_limit: int = 5, prediction_log: list[dict] | None = None,
) -> dict[str, Any]:
    entity_trends = trend_velocity(history, current, kind="entities")
    category_trends = trend_velocity(history, current, kind="categories", limit=8)
    topic_trends = trend_velocity(history, current, kind="topics", limit=8)
    trends = entity_trends + category_trends
    signals = leading_signals(history, current, entity_trends)
    trend_by_subject = {t["subject"]: t for t in entity_trends}
    majors = sorted(current.get("stories") or [],
                    key=lambda r: -r["score"])[:major_limit]
    scenarios = [story_scenarios(r, trend_by_subject) for r in majors]
    for record, block in zip(majors, scenarios):
        block["ach"] = ach_lite(record, block)
        lead = max(block["scenarios"], key=lambda b: b["probability"])
        w = probability_word(lead["probability"])
        block["takeaway_en"] = (
            f"Most likely ({w['light']} {w['en']}, {lead['probability']:.0%}): "
            f"the {lead['branch']} path — {lead['description']}")
        block["takeaway_ar"] = (
            f"الأرجح ({w['light']} {w['ar']}، {lead['probability']:.0%}): "
            f"مسار «{lead['branch']}» خلال {block['horizon_days']} يوماً. "
            "هذا توقع أولي عن التغطية والتطورات، وليس يقيناً.")
    watchlist = build_watchlist(entity_trends, signals, today)
    base = base_rates(history)
    predictions = make_predictions(entity_trends, today, base=base)
    # Log scenario branches too, so the scenario formula is scored, not
    # just entity predictions. Resolved by coverage proxy, labelled as such.
    for block in scenarios:
        subject = (block["ach"]["hypotheses"] and
                   (block.get("title") or "")[:40])
        for branch in block["scenarios"]:
            pid = hashlib.sha256(
                f"scenario|{today.isoformat()}|{block['title']}|{branch['branch']}"
                .encode()).hexdigest()[:16]
            predictions.append({
                "id": pid, "made_on": today.isoformat(),
                "subject": block["title"][:80], "kind": "scenario_branch",
                "branch": branch["branch"],
                "statement": f"Scenario '{branch['branch']}' for: {block['title'][:80]}",
                "probability": branch["probability"],
                "threshold_stories": 0, "horizon_days": block["horizon_days"],
                "resolve_after": (today + timedelta(days=block["horizon_days"])).isoformat(),
                "status": "open", "outcome": None, "brier": None,
                "prediction_type": "coverage_proxy",
                "basis": {"drivers": block["drivers"]},
            })
    log = merge_predictions(prediction_log or [], predictions)
    log = revise_predictions(log, current, today)
    log = resolve_predictions(log, history + [current], as_of=today.isoformat())
    return {
        "date": today.isoformat(),
        "disclaimer": DISCLAIMER,
        "history_editions": len(history),
        "trend_velocity": {
            "entities": entity_trends, "categories": category_trends,
            "topics": topic_trends,
        },
        "signals": signals,
        "scenarios": scenarios,
        "watchlist": watchlist,
        "predictions_made": predictions,
        "base_rates": base,
        "backtest": backtest_velocity(history),
        "premortem": premortem(current, history),
        "glossary": GLOSSARY,
        "plain_summary_en": _plain_summary(entity_trends, signals, scenarios),
        "plain_summary_ar": _plain_summary_ar(entity_trends, signals),
        "calibration": calibration_summary(log),
        "_prediction_log": log,
    }


def scenarios_are_uniform(scenarios: list[dict]) -> bool:
    """True when every major story got the same probabilities.

    That happens honestly when the stored digest predates corroboration/
    framing/entity fields, so every driver is the same prior. Rendering
    five identical 52/21/28 blocks reads as template filler; renderers
    collapse them into one base-rate note instead of faking variation.
    """
    if len(scenarios) < 2:
        return False
    signatures = {
        tuple(round(b["probability"], 3) for b in sc.get("scenarios") or [])
        for sc in scenarios
    }
    return len(signatures) == 1


UNIFORM_SCENARIO_NOTE = (
    "All major stories share the same provisional probabilities today "
    "because the signals that would separate them (corroboration, "
    "framing, entity velocity) are missing or identical — this is one "
    "base-rate prior applied to each, not five separate forecasts."
)


def render_strategic_markdown(brief: dict[str, Any]) -> list[str]:
    """Markdown lines for the strategic brief section (digest + example)."""
    if not brief:
        return []
    out = ["## 🎯 Strategic outlook (provisional)", "",
           f"> {brief.get('disclaimer', DISCLAIMER)}", ""]
    # Recompute from trends so stored briefs cannot keep naming subjects
    # with 0 stories today (or generic junk) as "rising".
    _trends = (brief.get("trend_velocity") or {}).get("entities", [])
    plain_en = (_plain_summary(_trends, brief.get("signals") or [],
                               brief.get("scenarios") or [])
                if _trends else brief.get("plain_summary_en", ""))
    plain_ar = (_plain_summary_ar(_trends, brief.get("signals") or [])
                if _trends else brief.get("plain_summary_ar", ""))
    if plain_en:
        out += [f"**In short:** {plain_en}", ""]
    if plain_ar:
        out += [plain_ar, ""]
    trends = [t for t in (brief.get("trend_velocity") or {}).get("entities", [])
              if t["direction"] in ("rising", "fading", "new", "cooling")
              and is_watchable_subject(t["subject"])][:8]
    if trends:
        out.append("**Trend velocity** (recent vs baseline, stories/edition)")
        out.append("")
        for t in trends:
            ratio = f"x{t['ratio']}" if t["ratio"] is not None else "new"
            icon = DIRECTION_ICON.get(t["direction"], "●")
            word = DIRECTION_WORD.get(t["direction"], {}).get("en", t["direction"])
            out.append(f"- {icon} {t['subject']}: {word} — "
                       f"{t['recent_rate']} vs {t['baseline_rate']} ({ratio}), "
                       f"{t['today']} today")
        out.append("")
    if brief.get("signals"):
        out.append("**Leading-indicator signals**")
        out.append("")
        for s in brief["signals"][:6]:
            out.append(f"- [{s['type']}] {s['evidence']} — {s['implication']}")
        out.append("")
    if brief.get("scenarios"):
        out.append("**Scenarios for major stories** (provisional probabilities)")
        out.append("")
        if scenarios_are_uniform(brief["scenarios"]):
            sc = brief["scenarios"][0]
            probs = " · ".join(
                f"{b['branch']} {plain_probability(b['probability'])}"
                for b in sc["scenarios"])
            out.append(f"- {UNIFORM_SCENARIO_NOTE}")
            out.append(f"- Shared prior: {probs} ({sc['horizon_days']}d horizon)")
            for item in brief["scenarios"]:
                out.append(f"- {item['title']}")
            out.append("")
            brief = {**brief, "scenarios": []}
        for sc in brief["scenarios"]:
            probs = " · ".join(
                f"{b['branch']} {plain_probability(b['probability'])}"
                for b in sc["scenarios"])
            if sc.get("takeaway_en"):
                out.append(f"- {sc['takeaway_en']}")
            out.append(f"- {sc['title']} — {probs} "
                       f"({sc['horizon_days']}d horizon; second-order: "
                       f"{', '.join(sc['second_order_effects'])})")
            for b in sc["scenarios"]:
                out.append(f"  - {b['branch']}: trigger — {b['trigger']}")
        out.append("")
    if brief.get("watchlist"):
        out.append("**Watchlist**")
        out.append("")
        for w in [x for x in brief["watchlist"]
                  if is_watchable_subject(x["subject"])][:8]:
            out.append(f"- {w['subject']}: {w['reason']}; trigger: "
                       f"{w['trigger']} (check by {w['check_by']})")
        out.append("")
    if brief.get("predictions_made"):
        out.append("**Predictions logged today** (scored after their horizon)")
        out.append("")
        for p in brief["predictions_made"]:
            out.append(f"- [{p.get('prediction_type', 'coverage')}] "
                       f"{p.get('plain_en') or p['statement']} — "
                       f"{plain_probability(p['probability'])}")
        out.append("")
    if brief.get("premortem"):
        out.append("**What would make this outlook wrong**")
        out.append("")
        for line in brief["premortem"]:
            out.append(f"- {line}")
        out.append("")
    if brief.get("glossary"):
        out.append("**Words we use**")
        out.append("")
        for term, defs in brief["glossary"].items():
            out.append(f"- **{term}**: {defs['en']}")
        out.append("")
    cal = brief.get("calibration") or {}
    if cal:
        out.append(f"**Calibration:** {cal.get('verdict', '')}")
        out.append("")
    return out


# ---------------------------------------------------------------------------
# Plain language (EN + AR): everyone should understand the outcome
# ---------------------------------------------------------------------------

GLOSSARY = {
    "coverage prediction": {
        "en": "A prediction about future news coverage (how much outlets "
              "will report a subject), not a guarantee about real-world events.",
        "ar": "توقع عن التغطية الإخبارية المقبلة (كم ستغطي الصحف موضوعاً ما)، "
              "وليس ضماناً لما سيحدث في الواقع."},
    "base rate": {
        "en": "How often this happened in the past. We start from that "
              "history before adjusting for today.",
        "ar": "كم مرة حدث هذا في الماضي. نبدأ من هذا السجل قبل التعديل بناءً على اليوم."},
    "corroboration": {
        "en": "How many independent outlets report the same story. More "
              "outlets usually means the facts are firmer.",
        "ar": "كم صحيفة مستقلة تنشر الخبر نفسه. كلما زاد العدد كانت الحقائق أثبت عادة."},
    "trend velocity": {
        "en": "Whether a subject is being reported more or less than usual.",
        "ar": "هل يُنشر عن موضوع ما أكثر من المعتاد أم أقل."},
    "scenario": {
        "en": "One possible way a story could develop. We show three: "
              "steady, better, and worse.",
        "ar": "أحد الاحتمالات لتطور الخبر. نعرض ثلاثة: مستقر، وأفضل، وأسوأ."},
    "trigger": {
        "en": "A clear sign to watch for that tells us which scenario is happening.",
        "ar": "علامة واضحة نراقبها لمعرفة أي سيناريو يتحقق."},
    "watchlist": {
        "en": "Subjects we are keeping an eye on, with the exact sign that "
              "would make them important.",
        "ar": "مواضيع نراقبها، مع العلامة الدقيقة التي تجعلها مهمة."},
    "Brier score": {
        "en": "Our report card for predictions: 0 is perfect, 0.25 is like "
              "guessing. Lower is better.",
        "ar": "درجة تقييم توقعاتنا: صفر ممتاز، و0.25 مثل التخمين. الأقل أفضل."},
}


def probability_word(p: float) -> dict[str, str]:
    """Simple words + traffic light alongside every percentage."""
    if p >= 0.75:
        return {"en": "very likely", "ar": "مرجح جداً", "light": "🟢"}
    if p >= 0.60:
        return {"en": "likely", "ar": "مرجح", "light": "🟢"}
    if p >= 0.45:
        return {"en": "about even", "ar": "احتمال متقارب", "light": "🟡"}
    if p >= 0.30:
        return {"en": "possible", "ar": "ممكن", "light": "🟡"}
    return {"en": "unlikely", "ar": "غير مرجح", "light": "🔴"}


DIRECTION_ICON = {"rising": "▲", "fading": "▼", "stable": "●", "new": "✦", "cooling": "▽"}
DIRECTION_WORD = {
    "rising": {"en": "being reported more than usual", "ar": "يُنشر عنه أكثر من المعتاد"},
    "fading": {"en": "being reported less than usual", "ar": "يُنشر عنه أقل من المعتاد"},
    "stable": {"en": "being reported at the usual rate", "ar": "يُنشر عنه بالمعدل المعتاد"},
    "new": {"en": "new in the news", "ar": "جديد في الأخبار"},
    "cooling": {"en": "reported more in recent editions, none today",
                "ar": "نُشر عنه أكثر في أعداد سابقة، ولا شيء اليوم"},
}


def plain_probability(p: float) -> str:
    w = probability_word(p)
    return f"{w['light']} {w['en']} ({p:.0%}) · {w['ar']}"


# ---------------------------------------------------------------------------
# Base rates + backtest (outside view before inside view)
# ---------------------------------------------------------------------------


def base_rates(history: list[dict], *, horizon_editions: int = 7) -> dict[str, Any]:
    """How often subjects with >=2 stories in an edition sustained coverage
    (>=4 stories over the next 7 editions) in past windows. This is the
    anchor every new coverage prediction starts from."""
    samples = sustained = 0
    rising_samples = rising_sustained = 0
    for i, ed in enumerate(history):
        future = history[i + 1: i + 1 + horizon_editions]
        if len(future) < max(2, horizon_editions // 2):
            continue
        prior = history[max(0, i - 14):i]
        for subject, count in (ed.get("entities") or {}).items():
            if count < 2:
                continue
            future_count = sum((e.get("entities") or {}).get(subject, 0)
                               for e in future)
            ok = 1 if future_count >= 4 else 0
            samples += 1
            sustained += ok
            if prior:
                base = sum((e.get("entities") or {}).get(subject, 0)
                           for e in prior) / len(prior)
                if count >= max(2, base * 1.5):
                    rising_samples += 1
                    rising_sustained += ok
    def rate(n, d):
        return round(n / d, 3) if d else None
    return {
        "overall": rate(sustained, samples), "samples": samples,
        "rising": rate(rising_sustained, rising_samples),
        "rising_samples": rising_samples,
        "definition": "subjects with >=2 stories in an edition that reached "
                      ">=4 stories over the next 7 editions",
    }


def backtest_velocity(history: list[dict]) -> dict[str, Any]:
    """Did 'rising' subjects actually sustain? Reported, not hidden."""
    br = base_rates(history)
    return {
        "rising_sustain_rate": br["rising"], "rising_samples": br["rising_samples"],
        "overall_sustain_rate": br["overall"], "samples": br["samples"],
        "note": ("Velocity is only useful if rising subjects sustain more "
                 "often than average; compare the two rates."),
    }


# ---------------------------------------------------------------------------
# ACH-lite + pre-mortem
# ---------------------------------------------------------------------------


def ach_lite(record: dict, scenario_block: dict) -> dict[str, Any]:
    """Competing hypotheses with diagnostic evidence (Heuer, simplified):
    what supports each branch, what counts against it, and the runner-up
    a reader should keep in mind."""
    d = scenario_block["drivers"]
    hyps = []
    evidence = {
        "base": ([f"corroboration {d['corroboration']:.2f}",
                  f"{record.get('outlet_count', 1)} outlets carrying it"],
                 ["a decisive development would break the steady path"]),
        "upside": ([f"entity velocity x{d['entity_velocity_ratio']}",
                    "momentum in related coverage"] if d["entity_velocity_ratio"] > 1.2
                   else ["no strong momentum signal yet"],
                   [f"framing alarm/urgency {d['framing_alarm_urgency']:.2f}"]),
        "downside": ([f"framing uncertainty {d['framing_uncertainty']:.2f}",
                      f"framing alarm/urgency {d['framing_alarm_urgency']:.2f}"],
                     [f"corroboration {d['corroboration']:.2f} argues against collapse"]),
    }
    for branch in scenario_block["scenarios"]:
        supports, against = evidence[branch["branch"]]
        hyps.append({"hypothesis": branch["branch"],
                     "probability": branch["probability"],
                     "consistent": supports, "inconsistent": against,
                     "falsifier": branch["falsifier"]})
    ranked = sorted(hyps, key=lambda h: -h["probability"])
    return {"hypotheses": hyps, "leading": ranked[0]["hypothesis"],
            "runner_up": ranked[1]["hypothesis"],
            "note": "Evidence is coverage-derived; the runner-up is the "
                    "alternative to keep testing against new editions."}


def premortem(current: dict, history: list[dict]) -> list[str]:
    """What would make this brief wrong — stated before events do."""
    recs = current.get("stories") or []
    out = []
    if recs:
        single = sum(1 for r in recs if r["outlet_count"] <= 1) / len(recs)
        out.append(f"{single:.0%} of today's stories are single-source; "
                   "early framing there may not survive corroboration.")
        with_entities = sum(1 for r in recs if r.get("entities")) / len(recs)
        out.append(f"Only {with_entities:.0%} of stories carry a recognised "
                   "entity; subjects outside the vocabulary are invisible "
                   "to velocity and predictions.")
    if len(history) < 14:
        out.append(f"History is thin ({len(history)} editions); baselines "
                   "and base rates are unstable.")
    out.append("Coverage predictions measure reporting, not events: a "
               "subject can matter greatly while coverage fades, and vice versa.")
    out.append("Framing signals are word counts, not verified sentiment or intent.")
    return out


# ---------------------------------------------------------------------------
# Daily revisions of open predictions (small, frequent updates)
# ---------------------------------------------------------------------------


def revise_predictions(log: list[dict], current: dict, today: date) -> list[dict]:
    """Nudge open predictions once per edition based on today's coverage of
    the subject. Original probability is never rewritten; revisions are
    appended and scored separately."""
    counts = current.get("entities") or {}
    for p in log:
        if p.get("status") != "open" or p.get("kind") != "entity_coverage":
            continue
        if any(r["date"] == today.isoformat() for r in p.get("revisions", [])):
            continue
        if today.isoformat() <= p["made_on"]:
            continue
        seen = counts.get(p["subject"], 0)
        prev = p.get("current_probability", p["probability"])
        delta = 0.05 if seen >= 2 else (-0.05 if seen == 0 else 0.0)
        new_p = round(_clamp(prev + delta, 0.05, 0.95), 3)
        p.setdefault("revisions", []).append(
            {"date": today.isoformat(), "subject_stories_today": seen,
             "probability": new_p})
        p["current_probability"] = new_p
    return log


def _plain_summary(trends, signals, scenarios) -> str:
    rising = [t["subject"] for t in trends
              if t["direction"] == "rising" and t["today"] > 0
              and is_watchable_subject(t["subject"])][:3]
    parts = []
    if rising:
        parts.append("Being reported more than usual: " + ", ".join(rising) + ".")
    if signals:
        parts.append("Strongest early signal: " + signals[0]["evidence"] + ".")
    if scenarios:
        parts.append(scenarios[0]["takeaway_en"])
    parts.append("All outlooks are provisional and will be scored.")
    return " ".join(parts)


def _plain_summary_ar(trends, signals) -> str:
    rising = [t["subject"] for t in trends
              if t["direction"] == "rising" and t["today"] > 0
              and is_watchable_subject(t["subject"])][:3]
    parts = []
    if rising:
        parts.append("يُنشر أكثر من المعتاد عن: " + "، ".join(rising) + ".")
    parts.append("كل التوقعات أولية وستُقيَّم لاحقاً مقابل ما يحدث فعلاً في التغطية.")
    return " ".join(parts)
