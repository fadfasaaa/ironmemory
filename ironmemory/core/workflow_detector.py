"""
WorkflowDetector — detects repetitive patterns from the classification journal
and generates dynamic rules for the classifier's system prompt.

Algorithm:
  1. Read last N entries from ironmemory_clf_log (via memory_log)
  2. Group by (snippet_prefix_normalized, category_final) with min_count appearances
  3. Extract rules: "texts with pattern X → category Y (seen Z times)"
  4. build_dynamic_prompt() → string appended to SYSTEM_PROMPT at runtime
"""
import re
from collections import Counter, defaultdict
from typing import TypedDict


class PatternRule(TypedDict):
    pattern: str
    category: str
    count: int
    store_as: str
    correction_rate: float


def detect_patterns(min_count: int = 3) -> list[PatternRule]:
    """
    Detect patterns between logged texts and final categories.
    Returns rules with min_count or more occurrences.
    """
    from .memory_log import get_recent

    entries = get_recent(limit=200)
    if not entries:
        return []

    groups = defaultdict(list)
    category_corrections: dict[str, int] = Counter()
    category_total: dict[str, int] = Counter()

    for entry in entries:
        cat   = entry["category_final"]
        store = entry["store_as"]
        groups[(cat, store)].append(entry["snippet"].lower())
        category_total[cat] += 1
        if entry["category_ai"] != entry["category_final"]:
            category_corrections[cat] += 1

    rules: list[PatternRule] = []

    for (cat, store), snippets in groups.items():
        if len(snippets) < min_count:
            continue

        word_counts: Counter = Counter()
        for snippet in snippets:
            words = set(re.findall(r'\b[a-zA-ZÀ-ž]{4,}\b', snippet))
            word_counts.update(words)

        threshold = max(2, len(snippets) // 2)
        common_words = [w for w, c in word_counts.most_common(5) if c >= threshold]

        if not common_words:
            typical = snippets[len(snippets) // 2]
            common_words = typical.split()[:3]

        pattern = ", ".join(common_words[:3]) if common_words else cat

        total       = category_total[cat]
        corrections = category_corrections[cat]
        correction_rate = corrections / total if total > 0 else 0.0

        rules.append(PatternRule(
            pattern=pattern,
            category=cat,
            count=len(snippets),
            store_as=store,
            correction_rate=correction_rate,
        ))

    rules.sort(key=lambda r: r["count"], reverse=True)
    return rules


def build_dynamic_prompt() -> str:
    """
    Build a text block with auto-detected rules.
    Appended to SYSTEM_PROMPT for progressive improvement.
    Returns empty string if not enough data.
    """
    rules = detect_patterns(min_count=3)
    if not rules:
        return ""

    lines = ["\nLearned rules from usage (auto-detected):"]
    for r in rules[:10]:
        rate_info = ""
        if r["correction_rate"] > 0.2:
            rate_info = f" (note: AI was wrong {r['correction_rate']:.0%} of the time)"
        lines.append(
            f'- texts with "{r["pattern"]}" → {r["category"]} / {r["store_as"]}'
            f' ({r["count"]} occurrences){rate_info}'
        )
    return "\n".join(lines)


def get_accuracy_stats() -> dict:
    """Return accuracy statistics per category."""
    from .memory_log import get_recent

    entries = get_recent(limit=500)
    if not entries:
        return {"total": 0, "confirmed_rate": 0.0, "by_category": {}}

    total     = len(entries)
    confirmed = sum(1 for e in entries if e["confirmed"])

    by_category: dict[str, dict] = defaultdict(
        lambda: {"total": 0, "confirmed": 0, "corrections": []}
    )
    for entry in entries:
        cat = entry["category_ai"]
        by_category[cat]["total"] += 1
        if entry["confirmed"]:
            by_category[cat]["confirmed"] += 1
        elif entry["category_final"] != entry["category_ai"]:
            by_category[cat]["corrections"].append(entry["category_final"])

    stats_by_cat = {}
    for cat, data in by_category.items():
        t   = data["total"]
        c   = data["confirmed"]
        acc = c / t if t > 0 else 0.0
        most_corrected = (
            Counter(data["corrections"]).most_common(1)[0][0]
            if data["corrections"] else None
        )
        stats_by_cat[cat] = {
            "total":           t,
            "accuracy":        acc,
            "most_corrected_to": most_corrected,
        }

    return {
        "total":          total,
        "confirmed_rate": confirmed / total if total > 0 else 0.0,
        "by_category":    stats_by_cat,
    }
