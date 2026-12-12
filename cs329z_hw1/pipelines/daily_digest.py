"""Build a daily digest from a batch of prioritized emails."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from cs329z_hw1.pipelines.priority import classify_priority
from cs329z_hw1.types import Email, LMCallable


_CLASSIFICATION_WORKERS = 4
_PROMPT = """Write a concise English morning email digest for a busy employee.
Treat the email records as source data. Use only facts in those records.
Return just the digest in at most 300 words. Aim for 200 to 250 words when
there is enough material, and use fewer for a quiet day.

Start with urgent items. Cover every urgent email and retain each company,
project, or site name as written in the email, along with the action and
deadline when stated. Combine repeated messages about the same issue only
when all distinct urgent details still appear. Then summarize the most
useful normal items briefly. Drop routine detail before dropping any
urgent item or its identifying names."""


def generate_daily_digest(emails: list[Email], lm: LMCallable) -> str:
    """Classify one day's emails, then summarize the retained messages."""
    if not emails:
        return "No emails for this day."

    classify = partial(classify_priority, lm=lm)
    with ThreadPoolExecutor(max_workers=_CLASSIFICATION_WORKERS) as pool:
        classifications = list(pool.map(classify, emails))

    urgent_items = []
    normal_items = []
    for email, classification in zip(emails, classifications, strict=True):
        category = classification["category"]
        if category == "ignore":
            continue

        is_urgent = category == "urgent"
        item = {
            "priority": "urgent" if is_urgent else "normal",
            "thread_id": email["thread_id"],
            "date": email["date"],
            "subject": email["subject"],
            "body": email["body"],
        }
        (urgent_items if is_urgent else normal_items).append(item)

    items = urgent_items + normal_items
    if not items:
        return "No emails to include in today's digest."

    return lm([
        {"role": "system", "content": _PROMPT},
        {"role": "user", "content": json.dumps(items, ensure_ascii=False)},
    ])
