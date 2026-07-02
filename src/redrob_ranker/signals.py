"""Behavioural-availability multiplier from the 23 redrob_signals.

JD: "a perfect-on-paper candidate who hasn't logged in for 6 months and has a 5%
recruiter response rate is, for hiring purposes, not actually available.
Down-weight them appropriately."

Crucially this is a *multiplier* on fit, bounded to [AVAIL_MULT_MIN,
AVAIL_MULT_MAX]. Engagement can gently reward or meaningfully penalise, but it
can never turn a keyword-stuffer into a top candidate -- fit comes first.
"""

from __future__ import annotations

from . import config
from .parse import parse_date, _TODAY


def _recency_factor(last_active: str | None) -> float:
    d = parse_date(last_active)
    if not d:
        return 0.3
    days = (_TODAY - d).days
    if days <= 30:
        return 1.0
    if days >= 240:
        return 0.1
    return max(0.1, 1.0 - (days - 30) / 210.0)


def _notice_factor(days) -> float:
    if days is None:
        return 0.6
    days = float(days)
    if days <= 30:
        return 1.0
    if days >= 120:
        return 0.3
    return 1.0 - (days - 30) / 90.0 * 0.7


def availability(feat: dict) -> dict:
    s = feat["signals"]

    recency = _recency_factor(s.get("last_active_date"))
    resp = float(s.get("recruiter_response_rate", 0) or 0)          # 0..1
    open_ftw = 1.0 if s.get("open_to_work_flag") else 0.3
    notice = _notice_factor(s.get("notice_period_days"))
    interview = float(s.get("interview_completion_rate", 0) or 0)   # 0..1

    saved = min((s.get("saved_by_recruiters_30d", 0) or 0) / 8.0, 1.0)
    views = min((s.get("profile_views_received_30d", 0) or 0) / 40.0, 1.0)
    engagement = 0.5 * saved + 0.5 * views

    trust = sum([
        0.4 if s.get("verified_email") else 0,
        0.3 if s.get("verified_phone") else 0,
        0.3 if s.get("linkedin_connected") else 0,
    ])

    a = (0.28 * recency + 0.24 * resp + 0.12 * notice + 0.12 * open_ftw +
         0.10 * engagement + 0.08 * interview + 0.06 * trust)
    a = max(0.0, min(1.0, a))

    mult = config.AVAIL_MULT_MIN + (config.AVAIL_MULT_MAX - config.AVAIL_MULT_MIN) * a

    flags: list[str] = []
    if recency < 0.4:
        d = parse_date(s.get("last_active_date"))
        months = int((_TODAY - d).days / 30) if d else "?"
        flags.append(f"inactive ~{months} months")
    if resp < 0.2:
        flags.append(f"low recruiter response rate ({resp:.0%})")
    nd = s.get("notice_period_days")
    if nd is not None and nd <= 30:
        flags.append(f"short notice period ({nd}d)")
    elif nd is not None and nd >= 90:
        flags.append(f"long notice period ({nd}d)")

    return {
        "multiplier": mult,
        "avail_score": a,
        "recency": recency,
        "response_rate": resp,
        "flags": flags,
    }
