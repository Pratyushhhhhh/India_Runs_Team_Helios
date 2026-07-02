"""Honeypot / internal-consistency detection.

The dataset plants ~80 "subtly impossible" profiles that are forced to
relevance tier 0 in the ground truth. Ranking any of them in the top 100 hurts;
>10% in the top 100 is an automatic disqualification.

We do NOT rely on this alone -- the main scorer already sinks impossible
profiles -- but an explicit, high-precision gate is cheap insurance. Each rule
targets a concrete arithmetic impossibility observed in the data:

    impossible_stint : a role claims far more tenure (duration_months) than the
                       gap between its start and end dates allows.
                       (e.g. CAND_0007353: 166-month job spanning 34 real months)
    yoe_gt_span      : stated years_of_experience vastly exceeds the actual
                       career timeline. (e.g. CAND_0005291: 12.8 yrs, <1 yr career)
    expert_zero      : several skills claimed at expert/advanced with 0 months used.
                       (e.g. CAND_0016000: 5x "expert, 0 months")
"""

from __future__ import annotations

from .parse import parse_date, months_between, _TODAY


def honeypot_flags(feat: dict) -> list[str]:
    """Return the list of impossibility rules a candidate trips (empty = clean)."""
    c = feat["raw"]
    flags: list[str] = []

    # --- impossible_stint: duration_months >> real date span --------------
    for h in c.get("career_history", []):
        sd = parse_date(h.get("start_date"))
        ed = parse_date(h.get("end_date")) or (_TODAY if h.get("is_current") else None)
        if sd and ed:
            real = months_between(sd, ed)
            if (h.get("duration_months", 0) or 0) > real + 15:
                flags.append("impossible_stint")
                break

    # --- yoe_gt_span: claims far more experience than the timeline shows ---
    if feat["span_months"] and feat["yoe"] * 12 > feat["span_months"] + 36:
        flags.append("yoe_gt_span")

    # --- expert_zero: high proficiency, never used -------------------------
    ez = sum(1 for s in c.get("skills", [])
             if s.get("proficiency") in ("expert", "advanced")
             and (s.get("duration_months", 0) or 0) == 0)
    if ez >= 4:
        flags.append("expert_zero")

    return flags


def is_honeypot(feat: dict) -> bool:
    return bool(honeypot_flags(feat))
