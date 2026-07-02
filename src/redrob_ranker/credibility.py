"""Skill-credibility scoring -- the anti-keyword-stuffer core.

A raw skill list is trivially gamed (the 4,838 keyword-stuffers in the pool list
5+ AI skills with non-technical titles). We therefore never trust a skill at
face value. Each claimed skill earns credibility only when corroborated by:

    * proficiency level         (expert > advanced > intermediate > beginner)
    * duration_months           (actually used it; 0 months => deeply distrusted)
    * endorsements              (peers vouched for it)
    * skill_assessment_scores   (Redrob-administered test score, 0-100)

The killer signal is the *claim gap*: someone who claims "expert" but scores 40
on the assessment, or lists a skill with 0 months used, is discounted hard. This
is what neutralises stuffers whose skill lists look perfect on paper.
"""

from __future__ import annotations

from . import config

_PROF_W = {"beginner": 0.45, "intermediate": 0.72, "advanced": 1.0, "expert": 1.15}
_PROF_RANK = {"beginner": 1, "intermediate": 2, "advanced": 3, "expert": 4}


def _skill_credibility(skill: dict, assessment: dict) -> float:
    """Credibility multiplier in ~[0.1, 1.25] for a single claimed skill."""
    prof = skill.get("proficiency", "intermediate")
    dur = skill.get("duration_months", 0) or 0
    end = skill.get("endorsements", 0) or 0

    prof_w = _PROF_W.get(prof, 0.7)

    # duration: 0 months is a red flag; ramps to full trust around 2 years.
    if dur == 0:
        dur_f = 0.2
    else:
        dur_f = 0.5 + 0.5 * min(dur / 24.0, 1.0)

    # endorsements: mild corroboration, capped.
    end_f = 0.7 + 0.3 * min(end / 15.0, 1.0)

    # assessment: the strongest corroborator when present.
    name = skill.get("name", "")
    score = assessment.get(name)
    if score is None:
        assess_f = 0.85  # neutral-ish; no test taken
    else:
        assess_f = 0.3 + 0.7 * (score / 100.0)
        # penalise a big gap between claimed proficiency and measured score
        claimed = _PROF_RANK.get(prof, 2)
        implied = 1 + int(score // 25)  # 0-24->1 ... 75-100->4
        if claimed - implied >= 2:      # claims 2+ levels above tested ability
            assess_f *= 0.6

    return prof_w * dur_f * end_f * assess_f


def skill_signals(feat: dict) -> dict:
    """Credibility-weighted skill match against the JD skill inventory."""
    skills = feat["skills"]
    assessment = feat["signals"].get("skill_assessment_scores", {}) or {}

    core = foundation = nice = off_domain = fluff = 0.0
    trusted_names: list[str] = []

    # find the candidate's dominant skills (to judge whether off-domain is PRIMARY)
    def strength(s):
        return _PROF_RANK.get(s.get("proficiency", "intermediate"), 2) * \
               (1 + min((s.get("duration_months", 0) or 0) / 24.0, 1.0))
    top = sorted(skills, key=strength, reverse=True)[:5]
    top_names = {s.get("name", "").lower() for s in top}

    for s in skills:
        name = s.get("name", "").lower()
        cred = _skill_credibility(s, assessment)
        if name in config.SKILLS_CORE:
            core += cred
            if cred >= 0.7:
                trusted_names.append(s.get("name", ""))
        elif name in config.SKILLS_ML_FOUNDATION:
            foundation += cred
            if cred >= 0.7:
                trusted_names.append(s.get("name", ""))
        elif name in config.SKILLS_NICE:
            nice += cred
        if name in config.SKILLS_OFF_DOMAIN:
            off_domain += cred
        if name in config.SKILLS_FRAMEWORK_FLUFF:
            fluff += cred

    # Diminishing returns: 3 solid core skills already saturate the signal.
    def sat(x, k):
        return 1.0 - pow(2.71828, -x / k)

    core_s = sat(core, 2.0)
    found_s = sat(foundation, 3.0)
    nice_s = sat(nice, 2.5)

    skill_score = min(1.0, 0.55 * core_s + 0.35 * found_s + 0.10 * nice_s)

    # off-domain is only a *negative* when it dominates AND core/foundation is thin
    off_domain_primary = (off_domain >= 1.5
                          and (core + foundation) < 1.0
                          and any(n in config.SKILLS_OFF_DOMAIN for n in top_names))
    fluff_only = fluff >= 0.8 and core < 0.5

    return {
        "skill_score": skill_score,
        "core_raw": core,
        "foundation_raw": foundation,
        "trusted_skills": trusted_names[:6],
        "off_domain_primary": off_domain_primary,
        "fluff_only": fluff_only,
    }
