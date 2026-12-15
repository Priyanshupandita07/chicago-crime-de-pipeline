"""Turn analysis results into short, business-friendly explanations.

Controls on the LLM output:
- The model gets only a JSON of computed results and is told to use no other facts.
- Hard limits: at most 5 bullets, ~120 words, temperature 0.2.
- Post-check: every number in the answer must appear in the input JSON (after rounding).
  If the check fails, or no API key is set, a rule-based template explanation is used instead.
"""
from __future__ import annotations

import json
import re

from .llm import LLMError

EXPLAIN_SYSTEM = (
    "You are a data analyst explaining results to a non-technical city operations manager. "
    "Use ONLY the facts in the JSON you are given. Do not invent numbers, causes or context. "
    "Write 3 to 5 short bullet points, at most 120 words in total, plain English, no jargon "
    "(say 'statistically reliable' instead of 'p < 0.05'). End with one bullet that starts "
    "'Caveat:' stating the main limitation. If the JSON shows a weak or non-significant result, say so plainly."
)

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _numbers_in(obj) -> set[float]:
    found = set()
    for n in _NUM.findall(json.dumps(obj, default=str)):
        v = float(n)
        for x in (v, v * 100):   # allow 0.153 to be written as 15.3%
            for d in (0, 1, 2, 3, 4):
                found.add(round(x, d))
    return found


def numbers_grounded(text: str, facts: dict) -> tuple[bool, list[str]]:
    allowed = _numbers_in(facts)
    bad = []
    for n in _NUM.findall(text.replace(",", "")):
        v = float(n)
        if v in (1, 2, 3, 4, 5, 95, 100):      # bullets, "95% interval", "100" are fine
            continue
        if not any(abs(v - a) <= 0.051 for a in allowed):
            bad.append(n)
    return (not bad), bad


def explain(kind: str, facts: dict, llm=None) -> tuple[str, str]:
    """Return (text, source) where source is 'llm' or 'rule-based'."""
    if llm is not None and llm.available():
        prompt = f"Analysis type: {kind}\nResults JSON:\n{json.dumps(facts, default=str, indent=1)}"
        try:
            text = llm.generate(prompt, system=EXPLAIN_SYSTEM, temperature=0.2, max_tokens=400)
            ok, bad = numbers_grounded(text, facts)
            if ok and len(text.split()) <= 160:
                return text, "llm"
        except LLMError:
            pass
    return RULES.get(kind, _generic)(facts), "rule-based"


# ------------------------------------------------------------------ rule-based templates
def _pct(x) -> str:
    return f"{float(x) * 100:.1f}%"


def _n(x) -> str:
    try:
        return f"{int(round(float(x))):,}"
    except (TypeError, ValueError):
        return "n/a"


def _generic(f: dict) -> str:
    return "- " + "\n- ".join(f"{k}: {v}" for k, v in list(f.items())[:6])


def _stats(f: dict) -> str:
    out = []
    c = f.get("chi_square", {})
    if c:
        strength = "but the effect is very small" if c["cramers_v"] < 0.1 else "and the effect is meaningful"
        out.append(f"- Night-time and arrest outcome are {'linked' if c['significant_at_5pct'] else 'not reliably linked'}"
                   f" (Cramér's V {c['cramers_v']}), {strength if c['significant_at_5pct'] else 'so time of day alone tells us little'}.")
    z = f.get("weekend_test", {})
    if z:
        out.append(f"- Weekend arrest rate is {_pct(z['weekend_rate'])} vs {_pct(z['weekday_rate'])} on weekdays; "
                   f"the difference is {'statistically reliable' if z['significant_at_5pct'] else 'not statistically reliable'}.")
    lr = f.get("top_odds_ratios", [])
    if lr:
        t = lr[0]
        out.append(f"- Biggest driver in the regression: {t['term']} (odds of arrest x{t['odds_ratio']} "
                   f"vs {f.get('reference_crime_type', 'the reference type')}).")
    out.append("- Caveat: these are associations in reported crimes, not causes.")
    return "\n".join(out)


def _forecast(f: dict) -> str:
    m = f["metrics"]
    first = f.get("next_months", [{}])[0]
    return "\n".join([
        f"- Next month the model expects about {_n(first.get('forecast'))} crimes "
        f"(likely range {_n(first.get('lower_95'))} to {_n(first.get('upper_95'))}).",
        f"- On the last {m['backtest_months']} months it was off by {m['model_mape_pct']}% on average, versus "
        f"{m['seasonal_naive_mape_pct']}% for simply repeating last year; it "
        f"{'beats' if m['beats_baseline'] else 'does not beat'} that baseline.",
        f"- Residual check: {'no leftover pattern' if m['residuals_look_random'] else 'some pattern left unexplained'}.",
        "- Caveat: forecasts assume recent seasonality continues; policy or reporting changes break this.",
    ])


def _model(f: dict) -> str:
    g, s = f["gradient_boosting_tuned"], f["stability"]
    lr = f["logistic_regression"]
    better = "slightly better than" if g["pr_auc"] > lr["pr_auc"] + 0.005 else "about the same as"
    return "\n".join([
        f"- The model ranks cases by arrest likelihood with ROC-AUC {g['roc_auc']} on the most recent, unseen period.",
        f"- PR-AUC is {g['pr_auc']} vs {f['pr_auc_random_baseline']} for guessing, and the tuned model is "
        f"{better} a simple logistic regression ({lr['pr_auc']}).",
        f"- Results are stable: across {s['runs']} retrains PR-AUC varied by only ±{s['pr_auc_std']}.",
        f"- Most important input: {f['permutation_importance'][0]['feature'].replace('_', ' ')}.",
        "- Caveat: it predicts recorded arrests, which reflect policing patterns as well as the crime itself.",
    ])


def _risk(f: dict) -> str:
    top = f.get("top_areas", [])
    lines = [f"- Highest composite risk: community area {top[0]['community_area']} "
             f"(index {top[0]['risk_index']} out of 100)." if top else "- No area had enough data to score."]
    an = f.get("anomalies", [])
    if an:
        a = an[0]
        lines.append(f"- Unusual spike: area {a['community_area']} had {a['n']} crimes in the week of {a['week']} "
                     f"vs a typical {a['median']}.")
    else:
        lines.append("- No area showed an unusual weekly spike in the last 4 weeks.")
    lines.append("- Caveat: the index weights are a judgement call; the sensitivity table shows how stable the ranking is.")
    return "\n".join(lines)


RULES = {"statistics": _stats, "forecast": _forecast, "model": _model, "risk": _risk}
