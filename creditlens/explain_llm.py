"""Plain-English decision explanations.

The model makes the decision; the LLM only rewrites the reason codes into
friendly language. If no GEMINI_API_KEY is set, a template is used instead,
so the app always works offline.
"""
import json
import os

import requests

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def template_explanation(score: int, band: str, decision: str, reasons: list[dict]) -> str:
    if not reasons:
        return f"Score {score} ({band}). Decision: {decision}. No single factor raised the risk noticeably."
    parts = [r["label"].lower() for r in reasons]
    main = ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
    return (f"Score {score} ({band}). Decision: {decision}. "
            f"The factors that raised the estimated risk most were {main}.")


def llm_explanation(score: int, band: str, decision: str, reasons: list[dict], timeout=20) -> tuple[str, str]:
    """Returns (text, source) where source is 'gemini' or 'template'."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return template_explanation(score, band, decision, reasons), "template"
    prompt = (
        "You write short, neutral explanations of credit decisions for loan applicants.\n"
        "Rules: use only the facts given; do not change or question the decision; "
        "do not mention gender, age group, religion or any protected attribute; "
        "suggest at most one practical step the applicant could take; maximum 80 words.\n\n"
        f"Facts: {json.dumps({'score': score, 'band': band, 'decision': decision, 'top_risk_factors': reasons})}"
    )
    try:
        r = requests.post(URL.format(model=GEMINI_MODEL), params={"key": key}, timeout=timeout,
                          json={"contents": [{"parts": [{"text": prompt}]}]})
        r.raise_for_status()
        text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        return text, "gemini"
    except Exception as e:  # network/API problems must never break the app
        return template_explanation(score, band, decision, reasons) + f"  (LLM unavailable: {type(e).__name__})", "template"
