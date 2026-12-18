"""Shared text preprocessing and feature engineering helpers."""

from __future__ import annotations

import re

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE)
CURRENCY_RE = re.compile(r"[£$€₹]|(?:\b(?:gbp|usd|eur|inr|pounds?|dollars?|cash)\b)", re.IGNORECASE)
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\s\-()]{6,}\d|\d{5,})\b")
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_sms(text: str) -> str:
    """Normalize SMS text while preserving high-signal spam indicators.

    Replaces volatile tokens (URLs, email addresses, phone numbers, currency
    symbols, and standalone numbers) with stable placeholder tokens so the
    classifier generalizes to unseen links, numbers, and amounts.
    """
    cleaned = text.strip()
    cleaned = URL_RE.sub(" __url__ ", cleaned)
    cleaned = EMAIL_RE.sub(" __email__ ", cleaned)
    cleaned = CURRENCY_RE.sub(" __currency__ ", cleaned)
    cleaned = PHONE_RE.sub(" __phone__ ", cleaned)
    cleaned = NUMBER_RE.sub(" __num__ ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip().lower()


def extract_surface_signals(text: str) -> list[dict[str, str]]:
    """Extract human-readable structural cues from a raw SMS message."""
    signals: list[dict[str, str]] = []
    if URL_RE.search(text):
        signals.append({"type": "url", "label": "Contains a URL/link"})
    if EMAIL_RE.search(text):
        signals.append({"type": "email", "label": "Contains an email address"})
    if CURRENCY_RE.search(text):
        signals.append({"type": "currency", "label": "Mentions money or currency"})
    if PHONE_RE.search(text):
        signals.append({"type": "phone", "label": "Contains a phone number or shortcode"})

    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) >= 12:
        upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
        if upper_ratio >= 0.45:
            signals.append({"type": "caps", "label": "High proportion of uppercase letters"})

    if text.count("!") >= 2:
        signals.append({"type": "exclam", "label": "Multiple exclamation marks"})

    return signals
