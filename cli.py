"""Command-line interface for SMS Spam Detection."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from src.predict import SpamClassifier
from src.train import DEFAULT_MODEL_PATH, train_and_save


def _ensure_classifier() -> SpamClassifier:
    if not DEFAULT_MODEL_PATH.exists():
        print("No trained model found. Training model now...")
        train_and_save()
    return SpamClassifier()


def _format_result(result: dict) -> str:
    tag = "SPAM" if result["is_spam"] else "HAM (SAFE)"
    spam_pct = result["spam_probability"] * 100
    conf_pct = result["confidence"] * 100
    lines = [
        f"Prediction : {tag}  [risk={result['risk_level'].upper()}]",
        f"Spam Prob  : {spam_pct:.1f}%  (Confidence: {conf_pct:.1f}%)",
        f"Model      : {result['model_name']}",
    ]
    if result["top_terms"]:
        terms = ", ".join(
            f"{t['term']} ({'+' if t['direction'] == 'spam' else '-'}{abs(t['impact']):.2f})"
            for t in result["top_terms"]
        )
        lines.append(f"Key Terms  : {terms}")
    if result["signals"]:
        signals = "; ".join(s["label"] for s in result["signals"])
        lines.append(f"Signals    : {signals}")
    return "\n".join(lines)


def run_interactive(classifier: SpamClassifier) -> None:
    print("SMS Spam Detector (Interactive Mode)")
    print("Type an SMS message and press Enter. Type 'quit' or 'exit' to stop.\n")
    while True:
        try:
            text = input("SMS > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not text:
            continue
        if text.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        result = classifier.predict(text)
        print(_format_result(result))
        print("-" * 55)


def main() -> None:
    parser = argparse.ArgumentParser(description="SMS Spam Detection CLI")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-t", "--text", type=str, help="Classify a single SMS message.")
    group.add_argument(
        "-f",
        "--file",
        type=Path,
        help="Classify every non-empty line in a UTF-8 text file.",
    )
    args = parser.parse_args()

    classifier = _ensure_classifier()

    if args.text:
        print(_format_result(classifier.predict(args.text)))
        return

    if args.file:
        if not args.file.exists():
            print(f"Error: file not found: {args.file}", file=sys.stderr)
            sys.exit(1)
        lines = [
            line.strip()
            for line in args.file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        results = classifier.predict_batch(lines)
        spam_count = sum(1 for r in results if r["is_spam"])
        print(f"Checked {len(results)} messages: {spam_count} spam, {len(results) - spam_count} ham\n")
        for idx, res in enumerate(results, start=1):
            label = "SPAM" if res["is_spam"] else "HAM "
            pct = res["spam_probability"] * 100
            preview = res["message"][:72] + ("..." if len(res["message"]) > 72 else "")
            print(f"[{idx:02d}] {label} ({pct:5.1f}%) | {preview}")
        return

    run_interactive(classifier)


if __name__ == "__main__":
    main()
