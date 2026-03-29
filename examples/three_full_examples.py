#!/usr/bin/env python3
"""
CLI demo: analyse 3 ad creatives (weak / strong / medium), generate
improved variants, and print a coloured summary.

Usage:
    PYTHONPATH=. python examples/three_full_examples.py
"""

from __future__ import annotations

import asyncio
import sys
import textwrap

from src.creative.analyzer import CreativeAnalyzer, _rule_based_extract
from src.creative.classifier import CreativeClassifier, get_classifier
from src.creative.dataset import generate_dataset
from src.creative.generator import CreativeGenerator
from src.creative.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CreativeLabel,
    GenerateRequest,
    GenerateResponse,
    Vertical,
)

# ── ANSI colours ───────────────────────────────────────────────────────────
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def _label_colour(label: str) -> str:
    if label == "good":
        return GREEN
    return RED


def _pct_colour(pct: float) -> str:
    if pct >= 70:
        return GREEN
    if pct >= 40:
        return YELLOW
    return RED


# ── Display helpers ────────────────────────────────────────────────────────
def _print_header(title: str) -> None:
    width = 78
    print(f"\n{BOLD}{CYAN}{'=' * width}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{'=' * width}{RESET}")


def _print_features(resp: AnalyzeResponse) -> None:
    f = resp.features
    p = resp.prediction
    lc = _label_colour(p.label.value)

    print(f"\n  {BOLD}Features:{RESET}")
    print(f"    has_number:       {GREEN if f.has_number else RED}{f.has_number}{RESET}")
    print(f"    has_urgency:      {GREEN if f.has_urgency else RED}{f.has_urgency}{RESET}")
    print(f"    has_social_proof: {GREEN if f.has_social_proof else RED}{f.has_social_proof}{RESET}")
    print(f"    emotion:          {YELLOW}{f.emotion.value}{RESET}")
    print(f"    cta_strength:     {f.cta_strength}/5")
    print(f"    length_category:  {f.length_category.value}")
    print(f"    key_benefit:      {f.key_benefit}")

    print(f"\n  {BOLD}Prediction:{RESET}")
    print(f"    label:            {lc}{p.label.value.upper()}{RESET}")
    pcc = _pct_colour(p.predicted_ctr_percentile)
    print(f"    CTR percentile:   {pcc}{p.predicted_ctr_percentile:.1f}%{RESET}")
    print(f"    confidence:       {p.confidence:.2%}")
    print(f"    top feature:      {p.top_feature}")


def _print_tips(resp: AnalyzeResponse) -> None:
    print(f"\n  {BOLD}Improvement Tips:{RESET}")
    for i, tip in enumerate(resp.improvement_tips, 1):
        print(f"    {i}. [{YELLOW}{tip.feature}{RESET}] {tip.suggestion}")
        print(f"       {DIM}Impact: {tip.impact}{RESET}")


def _print_variants_table(gen_resp: GenerateResponse) -> None:
    print(f"\n  {BOLD}Generated Variants (sorted by predicted CTR percentile):{RESET}")
    print(f"  {'#':<3} {'CTR%':>6} {'Match':>6} {'Urg':>4} {'Emotion':<11} {'CTA':>3}  Text")
    print(f"  {'-'*3} {'-'*6} {'-'*6} {'-'*4} {'-'*11} {'-'*3}  {'-'*40}")

    for i, v in enumerate(gen_resp.variants, 1):
        f = v.features
        pcc = _pct_colour(v.predicted_ctr_percentile)
        urg = f"{GREEN}Y{RESET}" if f.has_urgency else f"{RED}N{RESET}"
        truncated = textwrap.shorten(v.text, width=50, placeholder="...")
        print(
            f"  {i:<3} {pcc}{v.predicted_ctr_percentile:>5.1f}%{RESET} "
            f"{v.feature_match_score:>5.3f}  {urg}   {f.emotion.value:<11} "
            f"{f.cta_strength:>3}  {truncated}"
        )


# ── Main pipeline ──────────────────────────────────────────────────────────
EXAMPLES = [
    {
        "name": "WEAK creative (neutral, no urgency)",
        "text": "Онлайн-казино с лицензией. Широкий выбор игр.",
        "vertical": Vertical.casino,
        "expected": "bad",
    },
    {
        "name": "STRONG creative (excitement + urgency + number)",
        "text": "Только сегодня! Забери бонус 500%! Почувствуй адреналин и выиграй до 10000$!",
        "vertical": Vertical.gambling,
        "expected": "good",
    },
    {
        "name": "MEDIUM creative (social proof, no urgency)",
        "text": "Уже 5000 игроков выиграли на этой неделе! Попробуй и ты свою удачу.",
        "vertical": Vertical.betting,
        "expected": "mixed",
    },
]


async def main() -> None:
    # ── Setup ──────────────────────────────────────────────────────────
    print(f"{BOLD}Initialising...{RESET}", end=" ", flush=True)
    df = generate_dataset()
    CreativeClassifier._instance = None
    clf = get_classifier(df)
    analyzer = CreativeAnalyzer(clf)
    generator = CreativeGenerator(clf, df)
    print(f"{GREEN}done{RESET} ({len(df)} training rows, "
          f"model={clf._best_model_type}, train_AUC={clf.train_auc:.4f})\n")

    summaries: list[dict] = []

    # ── Process each example ───────────────────────────────────────────
    for ex in EXAMPLES:
        _print_header(ex["name"])
        print(f"\n  {BOLD}Original text:{RESET} {ex['text']}")

        # Analyse
        req = AnalyzeRequest(text=ex["text"], vertical=ex["vertical"])
        resp = await analyzer.analyze(req)
        _print_features(resp)
        _print_tips(resp)

        # Generate improved variants
        gen_req = GenerateRequest(
            original_text=ex["text"],
            offer="Bonus 300%",
            geo="RU",
            vertical=ex["vertical"],
            n_variants=5,
        )
        gen_resp = await generator.generate(gen_req)
        _print_variants_table(gen_resp)

        # Track for summary
        best = gen_resp.variants[0] if gen_resp.variants else None
        summaries.append({
            "name": ex["name"],
            "original_pct": resp.prediction.predicted_ctr_percentile,
            "original_label": resp.prediction.label.value,
            "best_pct": best.predicted_ctr_percentile if best else 0,
            "best_text": textwrap.shorten(best.text, width=55, placeholder="...") if best else "N/A",
        })

    # ── Final summary ──────────────────────────────────────────────────
    _print_header("SUMMARY: Original vs Best Generated Variant")
    print(f"\n  {'Example':<45} {'Original':>10} {'Best':>10} {'Delta':>10}")
    print(f"  {'-'*45} {'-'*10} {'-'*10} {'-'*10}")

    for s in summaries:
        delta = s["best_pct"] - s["original_pct"]
        oc = _pct_colour(s["original_pct"])
        bc = _pct_colour(s["best_pct"])
        dc = GREEN if delta > 0 else (RED if delta < 0 else YELLOW)
        print(
            f"  {s['name']:<45} "
            f"{oc}{s['original_pct']:>8.1f}%{RESET}  "
            f"{bc}{s['best_pct']:>8.1f}%{RESET}  "
            f"{dc}{delta:>+8.1f}pp{RESET}"
        )

    print(f"\n  {BOLD}Best generated texts:{RESET}")
    for s in summaries:
        lc = _label_colour(s["original_label"])
        print(f"    {lc}{s['original_label'].upper():>4}{RESET}  {s['best_text']}")

    print()


if __name__ == "__main__":
    asyncio.run(main())
