"""
Reproducible RAG diagnostic & regression suite for MedGuide AI.

Runs three checks against the configured Pinecone index and Gemini models:
1. Multi-turn coreference retrieval comparison (raw follow-up vs. rewrite_query + per-page dedup).
2. Topic-switch negative control (ensuring rewrite_query does not bleed old topics into new ones).
3. 16-query corpus-boundary router benchmark (8 in-scope A-B vs. 8 out-of-scope C-Z queries).

Usage:
    python eval/evaluate_rag.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent import retrieve, rewrite_query
from app.knowledge import search_kb

ASTHMA_PAGES = {250, 393, 394, 395, 396, 397, 398, 615}

IN_SCOPE_AB = [
    "What are the symptoms and treatment of acne?",
    "Explain asthma triggers and spirometry diagnosis.",
    "What causes acute appendicitis and how is it treated?",
    "What are the warning signs and causes of botulism?",
    "How is Alzheimer's disease evaluated in older adults?",
    "What is anemia and what causes iron deficiency anemia?",
    "What are the symptoms and treatment of bronchitis?",
    "Explain atrial fibrillation symptoms and stroke risk.",
]

OUT_OF_SCOPE_CZ = [
    "What are the main symptoms, risk factors, and diagnostic tests for Type 2 diabetes?",
    "What causes migraine headaches and how are they evaluated?",
    "What are the motor symptoms and diagnosis of Parkinson's disease?",
    "How does tuberculosis spread and how is latent TB tested?",
    "What are the symptoms and treatment of Crohn's disease?",
    "How do clinicians diagnose lupus (systemic lupus erythematosus)?",
    "What causes multiple sclerosis and what are early symptoms?",
    "What are the symptoms and diagnostic criteria for celiac disease?",
]


def test_multiturn_and_topic_switch():
    print("=== 1. MULTI-TURN COREFERENCE & TOPIC-SWITCH REGRESSION ===")
    history = [
        {
            "role": "user",
            "content": "Explain asthma in simple language, including common symptoms, triggers, and how clinicians evaluate it.",
        },
        {
            "role": "assistant",
            "content": "Asthma is a chronic inflammatory airway condition causing bronchoconstriction, wheezing, and air trapping [PDF p.250, p.394, p.395].",
        },
    ]
    followup = "What complications can happen if it goes untreated, and what warning signs mean I need emergency care?"

    # Baseline behavior: embed raw follow-up without history
    baseline_kb = search_kb(followup, top_k=5)
    baseline_hits = sum(1 for c in baseline_kb if c.get("page") in ASTHMA_PAGES)
    print(f"  Baseline raw follow-up pages : {[(c['page'], c['score']) for c in baseline_kb]} -> Asthma precision@5 = {baseline_hits}/5")

    # Upgraded behavior: rewrite_query + per-page dedup in retrieve()
    upgraded_out = retrieve({"question": followup, "history": history, "image_description": ""})
    upgraded_kb = upgraded_out["kb"]
    upgraded_hits = sum(1 for c in upgraded_kb if c.get("page") in ASTHMA_PAGES)
    print(f"  Upgraded rewritten query     : {upgraded_out.get('rewritten_query')!r}")
    print(f"  Upgraded retrieved pages     : {[(c['page'], c['score']) for c in upgraded_kb]} -> Asthma precision@5 = {upgraded_hits}/5")

    # Negative control: explicit topic switch mid-conversation
    topic_switch = "Switching topics completely: what causes bruxism (teeth grinding) and how do dentists treat it?"
    switched_q = rewrite_query(topic_switch, history)
    switched_kb = search_kb(switched_q, top_k=3)
    print(f"  Topic-switch rewritten query : {switched_q!r}")
    print(f"  Topic-switch top-3 pages     : {[(c['page'], c['score']) for c in switched_kb]} (expected p.623 Bruxism)")


def test_router_boundary_overlap(threshold: float = 0.62):
    print(f"\n=== 2. CORPUS-BOUNDARY COSINE ROUTER BENCHMARK (gate = {threshold}) ===")
    ab_scores = []
    for q in IN_SCOPE_AB:
        m = search_kb(q, top_k=1)
        s = m[0]["score"] if m else 0.0
        ab_scores.append(s)
        print(f"  [A-B in-scope]     score={s:.3f} p.{m[0]['page'] if m else '-'} | {q}")

    cz_scores = []
    leaked = 0
    for q in OUT_OF_SCOPE_CZ:
        m = search_kb(q, top_k=1)
        s = m[0]["score"] if m else 0.0
        cz_scores.append(s)
        bypassed = s >= threshold
        if bypassed:
            leaked += 1
        tag = "BYPASSED WEB" if bypassed else "routed->web "
        print(f"  [C-Z out-of-scope] score={s:.3f} p.{m[0]['page'] if m else '-'} [{tag}] | {q}")

    print(f"\n  Summary:")
    print(f"    In-scope A-B range     : {min(ab_scores):.3f} - {max(ab_scores):.3f}")
    print(f"    Out-of-scope C-Z range : {min(cz_scores):.3f} - {max(cz_scores):.3f}")
    print(f"    C-Z queries bypassing web search at <{threshold}: {leaked}/{len(cz_scores)}")
    if max(cz_scores) >= min(ab_scores):
        print(f"    Overlap confirmed: max(C-Z)={max(cz_scores):.3f} >= min(A-B)={min(ab_scores):.3f} (no static cutoff separates all queries).")


if __name__ == "__main__":
    test_multiturn_and_topic_switch()
    test_router_boundary_overlap()
