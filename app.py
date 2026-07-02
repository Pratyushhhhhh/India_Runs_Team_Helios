#!/usr/bin/env python3
"""Gradio sandbox demo for the Redrob Intelligent Candidate Ranker.

Runs the full ranking pipeline on the sample_candidates.json (20 candidates)
and displays ranked results with reasoning. Designed for deployment on
HF Spaces as the required sandbox deliverable.
"""

import csv
import io
import json
import os
import sys
import tempfile

# Ensure the src package is on the path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import gradio as gr

from redrob_ranker.parse import derive, title_tier, experience_text
from redrob_ranker.score import score_candidate
from redrob_ranker.reason import generate
from redrob_ranker.embed import TfidfBackend, tokenize
from redrob_ranker import config


# ---------------------------------------------------------------------------
# Core ranking logic (adapted from rank.py for small sample sets)
# ---------------------------------------------------------------------------

def rank_candidates(candidates: list[dict], top_k: int = 100) -> list[dict]:
    """Score and rank a list of candidate dicts. Returns sorted results."""
    # Build a quick TF-IDF backend on the fly for the sample
    texts = [experience_text(c) for c in candidates]
    must = set(tokenize(config.JD_QUERY_TEXT))
    backend = TfidfBackend.fit(texts, max_vocab=1500, must_include=must)
    q = backend.encode_one(config.JD_QUERY_TEXT)
    qn = q / (float((q @ q) ** 0.5) + 1e-9)

    scored = []
    for c in candidates:
        feat = derive(c)
        sim = float(backend.encode_one(feat["exp_text"]) @ qn)
        res = score_candidate(feat, semantic=min(1.0, sim / 0.45))
        scored.append(res)

    scored.sort(key=lambda r: (-round(r["score"], 4), r["candidate_id"]))
    top = scored[:top_k]

    results = []
    for i, r in enumerate(top, 1):
        feat = r["feat"]
        results.append({
            "Rank": i,
            "Candidate ID": r["candidate_id"],
            "Title": feat["title"],
            "YOE": feat["yoe"],
            "Location": feat["location"],
            "Score": round(r["score"], 4),
            "Honeypot": "YES" if r["honeypot"] else "No",
            "Reasoning": generate(r, i, len(top)),
        })
    return results


def generate_csv(results: list[dict]) -> str:
    """Generate CSV content matching the submission format."""
    output = io.StringIO()
    w = csv.writer(output)
    w.writerow(["candidate_id", "rank", "score", "reasoning"])
    for r in results:
        w.writerow([r["Candidate ID"], r["Rank"], f"{r['Score']:.4f}", r["Reasoning"]])
    return output.getvalue()


# ---------------------------------------------------------------------------
# Load sample data
# ---------------------------------------------------------------------------

SAMPLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "dataset", "sample_candidates.json")

def load_sample():
    with open(SAMPLE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Gradio interface
# ---------------------------------------------------------------------------

def run_ranker(jsonl_text: str | None, use_sample: bool) -> tuple:
    """Main Gradio handler: rank candidates and return results."""
    if use_sample or not jsonl_text or not jsonl_text.strip():
        candidates = load_sample()
        source = f"Sample dataset ({len(candidates)} candidates)"
    else:
        # Parse user-provided JSONL
        candidates = []
        for line in jsonl_text.strip().split("\n"):
            line = line.strip()
            if line:
                try:
                    candidates.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        if not candidates:
            # Try as JSON array
            try:
                candidates = json.loads(jsonl_text)
            except json.JSONDecodeError:
                return "❌ Could not parse input. Provide JSONL or JSON array.", "", ""
        source = f"Custom input ({len(candidates)} candidates)"

    results = rank_candidates(candidates)

    # Summary stats
    n_honeypot = sum(1 for r in results if r["Honeypot"] == "⚠️ YES")
    summary = (
        f"## Results: {source}\n\n"
        f"- **Candidates scored:** {len(candidates)}\n"
        f"- **Top results shown:** {len(results)}\n"
        f"- **Honeypots detected:** {n_honeypot}\n"
        f"- **Score range:** {results[0]['Score']:.4f} → {results[-1]['Score']:.4f}\n"
    )

    # Table for display
    table_data = [[r["Rank"], r["Candidate ID"], r["Title"], r["YOE"],
                    r["Score"], r["Honeypot"], r["Reasoning"][:120] + "..."
                    if len(r["Reasoning"]) > 120 else r["Reasoning"]]
                   for r in results]

    csv_content = generate_csv(results)

    return summary, table_data, csv_content


# Build the Gradio app
with gr.Blocks(
    title="Redrob Intelligent Candidate Ranker",
) as demo:
    gr.Markdown(
        """
        # 🎯 Redrob Intelligent Candidate Ranker
        ### Hybrid Retrieval + Rubric Re-Ranking for Senior AI Engineer Role

        This demo runs the **full ranking pipeline** on a sample of candidates:
        semantic recall → credibility-weighted skill matching → career trajectory
        analysis → behavioral availability scoring → honeypot detection → final ranking
        with fact-grounded reasoning.

        **Architecture:** TF-IDF semantic recall → 6-component rubric re-rank
        → JD-disqualifier penalties → availability multiplier → honeypot gate
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            use_sample = gr.Checkbox(
                label="Use built-in sample dataset (20 candidates)",
                value=True,
            )
            jsonl_input = gr.Textbox(
                label="Or paste JSONL / JSON array of candidates",
                placeholder='{"candidate_id": "CAND_0000001", "profile": {...}, ...}\n...',
                lines=5,
                visible=True,
            )
            run_btn = gr.Button("🚀 Run Ranker", variant="primary", size="lg")

        with gr.Column(scale=1):
            gr.Markdown(
                """
                ### Key Design Features
                - ✅ **Anti-keyword-stuffer:** credibility-weighted skills
                - ✅ **Honeypot gate:** arithmetic impossibility checks
                - ✅ **Plain-language fits:** semantic matching on career text
                - ✅ **Behavioral signals:** bounded availability multiplier
                - ✅ **JD disqualifiers:** 6 penalty categories
                - ⚡ **Runtime:** ~60s for 100K candidates on CPU
                """
            )

    summary_output = gr.Markdown(label="Summary")

    results_table = gr.Dataframe(
        headers=["Rank", "Candidate ID", "Title", "YOE", "Score", "Honeypot", "Reasoning"],
        label="Ranked Candidates",
        wrap=True,
    )

    csv_output = gr.Textbox(
        label="CSV Output (submission format)",
        lines=8,
    )

    run_btn.click(
        fn=run_ranker,
        inputs=[jsonl_input, use_sample],
        outputs=[summary_output, results_table, csv_output],
    )

    gr.Markdown(
        """
        ---
        ### How Scoring Works
        ```
        fit   = 0.30×semantic + 0.30×title_career + 0.18×skills + 0.12×experience + 0.05×education + 0.05×location
        fit'  = max(0, fit − penalties)     ← JD disqualifier penalties
        score = fit' × availability         ← behavioral multiplier [0.55, 1.05]
        score = 0 if honeypot              ← impossible profiles forced to zero
        ```

        **Penalties:** all-services career (-0.25), title-chasing (-0.12), management drift (-0.15),
        research-only (-0.20), off-domain primary (-0.15), LangChain-only (-0.15)

        Built for the Redrob Intelligent Candidate Discovery & Ranking Challenge.
        """
    )


if __name__ == "__main__":
    demo.launch(share=False)
