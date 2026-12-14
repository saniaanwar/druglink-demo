"""DrugLink demo: what PubMed sentences say about two drugs."""
from collections import Counter

import gradio as gr
import requests

from model import MODEL_ID, classify
from pubmed import find_sentences


def highlight(sentence, e1, e2):
    return (sentence[:e1[0]] + "**" + sentence[e1[0]:e1[1]] + "**"
            + sentence[e1[1]:e2[0]] + "**" + sentence[e2[0]:e2[1]] + "**"
            + sentence[e2[1]:])


def check(drug1, drug2):
    drug1, drug2 = drug1.strip(), drug2.strip()
    if not drug1 or not drug2:
        return "Enter two drug names."
    if drug1.lower() == drug2.lower():
        return "Enter two different drugs."
    try:
        hits = find_sentences(drug1, drug2)
    except requests.RequestException:
        return "Couldn't reach PubMed. Try again in a moment."
    if not hits:
        return f"No PubMed sentences found that mention both **{drug1}** and **{drug2}**."

    preds = classify(hits)
    counts = Counter(p["label"] for p in preds)
    summary = ", ".join(f"{n} {label}" for label, n in counts.most_common())
    lines = [f"### {len(hits)} sentences found: {summary}", ""]
    if not MODEL_ID:
        lines.insert(0, "*Dummy predictions: model not connected yet.*\n")
    for h, p in zip(hits, preds):
        lines.append(f"- **{p['label']}** ({p['confidence']:.0%}): "
                     f"{highlight(h['sentence'], h['e1_span'], h['e2_span'])} "
                     f"[PubMed {h['pmid']}]({h['url']})")
    return "\n".join(lines)


with gr.Blocks(title="DrugLink") as demo:
    gr.Markdown("# DrugLink\nSee what PubMed abstracts say about how two drugs interact. "
                "Each sentence is labeled by a fine-tuned PubMedBERT model: "
                "**mechanism**, **effect**, **advise**, **int**, or **none**.\n\n"
                "*Research demo, not medical advice.*")
    with gr.Row():
        d1 = gr.Textbox(label="Drug 1", placeholder="warfarin")
        d2 = gr.Textbox(label="Drug 2", placeholder="aspirin")
    btn = gr.Button("Check", variant="primary")
    out = gr.Markdown()
    btn.click(check, [d1, d2], out)
    gr.Examples([["warfarin", "aspirin"], ["ketoconazole", "midazolam"]], [d1, d2])
    gr.Markdown("**About the model:** PubMedBERT fine-tuned on the DDI 2013 corpus. "
                "Test micro-F1 0.83 over the four interaction types. "
                "It judges what each sentence says, not whether an interaction is real.")

if __name__ == "__main__":
    demo.launch()