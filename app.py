"""
Demo: type a scientific claim, see the retrieved abstracts and a cited verdict.

    python app.py        # then open http://127.0.0.1:7860

Gradio, because it gives a shareable web UI for a Python function with
streaming output in ~100 lines, and the same file runs on Hugging Face Spaces.
One GPU, so one request runs at a time (concurrency_limit=1); others queue.
"""
import html
import os
import re

import gradio as gr

from pipeline import FactChecker

# Picked at random from the test claims (one or two per gold label), not cherry-picked:
# the model gets 1382 and 72 wrong (it answers SUPPORT), which is shown, not hidden.
EXAMPLES = [
    ["In adult tissue, most T cells are memory T cells.", "SUPPORT"],
    ["Smc5/6 engagment drives the activation of SUMO E3 ligase Mms21 by ATP-dependent remolding.", "SUPPORT"],
    ["aPKCz causes tumour enhancement by affecting glutamine metabolism.", "CONTRADICT"],
    ["Albendazole is used to treat lymphatic filariasis.", "NOT ENOUGH INFO"],
    ["Activator-inhibitor pairs are provided dorsally by Admpchordin.", "NOT ENOUGH INFO"],
]
COLORS = {"SUPPORT": "#1a7f37", "CONTRADICT": "#cf222e", "NOT ENOUGH INFO": "#6e7781"}

fc = FactChecker()


def verdict_html(verdict, pending=False):
    if verdict is None:
        label, color = ("Reading the abstracts…" if pending else "No verdict"), "#6e7781"
    else:
        label, color = verdict, COLORS[verdict]
    return (f'<div style="display:inline-block;padding:6px 14px;border-radius:999px;'
            f'background:{color};color:#fff;font-weight:600;font-size:1.05em">{label}</div>')


def abstracts_html(docs, abstracts, cited=()):
    parts = []
    for i, (d, (title, text)) in enumerate(zip(docs, abstracts), 1):
        tag = (' <span style="background:#ddf4ff;color:#0550ae;padding:1px 8px;border-radius:999px;'
               'font-size:0.8em">cited</span>') if d in cited else ""
        parts.append(f"<details {'open' if d in cited else ''} style='margin-bottom:10px'>"
                     f"<summary><b>[{i}]</b> {html.escape(title)}{tag} "
                     f"<span style='opacity:0.6;font-size:0.85em'>corpus id {d}</span></summary>"
                     f"<p style='margin:6px 0 0 0;line-height:1.45'>{html.escape(text)}</p></details>")
    return "".join(parts)


def explanation_md(text):
    m = re.search(r"EXPLANATION:\s*(.*)", text, re.S | re.I)
    body = m.group(1) if m else ""
    return re.sub(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", r"**[\1]**", body) or "…"


def run(claim):
    claim = (claim or "").strip()
    if not claim:
        yield verdict_html(None), "Type a claim first.", "", ""
        return
    for s in fc.check(claim):
        if not s["done"]:
            v = re.search(r"VERDICT:\s*\**\s*(SUPPORT|CONTRADICT|NOT ENOUGH INFO)", s["text"], re.I)
            yield (verdict_html(v.group(1).upper() if v else None, pending=True), explanation_md(s["text"]),
                   abstracts_html(s["docs"], s["abstracts"]),
                   f"retrieval {s['retrieve_seconds'] * 1000:.0f} ms · generating…")
        else:
            note = ""
            if s["verdict"] in ("SUPPORT", "CONTRADICT") and not s["cited"]:
                note = "\n\n*No abstract cited: treat this verdict with caution.*"
            yield (verdict_html(s["verdict"]), explanation_md(s["text"]) + note,
                   abstracts_html(s["docs"], s["abstracts"], s["cited"]),
                   f"retrieval {s['retrieve_seconds'] * 1000:.0f} ms · generation {s['generate_seconds']:.1f} s · "
                   f"BM25 + bge-base hybrid, top-{fc.k} abstracts · Qwen3-4B-Instruct (4-bit NF4)")


def run_example(claim, _gold):
    yield from run(claim)


with gr.Blocks(title="SciFact claim checker") as demo:
    gr.Markdown("# Scientific claim checker\n"
                "Retrieves the most relevant of 5,183 SciFact abstracts and asks a local 4B model whether they "
                "**support** or **contradict** the claim. Verdict accuracy on the 300 SciFact test claims: 74.7%. "
                "Research demo, not medical advice.")
    with gr.Row():
        claim = gr.Textbox(label="Claim", placeholder="e.g. Vitamin D supplementation reduces fracture risk.",
                           lines=1, scale=5)  # single line: Enter submits
        button = gr.Button("Check", variant="primary", scale=1)
    gold = gr.Textbox(label="SciFact gold label (examples only)", interactive=False, visible=False)
    verdict = gr.HTML(verdict_html(None), render=False)
    explanation = gr.Markdown(render=False)
    status = gr.Markdown(render=False)
    abstracts = gr.HTML(render=False)
    # run_on_click: clicking an example fills the box AND runs it, so there's no race
    # between the box being filled and a separate click on "Check".
    gr.Examples(EXAMPLES, inputs=[claim, gold], outputs=[verdict, explanation, abstracts, status],
                fn=run_example, run_on_click=True, cache_examples=False,
                label="Test-set examples (gold label shown; the model is wrong on two). Click to run.")
    verdict.render()
    explanation.render()
    status.render()
    gr.Markdown("### Retrieved abstracts")
    abstracts.render()
    for trigger in (button.click, claim.submit):
        trigger(run, inputs=claim, outputs=[verdict, explanation, abstracts, status], concurrency_limit=1)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)))
