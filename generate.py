"""
Answer generation: a local open LLM reads the claim plus the top-k retrieved
abstracts and returns a verdict with a cited explanation.

    claim + [1] abstract, [2] abstract, ...  ->  LLM  ->  VERDICT: CONTRADICT
                                                          EXPLANATION: ... [2].

Design choices:
- Abstracts are numbered [1]..[k] in the prompt, and citations are mapped back
  to corpus ids afterwards. Small models copy "[2]" reliably; they garble
  8-digit ids like "[43385013]".
- A fixed plain-text format (two labelled lines) instead of JSON: fewer ways
  to break (quotes, escaping, trailing commas), and easy to parse with a regex.
- Greedy decoding: the same input always gives the same answer, so the
  evaluation is reproducible and differences between runs come from the
  change being tested, not from sampling noise.
"""
import re
import time
from threading import Thread

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer

GENERATORS = {
    # 1.7B parameters in bf16: ~3.4 GB of weights.
    "qwen3-1.7b": dict(name="Qwen/Qwen3-1.7B", quant=None),
    # 4B parameters squeezed to 4-bit NF4: ~2.6 GB of weights.
    "qwen3-4b-nf4": dict(name="Qwen/Qwen3-4B-Instruct-2507", quant="nf4"),
}
VERDICTS = ("SUPPORT", "CONTRADICT", "NOT ENOUGH INFO")

PROMPTS = {
    # v1: first draft. 60-claim train sample: accuracy 0.733, macro-F1 0.731.
    "v1": """You are a careful scientific fact-checker. You get a claim and a few numbered abstracts.
Using ONLY these abstracts (not your own knowledge), decide whether they SUPPORT the claim,
CONTRADICT it, or give NOT ENOUGH INFO to decide. Most abstracts will be about related topics;
only use the ones that directly address the claim.

Answer in exactly this format:
VERDICT: <SUPPORT | CONTRADICT | NOT ENOUGH INFO>
EXPLANATION: <1-2 sentences. End every sentence with the number of the abstract it relies on, like [2]. For NOT ENOUGH INFO, say briefly what is missing.>""",
    # v2: says what counts as evidence, so paraphrases and close numbers aren't rejected.
    # Train sample: accuracy 0.767, macro-F1 0.770 (CONTRADICT F1 0.741 -> 0.867). Chosen for test.
    "v2": """You are a scientific fact-checker. You get a claim and a few numbered abstracts.
Using ONLY these abstracts (not your own knowledge), decide:
- SUPPORT: an abstract reports a finding that agrees with the claim. The wording does not need to
  match: paraphrases, synonyms and equivalent numbers (e.g. 1 in 2000 = 500 per million) count.
- CONTRADICT: an abstract reports a finding that disagrees with the claim (opposite effect,
  no effect, or a clearly different number).
- NOT ENOUGH INFO: no abstract reports a finding about what the claim states.
Ignore abstracts that are only on a related topic.

Answer in exactly this format:
VERDICT: <SUPPORT | CONTRADICT | NOT ENOUGH INFO>
EXPLANATION: <1-2 sentences. End every sentence with the number of the abstract it relies on, like [2].>""",
}
DEFAULT_PROMPT = "v2"


SYSTEM_CLOSED_BOOK = """You are a careful scientific fact-checker. Using your own knowledge, decide whether the
scientific literature SUPPORTS the claim, CONTRADICTS it, or whether there is NOT ENOUGH INFO to decide.

Answer in exactly this format:
VERDICT: <SUPPORT | CONTRADICT | NOT ENOUGH INFO>
EXPLANATION: <1-2 sentences.>"""


def build_messages(claim, abstracts, prompt=DEFAULT_PROMPT):
    """abstracts: list of (title, text) in retrieval order; empty = closed-book baseline (no retrieval)."""
    if not abstracts:
        return [{"role": "system", "content": SYSTEM_CLOSED_BOOK},
                {"role": "user", "content": f"Claim: {claim}"}]
    blocks = "\n\n".join(f"[{i}] {title}. {text}" for i, (title, text) in enumerate(abstracts, 1))
    return [{"role": "system", "content": PROMPTS[prompt]},
            {"role": "user", "content": f"Claim: {claim}\n\nAbstracts:\n{blocks}"}]


def parse(output, doc_ids):
    """Raw model text -> verdict, explanation, cited corpus ids, invalid citation numbers."""
    m = re.search(r"VERDICT:\s*\**\s*(SUPPORT|CONTRADICT|NOT ENOUGH INFO)", output, re.I)
    verdict = m.group(1).upper() if m else None
    e = re.search(r"EXPLANATION:\s*(.*)", output, re.S | re.I)
    explanation = e.group(1).strip() if e else output.strip()
    numbers = [int(n) for group in re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", explanation)
               for n in re.split(r"[,;]", group)]
    cited, invalid = [], []
    for n in numbers:
        if 1 <= n <= len(doc_ids):
            if doc_ids[n - 1] not in cited:
                cited.append(doc_ids[n - 1])
        else:
            invalid.append(n)  # cites an abstract it was never shown
    return dict(verdict=verdict, explanation=explanation, cited=cited, invalid_citations=invalid)


class Generator:
    def __init__(self, key, device="cuda"):
        spec = GENERATORS[key]
        self.key = key
        self.tokenizer = AutoTokenizer.from_pretrained(spec["name"])
        self.tokenizer.padding_side = "left"  # decoder-only: pad on the left so every row ends at its prompt
        kwargs = dict(dtype=torch.bfloat16)
        if spec["quant"] == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",             # 16 levels spaced for normally-distributed weights
                bnb_4bit_compute_dtype=torch.bfloat16,  # weights unpacked to bf16 for each matmul
                bnb_4bit_use_double_quant=True)         # also quantise the per-block scales (~0.4 bits/param saved)
            kwargs["device_map"] = device
        self.model = AutoModelForCausalLM.from_pretrained(spec["name"], **kwargs)
        if spec["quant"] is None:
            self.model.to(device)
        self.model.eval()
        self.device = device

    def prompt_text(self, claim, abstracts, prompt=DEFAULT_PROMPT):
        return self.tokenizer.apply_chat_template(
            build_messages(claim, abstracts, prompt), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)  # Qwen3: no hidden <think> reasoning, answer directly

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens=128):
        """Batch of prompt strings -> (list of output strings, n generated tokens, seconds)."""
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        t0 = time.time()
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  temperature=None, top_p=None, top_k=None,
                                  pad_token_id=self.tokenizer.pad_token_id)
        if self.device == "cuda":
            torch.cuda.synchronize()
        seconds = time.time() - t0
        new = out[:, enc["input_ids"].shape[1]:]
        n_tokens = int((new != self.tokenizer.pad_token_id).sum())
        return self.tokenizer.batch_decode(new, skip_special_tokens=True), n_tokens, seconds

    def stream(self, prompt, max_new_tokens=256):
        """Yield the answer text so far, a few tokens at a time (for the demo UI).

        256 tokens rather than the evaluation's 128: the model sometimes writes 3+ sentences,
        and a cut-off explanation looks broken in a UI. (The verdict is on the first line, so
        the 128-token evaluation runs were never cut before the verdict.)

        generate() runs in a background thread and pushes decoded text into a
        TextIteratorStreamer; this generator reads from it as tokens arrive.
        Same greedy decoding as generate(), so the final text is identical."""
        enc = self.tokenizer([prompt], return_tensors="pt").to(self.device)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                      top_p=None, top_k=None, pad_token_id=self.tokenizer.pad_token_id, streamer=streamer)
        thread = Thread(target=torch.no_grad()(self.model.generate), kwargs=kwargs)
        thread.start()
        text = ""
        for piece in streamer:
            text += piece
            yield text
        thread.join()
