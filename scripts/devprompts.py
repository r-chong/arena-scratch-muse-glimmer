"""Build development prompts for correctness and latency work.

Math prompts come from the pinned GSM8K ``main``/``train`` development split
named in the protocol.  The other three categories are synthesized locally at
representative lengths, because the scored datasets are held out from the arm.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

GSM8K_TRAIN = (
    "https://huggingface.co/datasets/openai/gsm8k/resolve/"
    "740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet"
)

TOOLS = [
    {"name": "get_weather", "description": "Current conditions for a city.",
     "parameters": {"type": "object", "properties": {
         "city": {"type": "string"}, "units": {"type": "string", "enum": ["c", "f"]}},
         "required": ["city"]}},
    {"name": "search_flights", "description": "Find flights between two airports.",
     "parameters": {"type": "object", "properties": {
         "origin": {"type": "string"}, "destination": {"type": "string"},
         "date": {"type": "string"}, "passengers": {"type": "integer"}},
         "required": ["origin", "destination", "date"]}},
    {"name": "create_invoice", "description": "Raise an invoice for a customer.",
     "parameters": {"type": "object", "properties": {
         "customer_id": {"type": "string"}, "amount_cents": {"type": "integer"},
         "currency": {"type": "string"}, "due_date": {"type": "string"},
         "line_items": {"type": "array", "items": {"type": "string"}}},
         "required": ["customer_id", "amount_cents"]}},
]

FUNCTION_ASKS = [
    "What's the weather in Lisbon in celsius?",
    "Book two seats from SFO to NRT on 2026-12-14.",
    "Invoice customer c-8821 for 45900 cents, due January 9th.",
    "Is it warmer in Oslo or Helsinki right now?",
    "Find me a flight from LHR to JFK next Tuesday for three people.",
]

CHAT_ASKS = [
    "Explain why bloom filters trade memory for false positives, with an example.",
    "Draft a short, warm note declining a conference invitation.",
    "What changed in CPU cache hierarchies between 2010 and 2025?",
    "Help me name a library that schedules background jobs. Give me six options.",
    "Summarize the tradeoffs between optimistic and pessimistic locking.",
]

FILLER = (
    "The engineering notebook records every measurement taken on the test bench, "
    "including the ambient temperature, the supply voltage and the serial number "
    "of each instrument used during the run. "
)


def _gsm8k_questions(cache_dir: Path, limit: int) -> list[str]:
    """Read questions from the pinned GSM8K train parquet, downloading once."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "gsm8k-main-train.parquet"
    if not target.is_file():
        import urllib.request

        with urllib.request.urlopen(GSM8K_TRAIN, timeout=120) as response:
            target.write_bytes(response.read())
    questions = _read_parquet_column(target, "question")
    return questions[:limit]


def _read_parquet_column(path: Path, column: str) -> list[str]:
    try:
        import pyarrow.parquet as pq

        return [str(v) for v in pq.read_table(path)[column].to_pylist()]
    except ImportError:
        pass
    # Minimal fallback: pull plain strings out of the uncompressed pages.
    import re

    blob = path.read_bytes()
    found = re.findall(rb"[ -~\n]{40,600}", blob)
    out = []
    for chunk in found:
        text = chunk.decode("ascii", "ignore").strip()
        if text.endswith("?") and len(text) > 60:
            out.append(text)
    return out


def _render(tokenizer, messages, tools=None) -> list[int]:
    """Render one conversation the way the host does: template, then tokenize.

    The chat template emits its own begin-of-text marker, so the encode step
    adds no special tokens -- matching the grader, which sends token IDs.
    """
    text = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True)
    if not isinstance(text, str):
        text = text[0]
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    while ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(t) for t in ids]


def build(tokenizer, cache_dir: Path, count: int = 48, seed: int = 7) -> list[dict]:
    """Return development requests mirroring the scored category mix."""
    rng = random.Random(seed)
    try:
        math_questions = _gsm8k_questions(cache_dir, 400)
    except Exception:
        math_questions = []
    if not math_questions:
        math_questions = [
            "A robe takes 2 bolts of blue fiber and half that much white fiber. "
            "How many bolts in total does it take?",
            "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes "
            "of babysitting. How much did she earn?",
        ]
    quotas = {"function": round(count * 0.60), "chat": round(count * 0.18),
              "math": round(count * 0.12), "long": max(1, round(count * 0.10))}
    requests: list[dict] = []
    for category, quota in quotas.items():
        for index in range(quota):
            rid = f"dev-{category}-{index}"
            if category == "function":
                tools = rng.sample(TOOLS, k=rng.randint(1, len(TOOLS)))
                messages = [{"role": "user", "content": rng.choice(FUNCTION_ASKS)}]
                ids = _render(tokenizer, messages, tools)
                max_tokens = rng.choice([24, 40, 64, 96])
            elif category == "chat":
                messages = [{"role": "user", "content": rng.choice(CHAT_ASKS)}]
                ids = _render(tokenizer, messages)
                max_tokens = rng.choice([128, 192, 256, 320])
            elif category == "math":
                question = math_questions[(index * 17 + 3) % len(math_questions)]
                messages = [{"role": "user", "content": question}]
                ids = _render(tokenizer, messages)
                max_tokens = rng.choice([128, 192, 256])
            else:
                turns = rng.randint(3, 6)
                messages = []
                for turn in range(turns):
                    body = FILLER * rng.randint(18, 60)
                    messages.append({"role": "user",
                                     "content": f"Document {turn}:\n{body}\nNoted?"})
                    if turn < turns - 1:
                        messages.append({"role": "assistant", "content": "Noted."})
                messages.append({"role": "user",
                                 "content": "Which document number mentioned the serial number first?"})
                ids = _render(tokenizer, messages)
                max_tokens = rng.choice([48, 96, 160])
            requests.append({"id": rid, "category": category,
                             "prompt_token_ids": list(ids),
                             "max_tokens": int(max_tokens)})
    rng.shuffle(requests)
    for index, item in enumerate(requests):
        item["index"] = index
    return requests


def digest(requests: list[dict]) -> str:
    payload = json.dumps([[r["id"], r["prompt_token_ids"], r["max_tokens"]]
                          for r in requests], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()
