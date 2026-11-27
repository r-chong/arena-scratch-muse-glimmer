"""Check this engine's drafted blocks against the reference assistant model.

Runs the pinned ``MuseGlimmerAssistantModel`` the way the reference candidate
generator does -- target hidden states at ``target_layer_ids`` for the whole
confirmed prefix, the anchor plus mask tokens as the block, the target's
embedding table with its normalization bypassed, and the target's ``lm_head``
on slots ``1..block_size-1`` -- and compares the tokens it proposes with the
ones this engine proposed for the same prefix.

This is the only check that can see a subtly wrong drafter: drafted tokens
never reach the output, so a wrong drafter costs speed, not correctness, and
the token gate cannot detect it.
"""

from __future__ import annotations

import time


def run(checkpoint: str, drafter: str, records: list[dict]) -> dict:
    import torch
    from transformers import (MuseGlimmerAssistantModel,
                              MuseGlimmerForConditionalGeneration)
    from transformers.cache_utils import DFlashCache

    device = torch.device("cuda:0")
    started = time.time()
    target = MuseGlimmerForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map={"": str(device)},
        local_files_only=True).eval()
    assistant = MuseGlimmerAssistantModel.from_pretrained(
        drafter, dtype=torch.bfloat16, device_map={"": str(device)},
        local_files_only=True).eval()
    load_seconds = round(time.time() - started, 1)

    config = assistant.config
    layers = list(config.target_layer_ids)
    block = int(config.block_size)
    mask_id = int(config.mask_token_id)
    embeddings = target.get_input_embeddings()
    lm_head = target.get_output_embeddings()

    rows = []
    total = agree = first_divergence_sum = 0
    with torch.inference_mode():
        for record in records:
            for item in record["blocks"]:
                prefix = torch.tensor([item["prefix"]], dtype=torch.long, device=device)
                anchor_position = int(item["anchor_position"])
                # The prefix ends with the anchor, which the target has not
                # processed yet; its context is everything before it.
                context_ids = prefix[:, :anchor_position]
                out = target(input_ids=context_ids, use_cache=False,
                             output_hidden_states=layers, logits_to_keep=1)
                context = torch.cat([out.hidden_states[i] for i in layers], dim=-1)

                noise_ids = torch.tensor(
                    [[int(item["anchor"])] + [mask_id] * (block - 1)],
                    dtype=torch.long, device=device)
                embed_norm = getattr(embeddings, "embed_norm", None)
                if embed_norm is None:
                    noise = embeddings(noise_ids)
                else:
                    try:
                        embeddings.embed_norm = torch.nn.Identity()
                        noise = embeddings(noise_ids)
                    finally:
                        embeddings.embed_norm = embed_norm

                positions = torch.arange(anchor_position + block, device=device)[None, :]
                # The queries are the block alone while the keys span the
                # context as well, so the cache has to be told how many context
                # states the attention will prepend -- otherwise the mask is
                # built for 16 keys instead of all of them.
                cache = DFlashCache(config=config)
                cache.activate_past_recording()
                cache.set_previous_accepted_tokens(context.shape[1])
                mask = torch.ones((1, anchor_position + block), dtype=torch.long,
                                  device=device)
                result = assistant(noise_embeds=noise, context_hidden_states=context,
                                   position_ids=positions, attention_mask=mask,
                                   past_key_values=cache)
                logits = lm_head(result.last_hidden_state[:, 1:])
                expected = logits.argmax(dim=-1)[0].tolist()
                served = [int(t) for t in item["drafted"]]
                reference = [int(t) for t in expected[:len(served)]]
                matches = sum(1 for a, b in zip(served, reference) if a == b)
                diverge = next((i for i, (a, b) in enumerate(zip(served, reference))
                                if a != b), len(served))
                rows.append({"id": record["id"], "category": record.get("category"),
                             "prompt_tokens": len(record["prompt_token_ids"]),
                             "anchor_position": anchor_position,
                             "drafted": served, "reference": reference,
                             "matches": matches, "of": len(served),
                             "first_divergence": diverge})
                total += len(served)
                agree += matches
                first_divergence_sum += diverge
                print(f"{record['id']} @{anchor_position}: {matches}/{len(served)} "
                      f"identical, first divergence at {diverge}", flush=True)

    blocks = len(rows)
    return {
        "load_seconds": load_seconds,
        "blocks": blocks,
        "draft_tokens": total,
        "identical_tokens": agree,
        "identical_fraction": round(agree / total, 6) if total else None,
        "exact_blocks": sum(1 for r in rows if r["matches"] == r["of"]),
        "mean_first_divergence": round(first_divergence_sum / blocks, 3) if blocks else None,
        "rows": rows,
    }
