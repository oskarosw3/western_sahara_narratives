import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

RCP_BASE_URL = "https://inference.rcp.epfl.ch/v1"


# --------------------------------------------------------------------------- #
# Low-level call (your original function, split so it takes any messages)
# --------------------------------------------------------------------------- #
def _chat(messages, model, api_key, temperature=0, max_tokens=40000, timeout=600):
    request_body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if model == "GEMMA 4":
        request_body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        request_body["reasoning_effort"] = "low"
        request_body["chat_template_kwargs"] = {"reasoning_effort": "low"}

    response = requests.post(
        f"{RCP_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json=request_body,
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    return payload["choices"][0]["message"]["content"].strip(), payload.get("usage", {})


def analyse_edit_validity(text, system_prompt, model, api_key, temperature=0, max_tokens=40000):
    """Unchanged behaviour: one edit per request."""
    content, _ = _chat(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": text}],
        model, api_key, temperature, max_tokens, timeout=120,
    )
    return {"text": content}


# --------------------------------------------------------------------------- #
# Prompt building
# --------------------------------------------------------------------------- #
BATCH_INSTRUCTIONS = """
You will receive several edits, each starting with a header like "### EDIT <id>".
Judge every edit independently.

Answer ONLY with a JSON array, one object per edit, in the same order, e.g.
[{{"id": 0, "reason": "...", "label": "<label>"}}, {{"id": 1, "reason": "...", "label": "<label>"}}]
{label_rule}Do not skip any edit. Do not add text outside the JSON.
"""


def build_system_prompt(system_prompt, allowed_labels=None, examples=None):
    """Your system prompt + optional labelled examples + batch output format.

    examples: list of (edit_text, label) pairs, e.g. taken from your annotated data.
    """
    parts = [system_prompt.strip()]
    if examples:
        ex = "\n\n".join(f"Edit:\n{t}\nLabel: {l}" for t, l in examples)
        parts.append("Here are labelled examples:\n\n" + ex)
    label_rule = ""
    if allowed_labels:
        label_rule = f'"label" must be exactly one of: {", ".join(map(str, allowed_labels))}.\n'
    parts.append(BATCH_INSTRUCTIONS.format(label_rule=label_rule).strip())
    return "\n\n".join(parts)


def build_user_prompt(ids, texts):
    return "\n\n".join(f"### EDIT {i}\n{t}" for i, t in zip(ids, texts))


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_batch_response(content, expected_ids, allowed_labels=None):
    """Returns {id: result_dict}. Ignores unknown ids and invalid labels."""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S)       # reasoning blocks
    content = re.sub(r"```(?:json)?", "", content)                          # code fences
    start, end = content.find("["), content.rfind("]")
    if start == -1 or end == -1:
        return {}
    try:
        items = json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        return {}

    expected = {str(i): i for i in expected_ids}
    allowed = {str(l).lower(): l for l in allowed_labels} if allowed_labels else None
    out = {}
    for it in items:
        if not isinstance(it, dict) or str(it.get("id")) not in expected:
            continue
        label = it.get("label")
        if allowed is not None:
            label = allowed.get(str(label).strip().lower())
            if label is None:
                continue                      # invalid label -> treat as missing, will retry
        out[expected[str(it["id"])]] = {**it, "id": expected[str(it["id"])], "label": label}
    return out


# --------------------------------------------------------------------------- #
# One batch, with retries for missing items
# --------------------------------------------------------------------------- #
def label_batch(ids, texts, full_system_prompt, model, api_key,
                allowed_labels=None, max_retries=2, temperature=0, max_tokens=40000):
    todo = dict(zip(ids, texts))
    results, attempt = {}, 0
    while todo and attempt <= max_retries:
        try:
            content, _ = _chat(
                [{"role": "system", "content": full_system_prompt},
                 {"role": "user", "content": build_user_prompt(todo.keys(), todo.values())}],
                model, api_key, temperature, max_tokens,
            )
            got = parse_batch_response(content, list(todo), allowed_labels)
        except (requests.RequestException, KeyError) as e:
            print(f"batch {ids[0]}-{ids[-1]} attempt {attempt}: {e}")
            got = {}
            time.sleep(2 ** attempt)
        results.update(got)
        todo = {i: t for i, t in todo.items() if i not in got}
        attempt += 1
    for i in todo:                                 # still missing after retries
        results[i] = {"id": i, "label": None}
    return results


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def label_edits(edits, system_prompt, model, api_key, batch_size=40, max_workers=4,
                allowed_labels=None, examples=None, max_retries=2,
                temperature=0, max_tokens=40000,
                checkpoint_path=None, save_every=10):
    """Label many edits with the LLM, `batch_size` edits per request,
    `max_workers` requests in parallel.

    edits: list of strings or a pd.Series. Its index is the id, so use a stable,
           unique index (the same one every time you run the pipeline).
    checkpoint_path: CSV file. Labels are saved every `save_every` batches and when
           the run stops; on restart, ids that already have a valid label are
           skipped. One file can be shared across several calls (e.g. one per language).
    Returns a DataFrame indexed like `edits` with columns 'edit', 'label' (+ any
    extra fields the model returned, e.g. 'reason' if you ask for it).
    """
    s = edits if isinstance(edits, pd.Series) else pd.Series(list(edits))
    if not s.index.is_unique:
        raise ValueError("The index of `edits` is used as the id and must be unique.")
    keys = [str(i) for i in s.index]                # persistent ids (your df index)
    texts = s.astype(str).tolist()
    full_prompt = build_system_prompt(system_prompt, allowed_labels, examples)

    # --- resume: skip ids that already have a valid label in the checkpoint ---
    store = _load_checkpoint(checkpoint_path)       # {id: row dict}, all runs/languages
    done = {k for k, row in store.items() if pd.notna(row.get("label"))}
    todo = [p for p, k in enumerate(keys) if k not in done]
    print(f"{len(keys) - len(todo)} already labelled, {len(todo)} to label")

    # inside the prompt, edits are numbered by their position in `edits`
    batches = [(todo[i:i + batch_size], [texts[p] for p in todo[i:i + batch_size]])
               for i in range(0, len(todo), batch_size)]
    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = [pool.submit(label_batch, b_pos, b_texts, full_prompt, model, api_key,
                               allowed_labels, max_retries, temperature, max_tokens)
                   for b_pos, b_texts in batches]
        for n, f in enumerate(as_completed(futures), 1):
            for pos, r in f.result().items():
                store[keys[pos]] = {**r, "id": keys[pos], "edit": texts[pos]}
            print(f"{n}/{len(batches)} batches done")
            if checkpoint_path and n % save_every == 0:
                _save_checkpoint(checkpoint_path, store)
                print(f"  checkpoint saved ({len(store)} rows) -> {checkpoint_path}")
    finally:                                        # also runs on errors / Ctrl-C
        if checkpoint_path and batches:
            _save_checkpoint(checkpoint_path, store)
        pool.shutdown(wait=False, cancel_futures=True)

    rows = [store.get(k, {"id": k, "edit": texts[p], "label": None}) for p, k in enumerate(keys)]
    out = pd.DataFrame(rows).drop(columns="id")
    out = out[["edit", "label"] + [c for c in out.columns if c not in ("edit", "label")]]
    out.index = s.index
    n_missing = out["label"].isna().sum()
    if n_missing:
        print(f"WARNING: {n_missing} edits got no valid label (they will be retried on the next run)")
    return out


# --------------------------------------------------------------------------- #
# Checkpointing
# --------------------------------------------------------------------------- #
def _load_checkpoint(path):
    if not path or not os.path.exists(path):
        return {}
    cp = pd.read_csv(path, dtype={"id": str})
    return {row["id"]: row for row in cp.to_dict("records")}


def _save_checkpoint(path, store):
    tmp = f"{path}.tmp"                             # write then rename: no half-written file
    pd.DataFrame(list(store.values())).to_csv(tmp, index=False)
    os.replace(tmp, path)
