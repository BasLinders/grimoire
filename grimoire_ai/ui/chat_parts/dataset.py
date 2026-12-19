"""Dataset builder: collect chat exchanges as prompt/response pairs and export JSONL."""

import json
from pathlib import Path


def _dataset_preview(pairs: list[dict]) -> str:
    """Render the last three saved pairs as readable text."""
    if not pairs:
        return ""
    lines = []
    for p in pairs[-3:]:
        lines.append(f"prompt:   {p['prompt']}")
        lines.append(f"response: {p['response']}")
        lines.append("")
    return "\n".join(lines).rstrip()


def add_to_dataset(
    prompt: str,
    response: str,
    pairs: list[dict],
) -> tuple[list[dict], str, str, str, str]:
    """Append the staged pair to the dataset and clear the staging fields."""
    prompt = prompt.strip()
    response = response.strip()
    if not prompt or not response:
        return pairs, _dataset_label(pairs), _dataset_preview(pairs), prompt, response
    pairs = pairs + [{"prompt": prompt, "response": response}]
    return pairs, _dataset_label(pairs), _dataset_preview(pairs), "", ""


def remove_last_pair(pairs: list[dict]) -> tuple[list[dict], str, str]:
    """Remove the most recently added pair."""
    pairs = pairs[:-1] if pairs else pairs
    return pairs, _dataset_label(pairs), _dataset_preview(pairs)


def load_dataset(path: str) -> tuple[list[dict], str, str, str]:
    """Load an existing JSONL file into session state."""
    path = path.strip() or "data/finetune/conversations.jsonl"
    p = Path(path)
    if not p.exists():
        return [], _dataset_label([]), "", f"File not found: {path}"
    pairs = []
    skipped = 0
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "prompt" in obj and "response" in obj:
                    pairs.append({"prompt": obj["prompt"], "response": obj["response"]})
                else:
                    skipped += 1
            except json.JSONDecodeError:
                skipped += 1
    msg = f"Loaded {len(pairs)} pair(s) from {p}"
    if skipped:
        msg += f" ({skipped} invalid line(s) skipped)"
    return pairs, _dataset_label(pairs), _dataset_preview(pairs), msg


def export_dataset(pairs: list[dict], path: str, overwrite: bool) -> str:
    """Append (or overwrite) pairs to a JSONL file."""
    if not pairs:
        return "Nothing to export — add some pairs first."
    path = path.strip() or "data/finetune/conversations.jsonl"
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "a"
    with out.open(mode, encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    action = "Overwrote" if overwrite else "Appended"
    return f"{action} {len(pairs)} pair(s) to {out}"


def clear_dataset() -> tuple[list, str, str]:
    """Wipe all saved pairs."""
    return [], _dataset_label([]), ""


def _dataset_label(pairs: list[dict]) -> str:
    n = len(pairs)
    return f"{n} pair{'s' if n != 1 else ''} saved"
