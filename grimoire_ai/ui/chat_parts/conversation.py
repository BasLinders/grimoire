"""Chat turn streaming, query-based generation hints, and conversation reset/staging."""

from typing import Generator

import gradio as gr

from grimoire_ai.ui.chat_adapter import history_to_messages


_FACTUAL_PREFIXES = ("what", "how many", "list", "when", "define")
_CREATIVE_PREFIXES = ("write", "create", "design", "imagine")


def _starts_with_word(text: str, phrase: str) -> bool:
    """Return True when *text* starts with *phrase* as a whole word/phrase.

    Prevents prefix false-positives: "list" must not match "listen", "listless";
    "define" must not match "definitely"; "what" must not match "whatever".
    """
    if not text.startswith(phrase):
        return False
    rest = text[len(phrase):]
    return not rest or not rest[0].isalpha()


def _query_gen_hints(query: str, temperature: float, max_new_tokens: int, adaptive_temperature: bool):
    """Adjust temperature and max_new_tokens based on simple query heuristics.

    Temperature hints (skipped when adaptive_temperature is True):
      - Factual opener  → cap temperature at 0.5   (min — don't raise it if already lower)
      - Creative opener → floor temperature at 0.9  (max — don't lower it if already higher)

    Token-budget hints (word-count approximation for speed):
      - Short query < 10 words  → floor max_new_tokens at 256 (ensure room to answer)
      - Long query  > 50 words  → cap max_new_tokens at 128   (concise focused answer)
    """
    query = (query or "")
    q = query.strip().lower()
    word_count = len(q.split())

    if not adaptive_temperature:
        if any(_starts_with_word(q, p) for p in _FACTUAL_PREFIXES):
            temperature = min(temperature, 0.5)
        elif any(_starts_with_word(q, p) for p in _CREATIVE_PREFIXES):
            temperature = max(temperature, 0.9)

    if word_count < 10:
        max_new_tokens = max(max_new_tokens, 256)
    elif word_count > 50:
        max_new_tokens = min(max_new_tokens, 128)

    return temperature, max_new_tokens


def _turn_gen_config(
    base,
    temperature: float,
    top_k: int,
    top_p: float,
    max_new_tokens: int,
    adaptive_temperature: bool,
    loop_guard_enabled: bool,
):
    """The ``GenerationConfig`` for one chat turn.

    Starts from *base*, the loaded engine's own config (an agent's
    ``gen_config`` from ``agents.json``, or the defaults for a manually
    loaded checkpoint), and overrides only what the sidebar controls. Every
    other field, such as ``repetition_penalty``, keeps the engine's value.

    The loop-guard checkbox turns the guard on or off. On, it keeps the
    engine's own loop settings when the engine has the guard enabled
    (Saga's ``max_period`` 16 and ``template_match_ratio`` 0.6, say), and
    otherwise uses ``RepetitionLoopGuard``'s defaults: 3 repeats, the
    config's ``max_period`` (4 by default).
    """
    from dataclasses import replace

    from grimoire_ai.llm.inference.sampler import GenerationConfig

    base = base if base is not None else GenerationConfig()
    if loop_guard_enabled:
        loop_guard_max_repeats = base.loop_guard_max_repeats or 3
    else:
        loop_guard_max_repeats = 0
    return replace(
        base,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        adaptive_temperature=adaptive_temperature,
        loop_guard_max_repeats=loop_guard_max_repeats,
    )


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

def chat(
    query: str,
    engine_state,
    conv_state,
    temperature: float,
    top_k: int,
    top_p: float,
    max_new_tokens: int,
    adaptive_temperature: bool = False,
    loop_guard_enabled: bool = False,
) -> Generator[tuple[list[dict], object, str, str], None, None]:
    """Stream a response token-by-token, updating the Chatbot transcript.

    Yields ``(messages, conv_state, routing_label, query_box_value)`` --
    ``messages`` is the full transcript so far (oldest-first, in
    ``gr.Chatbot``'s message-dict format), including the in-progress
    assistant reply. The query box is left unchanged (``gr.update()``)
    while streaming and cleared only on the final yield, once the turn is
    actually recorded in ``conv_state``.
    """
    if engine_state is None:
        messages = history_to_messages(conv_state.history) if conv_state is not None else []
        messages.append({"role": "assistant", "content": "No model loaded. Use the Load button first."})
        yield messages, conv_state, "", gr.update()
        return
    from grimoire_ai.state.conversation import ConversationState
    temperature, max_new_tokens = _query_gen_hints(
        query, temperature, max_new_tokens, adaptive_temperature
    )
    gen_config = _turn_gen_config(
        getattr(engine_state, "gen_config", None),
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        adaptive_temperature=adaptive_temperature,
        loop_guard_enabled=loop_guard_enabled,
    )
    if conv_state is None:
        conv_state = ConversationState()
    # Computed once, before the loop -- add_turn() only fires after
    # chat_stream() is fully exhausted, so this correctly excludes the
    # in-flight turn from every intermediate yield.
    base_messages = history_to_messages(conv_state.history)
    last_partial = ""
    for partial in engine_state.chat_stream(query, conv_state, gen_config=gen_config):
        last_partial = partial
        yield (
            base_messages + [
                {"role": "user", "content": query},
                {"role": "assistant", "content": partial},
            ],
            conv_state,
            gr.update(),  # preserve previous routing label during streaming
            gr.update(),  # leave the query box alone until the turn completes
        )
    routing_info = ""
    if hasattr(engine_state, "last_route") and engine_state.last_route[0]:
        key, score = engine_state.last_route
        routing_info = f"↳ {key}  ·  {score:.3f}"
    final_messages = base_messages + [
        {"role": "user", "content": query},
        {"role": "assistant", "content": last_partial},
    ]
    yield final_messages, conv_state, routing_info, ""


def clear_conversation(conv_state) -> tuple[object, list]:
    """Reset the conversation history."""
    from grimoire_ai.state.conversation import ConversationState
    if conv_state is not None:
        conv_state.clear()
    else:
        conv_state = ConversationState()
    return conv_state, []


def stage_exchange(conv_state) -> tuple[str, str]:
    """Copy the most recent chat exchange into the editable staging fields.

    Reads the last recorded ``Turn`` directly rather than parsing the
    rendered ``Chatbot`` messages back out -- simpler, and immune to
    accidentally grabbing an in-flight partial reply mid-stream.
    """
    if conv_state is None or not conv_state.history:
        return "", ""
    last_turn = conv_state.history[-1]
    return last_turn.user, last_turn.assistant
