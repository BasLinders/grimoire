"""Grimoire chat UI.

A dedicated, single-purpose Gradio app for talking to a loaded model.
Deliberately separate from ``grimoire_ai.ui.train_app`` (Preprocess/Pre-train/
Fine-tune/Scale/Evaluate/Ingest/Corpus) — chat needs to be unambiguous: the
transcript scrolling in the upper part of the screen, the input pinned at
the bottom, nothing else competing for attention. All the loading and
generation settings live in a collapsible sidebar instead of being stacked
above the conversation.

Message format
---------------
``gr.Chatbot`` on the installed Gradio version only accepts the OpenAI-style
messages format (``list[{"role": "user"/"assistant", "content": ...}]``) —
the older tuples format is fully removed. ``ConversationState`` (in
``grimoire_ai.state.conversation``) has no notion of this shape; the
adapter in ``grimoire_ai.ui.chat_adapter`` bridges the two.

Usage
-----
    python -m grimoire_ai.ui.chat_app
    # then open http://localhost:7861
"""

import os

import gradio as gr

from grimoire_ai.ui.chat_parts.conversation import chat, clear_conversation, stage_exchange
from grimoire_ai.ui.chat_parts.dataset import (
    add_to_dataset,
    clear_dataset,
    export_dataset,
    load_dataset,
    remove_last_pair,
)
from grimoire_ai.ui.chat_parts.loading import (
    _load_agent_names,
    _preview_agent_config,
    _refresh_lora_choices,
    load_agent,
    load_engine,
)
from grimoire_ai.ui.shared import (
    _CSS,
    _ENCODER_CHOICES,
    _RERANKER_CHOICES,
    _THEME,
    _detect_device_profile,
    _scan_files,
    _scan_subdirs,
    add_header,
)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def build_chat_app() -> gr.Blocks:
    """Assemble and return the chat Gradio Blocks app."""
    _ckpts_all    = _scan_files("checkpoints/", "*.pt", recursive=True)
    _corpus_dirs  = _scan_subdirs("data/corpus/")
    _lora_choices = _scan_files("checkpoints/", "*.lora", recursive=True)
    _dp = _detect_device_profile()

    with gr.Blocks(title="Grimoire Chat", fill_height=True) as app:
        add_header()

        engine_state = gr.State(value=None)
        conv_state   = gr.State(value=None)

        with gr.Sidebar(label="Chat settings", open=True):
            gr.Markdown(
                "Select a named agent **or** load any checkpoint manually. "
                "Conversation history is maintained automatically."
            )

            # ---- Shared retrieval config (used by both agent and manual load)
            with gr.Accordion("Retrieval configuration", open=True):
                chat_encoder = gr.Dropdown(
                    choices=_ENCODER_CHOICES,
                    value="Model (decoder embeddings)",
                    label="Embedding backend",
                    info="How corpus passages are matched to your query. "
                         "Model: the trained transformer's own representations — no extra install. "
                         "MiniLM / MPNet: dedicated sentence encoders, better quality early in training — requires pip install -e \".[encoder]\". "
                         "Lexical: fast word-overlap matching, no neural embedding.",
                )
                chat_threshold = gr.Slider(
                    minimum=-1.0, maximum=1.0, value=0.0, step=0.05,
                    label="Retrieval threshold",
                    info="Minimum similarity score for a passage to be injected as context. "
                         "Queries below this score are answered without grounding (pure-chat). "
                         "Cosine scores live in [-1, 1]; 0.0 is a good starting point.",
                )
                chat_reranker = gr.Dropdown(
                    choices=_RERANKER_CHOICES,
                    value="None",
                    label="Reranker",
                    info="Rescore retrieved passages with a cross-encoder before injecting "
                         "them — reads the query and each passage together, more accurate "
                         "than the first-stage similarity score alone. Requires "
                         "pip install -e \".[encoder]\". 'None' keeps first-stage ranking as-is.",
                )
                chat_rerank_candidates = gr.Slider(
                    minimum=5, maximum=50, value=20, step=5,
                    label="Rerank candidate pool",
                    info="How many passages the first-stage retriever fetches before the "
                         "reranker rescores and keeps the top results. Only used when a "
                         "reranker is selected above.",
                )
                chat_crag_enabled = gr.Checkbox(
                    label="Enable per-passage CRAG filter",
                    value=False,
                    info="Classify each retrieved passage as Correct/Ambiguous/Incorrect "
                         "and act on it individually, independent of the 'Retrieval "
                         "threshold' above (which only looks at the single best result). "
                         "Reads the reranked score when a reranker is also selected.",
                )
                chat_crag_lower_threshold = gr.Slider(
                    minimum=-1.0, maximum=1.0, value=0.3, step=0.05,
                    label="CRAG lower threshold (drop below this)",
                    info="A passage scoring below this is 'Incorrect' and dropped entirely. "
                         "Only used when the checkbox above is enabled. These defaults suit "
                         "a similarity score on a roughly [0, 1]/[-1, 1] scale (the model's "
                         "own embeddings, MiniLM/MPNet, or Lexical) -- not a reranker's raw, "
                         "unnormalised logits, which need their own thresholds.",
                )
                chat_crag_upper_threshold = gr.Slider(
                    minimum=-1.0, maximum=1.0, value=0.7, step=0.05,
                    label="CRAG upper threshold (confident above this)",
                    info="A passage scoring at or above this is 'Correct' and kept ahead of "
                         "any 'Ambiguous' passage (scoring between the two thresholds, kept "
                         "but demoted). Only used when the checkbox above is enabled.",
                )

            # ---- Agent selector -----------------------------------------
            _agent_names = _load_agent_names()
            with gr.Group(visible=bool(_agent_names)):
                gr.Markdown("### Select agent")
                agent_dropdown = gr.Dropdown(
                    choices=_agent_names,
                    value=_agent_names[0] if _agent_names else None,
                    label="Agent",
                )
                agent_load_btn = gr.Button("Load agent")
                chat_routing_threshold = gr.Slider(
                    minimum=0.0, maximum=1.0, value=0.05, step=0.01,
                    label="Routing threshold",
                    info="Minimum corpus similarity score for the router to commit to a "
                         "specialist agent. Queries scoring below this fall back to the "
                         "default agent. Only used in Auto-route mode.",
                    visible=_agent_names[:1] == ["Auto-route"],
                )
                agent_status = gr.Textbox(label="Agent status", interactive=False)

            # ---- Manual load --------------------------------------------
            with gr.Accordion("Load checkpoint manually", open=not bool(_agent_names)):
                chat_ckpt = gr.Dropdown(
                    choices=_ckpts_all,
                    value="",
                    label="Checkpoint path (.pt)",
                    allow_custom_value=True,
                )
                chat_vocab = gr.Textbox(
                    label="Vocabulary path (.json)",
                    value="data/tokenizer/bpe.json",
                    info="Must be the same vocabulary used during training — mismatching produces garbled output.",
                )
                load_btn = gr.Button("Load model")
                chat_corpus_dir = gr.Dropdown(
                    choices=_corpus_dirs,
                    value=None,
                    label="Corpus directory (optional)",
                    allow_custom_value=True,
                    info="Directory of .txt files used to ground replies in your corpus. Leave blank for ungrounded chat.",
                )
                chat_quantize = gr.Checkbox(
                    label="int8 quantization",
                    value=_dp["quantize"],
                    info="Quantize Linear layers to int8 after loading. Cuts memory ~4× and speeds up CPU inference. Ignored on CUDA/MPS.",
                )
                chat_lora = gr.Dropdown(
                    choices=_lora_choices,
                    value=None,
                    label="LoRA adapter (.lora) — optional",
                    allow_custom_value=True,
                    info="Path to a .lora file produced by LoRA fine-tuning. Leave blank to use the base checkpoint.",
                )
                chat_math_tool = gr.Checkbox(
                    label="Enable math tool",
                    value=False,
                    info=(
                        "Detect arithmetic in queries (e.g. '25% of 1200', '3^4') and "
                        "inject the computed result as context before generation.  "
                        "Also resolves <TOOL:python>…</TOOL> tags from fine-tuned models."
                    ),
                )
                chat_stat_block_constraint = gr.Checkbox(
                    label="Enable stat-block constraint",
                    value=False,
                    info=(
                        "Restrict Challenge Rating / XP / AC / HP values to well-formed "
                        "continuations at decode time — structurally blocks a hallucinated "
                        "value (e.g. an invalid CR) rather than hoping the model got it "
                        "right. Decode-time only; does not affect prose generation "
                        "elsewhere in the reply."
                    ),
                )
                load_status = gr.Textbox(label="Status", interactive=False)

            # ---- Generation controls ------------------------------------
            with gr.Accordion("Generation controls", open=True):
                chat_adaptive_temp = gr.Checkbox(
                    value=False,
                    label="Adaptive temperature",
                    info="Recompute temperature at every token from the model's own confidence "
                         "(entropy of the next-token distribution). Confident steps get more "
                         "diversity, uncertain steps get more focus. When on, the manual "
                         "Temperature slider is ignored and hidden.",
                )
                chat_temp = gr.Slider(
                    0.1, 2.0, value=0.8, step=0.05, label="Temperature",
                    info="Randomness of replies. Low (0.3) = focused & predictable. High (1.2) = creative but may ramble.",
                )
                chat_top_k = gr.Slider(
                    1, 200, value=50, step=1, label="Top-k",
                    info="Only the K most likely next words are considered at each step. Lower = safer; higher = more variety.",
                )
                chat_top_p = gr.Slider(
                    0.1, 1.0, value=0.9, step=0.05, label="Top-p",
                    info="Cuts off unlikely words until the remaining options together reach this probability. Works alongside Top-k.",
                )
                chat_tokens = gr.Slider(
                    16, 512, value=128, step=8, label="Max new tokens",
                    info="Maximum length of the generated reply in word-pieces.",
                )
                chat_loop_guard = gr.Checkbox(
                    value=False,
                    label="Prevent repetition loops",
                    info="Hard-bans a token that would extend an already-established "
                         "repeating loop ('does does does...' or short-phrase loops), "
                         "instead of just discounting it like repetition_penalty does. "
                         "Structural backstop, decode-time only — see "
                         "docs/history/architecture_optimization.md item #5.",
                )

            # When adaptive temperature is enabled the manual slider is
            # meaningless (temperature is recomputed per token), so hide it.
            chat_adaptive_temp.change(
                fn=lambda on: gr.update(visible=not on),
                inputs=[chat_adaptive_temp],
                outputs=[chat_temp],
            )

            # ---- Dataset builder ----------------------------------------
            with gr.Accordion("Dataset builder — collect fine-tune pairs", open=False):
                gr.Markdown(
                    "After a good exchange, click **✦ Save this exchange** below the "
                    "chat. Edit the prompt or response below if needed, then click "
                    "**Add pair**. Export to JSONL when you have enough pairs."
                )
                ds_prompt   = gr.Textbox(label="Prompt", lines=3, interactive=True)
                ds_response = gr.Textbox(label="Response", lines=3, interactive=True)
                with gr.Row():
                    ds_add_btn    = gr.Button("Add pair", variant="primary")
                    ds_undo_btn   = gr.Button("Undo last", scale=0, min_width=100)
                    ds_clear_btn  = gr.Button("Clear all", scale=0, min_width=100)
                ds_count   = gr.Textbox(
                    label="Dataset", value="0 pairs saved", interactive=False,
                )
                ds_preview = gr.Textbox(
                    label="Preview (last 3 pairs)", lines=8, interactive=False
                )
                gr.Markdown("---")
                ds_path = gr.Textbox(
                    label="Dataset file path",
                    value="data/finetune/conversations.jsonl",
                    info="Shared by Load and Export. File is created automatically if it doesn't exist.",
                )
                with gr.Row():
                    ds_load_btn   = gr.Button("Load existing", scale=0, min_width=130)
                    ds_export_btn = gr.Button("Export JSONL", variant="primary", scale=0, min_width=130)
                ds_overwrite = gr.Checkbox(
                    label="Overwrite file on export",
                    value=False,
                    info="Unchecked (default): new pairs are appended to the existing file. Check this only when you want to replace the file completely.",
                )
                ds_status = gr.Textbox(label="Status", interactive=False)

            dataset_state = gr.State(value=[])

        # ---- Main column: transcript (upper) + pinned input (lower) -----
        # No fixed height on the Chatbot -- with fill_height=True on Blocks,
        # the main column is a flex container, so a bare `scale` lets the
        # Chatbot claim the leftover vertical space after the input rows
        # take what they need, instead of guessing a pixel/vh budget that
        # only happens to fit one specific viewport size. Verified in a
        # real browser at 1280x720: transcript fills the remaining space
        # and Send/Clear/Routed-to stay within the viewport, no scroll
        # needed to reach them.
        chatbot = gr.Chatbot(
            value=[],
            scale=1,
            autoscroll=True,
            render_markdown=True,
        )
        with gr.Row(scale=0):
            chat_query = gr.Textbox(
                placeholder="Ask Grimoire…", lines=2, max_lines=6,
                scale=8, show_label=False, autofocus=True,
            )
            chat_btn = gr.Button("Send", variant="primary", scale=1)
        with gr.Row(scale=0):
            stage_btn    = gr.Button("✦ Save this exchange", scale=0, min_width=160)
            clear_btn    = gr.Button("Clear conversation", scale=0)
            chat_routing = gr.Textbox(
                label="Routed to",
                interactive=False,
                visible=True,
                scale=0,
                min_width=220,
                info="Agent and score for the last turn (Auto-route mode only).",
            )

        # ---- Event wiring -------------------------------------------
        _preview_outputs = [
            chat_routing_threshold,
            chat_temp, chat_top_k, chat_top_p, chat_tokens,
            chat_corpus_dir, chat_lora, chat_ckpt,
            chat_adaptive_temp, chat_loop_guard,
        ]
        agent_dropdown.change(
            fn=_preview_agent_config,
            inputs=[agent_dropdown],
            outputs=_preview_outputs,
        )
        app.load(
            fn=_preview_agent_config,
            inputs=[agent_dropdown],
            outputs=_preview_outputs,
        )
        # Chat used to refresh these dropdowns on `chat_tab.select()`; there is
        # no tab to select into anymore now that Chat is the whole app, so an
        # app.load() at startup does the equivalent job.
        app.load(fn=_refresh_lora_choices, outputs=[chat_lora])

        agent_load_btn.click(
            fn=load_agent,
            inputs=[agent_dropdown, chat_encoder, chat_threshold, chat_quantize, chat_math_tool, chat_routing_threshold, chat_stat_block_constraint, chat_reranker, chat_rerank_candidates, chat_crag_enabled, chat_crag_lower_threshold, chat_crag_upper_threshold],
            outputs=[engine_state, conv_state, agent_status, chat_ckpt, chat_vocab],
        ).then(fn=lambda: [], outputs=[chatbot])
        load_btn.click(
            fn=load_engine,
            inputs=[chat_ckpt, chat_vocab, chat_corpus_dir, chat_encoder, chat_threshold, chat_quantize, chat_lora, chat_math_tool, chat_stat_block_constraint, chat_reranker, chat_rerank_candidates, chat_crag_enabled, chat_crag_lower_threshold, chat_crag_upper_threshold],
            outputs=[engine_state, conv_state, load_status, chat_quantize],
        ).then(fn=lambda: [], outputs=[chatbot])

        _chat_inputs = [
            chat_query, engine_state, conv_state,
            chat_temp, chat_top_k, chat_top_p, chat_tokens,
            chat_adaptive_temp, chat_loop_guard,
        ]
        _chat_outputs = [chatbot, conv_state, chat_routing, chat_query]
        chat_btn.click(fn=chat, inputs=_chat_inputs, outputs=_chat_outputs)
        chat_query.submit(fn=chat, inputs=_chat_inputs, outputs=_chat_outputs)

        clear_btn.click(
            fn=clear_conversation,
            inputs=[conv_state],
            outputs=[conv_state, chatbot],
        )
        stage_btn.click(
            fn=stage_exchange,
            inputs=[conv_state],
            outputs=[ds_prompt, ds_response],
        )
        ds_add_btn.click(
            fn=add_to_dataset,
            inputs=[ds_prompt, ds_response, dataset_state],
            outputs=[dataset_state, ds_count, ds_preview, ds_prompt, ds_response],
        )
        ds_undo_btn.click(
            fn=remove_last_pair,
            inputs=[dataset_state],
            outputs=[dataset_state, ds_count, ds_preview],
        )
        ds_clear_btn.click(
            fn=clear_dataset,
            inputs=[],
            outputs=[dataset_state, ds_count, ds_preview],
        )
        ds_load_btn.click(
            fn=load_dataset,
            inputs=[ds_path],
            outputs=[dataset_state, ds_count, ds_preview, ds_status],
        )
        ds_export_btn.click(
            fn=export_dataset,
            inputs=[dataset_state, ds_path, ds_overwrite],
            outputs=[ds_status],
        )

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def launch_chat(
    share: bool = False,
    port: int = 7861,
    inbrowser: bool = True,
    server_name: str = "127.0.0.1",
) -> None:
    """Build and launch the chat Gradio app.

    Args:
        share: If ``True``, create a public Gradio tunnel (requires internet).
        port: Local port to serve the app on. Defaults to 7861 (one above
            the training/eval app's 7860) so both can run simultaneously.
        inbrowser: If ``True`` (default), open the default browser automatically
            when the server is ready.
        server_name: Host to bind to. Defaults to localhost-only; pass
            ``"0.0.0.0"`` to accept connections from outside the local
            machine (e.g. when running inside a Docker container).
    """
    build_chat_app().queue().launch(
        server_name=server_name, server_port=port, share=share,
        inbrowser=inbrowser, theme=_THEME, css=_CSS,
    )


def main() -> None:
    """Console-script entry point (``grimoire-chat-ui``).

    Host/port/inbrowser are read from environment variables, mirroring
    ``train_app.main()`` -- unset locally, useful for containerized
    deployments running both apps side by side.
    """
    inbrowser_env = os.environ.get("GRIMOIRE_CHAT_UI_INBROWSER", "1").strip().lower()
    launch_chat(
        server_name=os.environ.get("GRIMOIRE_CHAT_UI_HOST", "127.0.0.1"),
        port=int(os.environ.get("GRIMOIRE_CHAT_UI_PORT", "7861")),
        inbrowser=inbrowser_env not in ("0", "false", "no"),
    )


if __name__ == "__main__":
    main()
