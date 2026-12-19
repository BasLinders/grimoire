"""Ingest tab: scrape/convert URLs, documents and images into corpus .txt files."""

from pathlib import Path
from typing import Generator

import gradio as gr

from grimoire_ai.ui.train_tabs.streaming import _stream_task, _wrap_with_buttons


def run_ingest(
    mode: str,
    url_or_dir: str,
    file_objs,
    output_dir: str,
    cleaning: str,
    recursive: bool,
    timeout: int,
) -> Generator[str, None, None]:
    """Run corpus ingestion and stream progress messages."""
    from grimoire_ai.corpus.ingest import CleaningLevel, ingest

    cleaning_level = CleaningLevel(cleaning)

    def _task(on_progress):
        if mode == "File":
            if not file_objs:
                raise ValueError("No file uploaded.")
            files = file_objs if isinstance(file_objs, list) else [file_objs]
            for f in files:
                on_progress(f"Ingesting {Path(f.name).name} ...")
                ingest(
                    source=f.name,
                    output_dir=output_dir.strip() or None,
                    recursive=False,
                    timeout=int(timeout),
                    cleaning=cleaning_level,
                    on_progress=on_progress,
                )
            return
        else:
            source = url_or_dir.strip()
            if not source:
                raise ValueError("Source path or URL is required.")

        ingest(
            source=source,
            output_dir=output_dir.strip() or None,
            recursive=recursive,
            timeout=int(timeout),
            cleaning=cleaning_level,
            on_progress=on_progress,
        )

    yield from _wrap_with_buttons(_stream_task(_task))


def _toggle_ingest_inputs(mode: str):
    """Show/hide source inputs depending on the selected mode."""
    return (
        gr.update(visible=mode in ("URL", "Directory")),  # url_or_dir textbox
        gr.update(visible=mode == "File"),                 # file upload
        gr.update(visible=mode == "Directory"),            # recursive checkbox
        gr.update(visible=mode == "URL"),                  # timeout input
    )


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def build_ingest_tab() -> None:
    """Build the Ingest tab inside the enclosing ``gr.Blocks``."""
    with gr.Tab("Ingest"):
        gr.Markdown(
            "Convert web pages, documents, and images into corpus `.txt` files."
        )

        ing_mode = gr.Radio(
            choices=["URL", "File", "Directory"],
            value="URL",
            label="Source type",
            info="URL: scrape a web page | File: upload a document | Directory: process a local folder.",
        )

        # URL / Directory: text box
        ing_url_or_dir = gr.Textbox(
            label="URL or directory path",
            placeholder="https://example.com/rules  or  data/documents/",
            visible=True,
        )
        # File: upload widget
        ing_file = gr.File(
            label="Upload files",
            visible=False,
            file_count="multiple",
            file_types=[".pdf", ".docx", ".xlsx", ".md", ".txt", ".png", ".jpg", ".jpeg", ".tiff"],
        )

        with gr.Row():
            ing_output = gr.Textbox(
                label="Output directory",
                value="data/raw/",
                placeholder="data/raw/",
                info="Extracted text files are saved here, ready for the Preprocess tab.",
            )
            ing_cleaning = gr.Radio(
                choices=["minimal", "standard", "thorough"],
                value="standard",
                label="Cleaning level",
                info=(
                    "minimal — whitespace only | "
                    "standard — collapse blank lines & extra spaces | "
                    "thorough — also drop very short lines & deduplicate paragraphs"
                ),
            )

        with gr.Row():
            ing_recursive = gr.Checkbox(
                label="Recursive (subdirectories)",
                value=False,
                visible=False,
                info="Also process files inside subfolders.",
            )
            ing_timeout = gr.Number(
                label="HTTP timeout (seconds)",
                value=15,
                precision=0,
                visible=True,
                info="Seconds to wait for a web page before giving up. Increase for slow sites.",
            )

        with gr.Row():
            ing_btn      = gr.Button("Start ingestion", variant="primary")
            ing_stop_btn = gr.Button(
                "Stop", interactive=False, elem_classes="stop-btn", scale=0, min_width=80
            )
        ing_log = gr.Textbox(
            label="Progress",
            lines=12,
            interactive=False,
            autoscroll=True,
        )

        # Toggle input visibility when mode changes.
        ing_mode.change(
            fn=_toggle_ingest_inputs,
            inputs=[ing_mode],
            outputs=[ing_url_or_dir, ing_file, ing_recursive, ing_timeout],
        )

        ing_event = ing_btn.click(
            fn=run_ingest,
            inputs=[
                ing_mode, ing_url_or_dir, ing_file,
                ing_output, ing_cleaning, ing_recursive, ing_timeout,
            ],  # ing_file now returns a list when file_count="multiple"
            outputs=[ing_log, ing_btn, ing_stop_btn],
        )
        ing_stop_btn.click(fn=None, cancels=[ing_event])
