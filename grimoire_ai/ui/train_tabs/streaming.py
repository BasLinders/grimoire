"""Background-task streaming and stop-button plumbing shared by every tab."""

import queue
import threading
import time
from typing import Generator, Optional

import gradio as gr


# Per-tab stop events. Each tab can have more than one live run if an older
# run's background thread is still alive when a new one starts (e.g. after a
# page reload rather than a full process restart) — so each key maps to a
# list of currently-active Events rather than a single overwritable slot.
# Runs register themselves on start and unregister on completion via
# _stream_task/_stream_training; stop_*() signals every event still
# registered under a key, so an orphaned older run remains reachable.
_stop_events: dict[str, list[threading.Event]] = {
    "preprocess": [],
    "pretrain": [],
    "finetune": [],
    "corpus": [],
    "eval": [],
}


def _register_stop_event(key: str, ev: threading.Event) -> None:
    _stop_events[key].append(ev)


def _unregister_stop_event(key: str, ev: threading.Event) -> None:
    events = _stop_events.get(key)
    if events and ev in events:
        events.remove(ev)


def _signal_stop(key: str) -> None:
    """Set every stop event still registered under ``key``."""
    for ev in _stop_events.get(key, []):
        ev.set()


def _fmt_elapsed(seconds: float) -> str:
    """Format a duration in seconds as a human-readable string."""
    h, rem = divmod(int(seconds), 3600)
    m, s   = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _stream_training(
    train_fn, stop_key: Optional[str] = None, stop_event: Optional[threading.Event] = None,
) -> Generator[str, None, None]:
    """Run a training function in a background thread and stream loss lines.

    ``train_fn`` receives ``on_log``, ``on_save``, ``on_done``, and ``on_eval``
    callbacks.  Wraps ``_stream_task`` with a training-specific message
    formatter.  ``on_eval`` only fires when the run was given a validation set;
    runs without one simply never call it.
    """
    def _wrapped(on_progress):
        def on_log(step: int, loss: float, lr: float, elapsed: float) -> None:
            on_progress(f"step {step:>6} | loss {loss:.4f} | lr {lr:.2e} | {_fmt_elapsed(elapsed)}")

        def on_save(step: int, elapsed: float) -> None:
            on_progress(f"  ✔ checkpoint saved  step {step}  [{_fmt_elapsed(elapsed)}]")

        def on_done(step: int, elapsed: float) -> None:
            on_progress(f"\nTraining complete — {step} steps in {_fmt_elapsed(elapsed)}")

        def on_eval(step: int, val_loss: float, elapsed: float) -> None:
            on_progress(f"  ◆ eval  step {step:>6} | val loss {val_loss:.4f}  [{_fmt_elapsed(elapsed)}]")

        train_fn(on_log, on_save, on_done, on_eval)

    yield from _stream_task(_wrapped, stop_key=stop_key, stop_event=stop_event)


def _wrap_with_buttons(gen: Generator) -> Generator[tuple, None, None]:
    """Wrap a log-text generator to also yield start/stop button state.

    Yields ``(log_text, start_update, stop_update)`` triples so callers can
    wire the generator outputs to ``[log_box, start_btn, stop_btn]``.
    Disables the start button and enables the stop button while running,
    then reverses both when the generator is exhausted.
    """
    log_text = ""
    for log_text in gen:
        yield log_text, gr.update(interactive=False), gr.update(interactive=True)
    yield log_text, gr.update(interactive=True), gr.update(interactive=False)


_WATCHDOG_INTERVAL_S = 30.0


def _stream_task(
    task_fn, stop_key: Optional[str] = None, stop_event: Optional[threading.Event] = None,
) -> Generator[str, None, None]:
    """Run ``task_fn(on_progress)`` in a background thread and stream messages.

    ``task_fn`` receives a single ``on_progress(msg: str)`` callback.
    Yields the full accumulated log so the Gradio Textbox always shows
    the complete history.

    When ``stop_key``/``stop_event`` are given, the event is registered under
    that key for the duration of the run (see ``_stop_events``) and
    unregistered once the task finishes, so ``stop_*()`` can always reach it
    even if a previous run under the same key is still alive.

    A watchdog injects a log line if no progress message arrives for
    ``_WATCHDOG_INTERVAL_S`` seconds, so a genuine hang is visibly distinct
    from a slow-but-working run instead of both looking like a static log.
    """
    log_q: queue.Queue = queue.Queue()

    def on_progress(msg: str) -> None:
        log_q.put(msg)

    if stop_key and stop_event is not None:
        _register_stop_event(stop_key, stop_event)

    def _run() -> None:
        try:
            task_fn(on_progress)
        except Exception as exc:  # noqa: BLE001
            log_q.put(f"\nError: {exc}\n")
        finally:
            log_q.put(None)

    threading.Thread(target=_run, daemon=True).start()

    log_text = ""
    last_progress = time.time()
    next_watchdog = _WATCHDOG_INTERVAL_S
    try:
        while True:
            try:
                msg = log_q.get(timeout=0.5)
            except queue.Empty:
                silence = time.time() - last_progress
                if silence >= next_watchdog:
                    log_text += (
                        f"\n  … no progress for {int(silence)}s — "
                        f"still running (Stop remains available) …\n"
                    )
                    next_watchdog += _WATCHDOG_INTERVAL_S
                yield log_text
                continue

            last_progress = time.time()
            next_watchdog = _WATCHDOG_INTERVAL_S

            if msg is None:
                log_text += "\nDone.\n"
                yield log_text
                break

            log_text += msg + "\n"
            yield log_text
    finally:
        if stop_key and stop_event is not None:
            _unregister_stop_event(stop_key, stop_event)
