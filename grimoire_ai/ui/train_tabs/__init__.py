"""Tabs of the training/eval UI (``grimoire_ai.ui.train_app``).

One module per tab, each holding that tab's handler logic and a
``build_<tab>_tab()`` layout function. ``streaming`` has the shared
background-task/stop-button plumbing; ``autofill`` has the step-count and
model-size suggestion heuristics shared by the Pre-train and Fine-tune tabs.
"""
