"""Agent registry: load and query named agent configurations.

An agent configuration lives in a JSON file (default: ``agents.json`` in the
project root).  Each entry describes everything needed to instantiate an
``InferenceEngine`` for that agent:

    {
        "general": {
            "display_name": "General",
            "checkpoint":   "checkpoints/base_chat.pt",
            "vocab":        "data/tokenizer/bpe.json"
        },
        "saga": {
            "display_name": "Saga",
            "description":  "D&D, mathematics, and data-science assistant.",
            "checkpoint":   "checkpoints/base_chat.pt",
            "vocab":        "data/tokenizer/bpe.json",
            "lora_path":    "checkpoints/lora/saga.lora",
            "corpus_dirs":  ["data/corpus/saga/"],
            "corpus_include": ["srd_*.txt", "open5e_*.txt"],
            "gen_config": {
                "max_new_tokens": 256,
                "temperature":    0.8,
                "top_k":          50,
                "top_p":          0.9
            },
            "crag": true,
            "crag_lower_threshold": 0.3,
            "crag_upper_threshold": 0.7,
            "corrective_retry": true
        }
    }

All paths are resolved relative to the directory that contains the JSON file.
``corpus_dirs``, ``corpus_include`` and ``lora_path`` are optional.
``corpus_include`` is a list of file-name patterns (``fnmatch``, matched
case-insensitively against each file's name): only the ``.txt`` files of
``corpus_dirs`` that match one of them form the agent's retrieval corpus.
Without it, every ``.txt`` file does. It lets an agent retrieve from part of
a directory that also holds pretraining text, whose full lexical index would
not fit in memory (roadmap C3).

``retrieval`` is optional and picks the retrieval backend for those files::

    "retrieval": {"backend": "fts5"}

``"lexical"`` (the default, also without the block) is the in-memory Jaccard
n-gram index of ``GrimoireCorpus``. ``"fts5"`` is ``FtsCorpus``: BM25 over an
SQLite FTS5 database of heading-led passages, on disk
(``docs/retrieval_fts5.md``). Its scores are BM25 values, not Jaccard ones, so
an agent that switches backend needs thresholds fitted for it (roadmap C3c).

With ``fts5``, ``tiers`` splits the files into tiers searched in order::

    "retrieval": {
        "backend": "fts5",
        "tiers": [
            {"name": "rules", "include": ["srd_*.txt", "open5e_*.txt"]},
            {"name": "forum", "include": ["rpg_se_*.txt"], "fallback_below": 8.0}
        ]
    }

A file belongs to the first tier whose ``include`` matches its name
(case-insensitive ``fnmatch``, after ``corpus_include``); a file in no tier is
not indexed. The first tier is always searched; a later one only when the
best score so far is below its ``fallback_below`` (see ``FtsCorpus.query``).
When ``lora_path`` points to
a ``.lora`` file the adapter is applied automatically at engine-load time.
For the multi-agent router all agents should share the same ``checkpoint``
so LoRA adapters can be swapped without reloading the base model.

``crag``/``crag_lower_threshold``/``crag_upper_threshold``/
``corrective_retry`` are all optional and configure per-passage retrieval
filtering (see ``grimoire_ai/llm/inference/crag.py``). ``crag: true``
builds a ``CragFilter``, defaulting to its own ``lower_threshold=0.3``/
``upper_threshold=0.7`` when the JSON doesn't override them -- meaningful
defaults for a lexical (Jaccard) ``corpus_dirs``-backed corpus like
Saga's, per ``crag.py``'s own score-semantics notes. ``corrective_retry:
true`` requires ``crag: true`` (validated at load time, same as
``InferenceEngine`` itself validates it at construction time) -- it
retries retrieval once, with a wider candidate pool, when nothing from
the first attempt reaches "Correct" confidence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

@dataclass(frozen=True)
class RetrievalTier:
    """One tier of an agent's ``fts5`` retrieval (``retrieval.tiers``)."""

    name: str
    include: tuple[str, ...]
    fallback_below: Optional[float] = None


if TYPE_CHECKING:
    from grimoire_ai.corpus.corpus import GrimoireCorpus
    from grimoire_ai.corpus.fts import FtsCorpus
    from grimoire_ai.llm.inference.engine import InferenceEngine


@dataclass
class AgentConfig:
    """Configuration for a single named agent."""

    key: str
    display_name: str
    description: str
    checkpoint: str
    vocab: str
    corpus_dirs: list[str] = field(default_factory=list)
    corpus_include: list[str] = field(default_factory=list)
    gen_config: dict = field(default_factory=dict)
    lora_path: str = ""
    crag: bool = False
    crag_lower_threshold: Optional[float] = None
    crag_upper_threshold: Optional[float] = None
    corrective_retry: bool = False
    retrieval_backend: str = "lexical"
    retrieval_tiers: list[RetrievalTier] = field(default_factory=list)


#: Values of an agent's ``retrieval.backend``.
RETRIEVAL_BACKENDS = ("lexical", "fts5")


class AgentRegistry:
    """Loads and exposes named agent configurations from a JSON file.

    Args:
        path: Path to the agents JSON file.  Defaults to ``agents.json``
              in the current working directory.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the JSON is malformed or a required field is missing.
    """

    _REQUIRED = ("display_name", "checkpoint", "vocab")

    def __init__(self, path: str | Path = "agents.json") -> None:
        self._path = Path(path).resolve()
        if not self._path.exists():
            raise FileNotFoundError(f"Agent registry not found: {self._path}")
        self._base = self._path.parent
        self._agents: dict[str, AgentConfig] = {}
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def keys(self) -> list[str]:
        """Return the list of agent keys in registry order."""
        return list(self._agents.keys())

    def display_names(self) -> list[str]:
        """Return display names in registry order."""
        return [a.display_name for a in self._agents.values()]

    def get(self, key: str) -> AgentConfig:
        """Return the ``AgentConfig`` for *key*.

        Raises:
            KeyError: If *key* is not in the registry.
        """
        if key not in self._agents:
            raise KeyError(f"Agent '{key}' not found in registry.")
        return self._agents[key]

    def get_by_display_name(self, display_name: str) -> AgentConfig:
        """Return the ``AgentConfig`` whose display_name matches *display_name*.

        Raises:
            KeyError: If no agent has that display name.
        """
        for agent in self._agents.values():
            if agent.display_name == display_name:
                return agent
        raise KeyError(f"No agent with display name '{display_name}'.")

    def build_engine(
        self, key: str, quantize: bool = False, checkpoint: str | Path | None = None
    ) -> InferenceEngine:
        """Instantiate and return an ``InferenceEngine`` for *key*.

        Loads the corpus from ``corpus_dirs`` (filtered by ``corpus_include``)
        if present, with the agent's retrieval backend.  Paths are resolved
        relative to the registry file's directory.  The index is cached to
        ``{corpus_dir}/.cache/lexical-<files hash>.pkl`` (lexical) or
        ``fts-<files hash>.sqlite`` (fts5), one file per set of source files,
        and reused on subsequent loads as long as none of those ``.txt`` files
        has changed.

        Args:
            key: Agent key in the registry.
            quantize: Apply dynamic int8 quantization after loading.
            checkpoint: Use this checkpoint instead of the agent's own, with
                everything else (corpus, CRAG, generation config, LoRA) as
                configured -- how a candidate is evaluated as the agent it
                would replace. Resolved like the registry's own paths when
                relative.

        Returns:
            ``InferenceEngine`` ready for inference.
        """
        from grimoire_ai.llm.inference.engine import InferenceEngine
        from grimoire_ai.llm.inference.sampler import GenerationConfig

        cfg = self.get(key)

        ckpt_path = self._resolve(str(checkpoint) if checkpoint is not None else cfg.checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        corpus = self._agent_corpus(cfg) if cfg.corpus_dirs else None

        gen_config = GenerationConfig(**cfg.gen_config) if cfg.gen_config else None

        crag_filter = None
        if cfg.crag:
            from grimoire_ai.llm.inference.crag import CragFilter
            crag_kwargs = {}
            if cfg.crag_lower_threshold is not None:
                crag_kwargs["lower_threshold"] = cfg.crag_lower_threshold
            if cfg.crag_upper_threshold is not None:
                crag_kwargs["upper_threshold"] = cfg.crag_upper_threshold
            crag_filter = CragFilter(**crag_kwargs)

        engine = InferenceEngine(
            checkpoint_path=str(ckpt_path),
            tokenizer_path=str(self._resolve(cfg.vocab)),
            corpus=corpus,
            gen_config=gen_config,
            quantize=quantize,
            crag_filter=crag_filter,
            corrective_retry=cfg.corrective_retry,
        )

        if cfg.lora_path:
            import warnings
            lp = self._resolve(cfg.lora_path)
            if lp.is_file():
                engine.load_lora(str(lp))
            else:
                warnings.warn(
                    f"LoRA file not found for agent '{key}': {lp}. Using base weights.",
                    stacklevel=2,
                )

        return engine

    @property
    def default_key(self) -> str:
        """The first agent key in the registry, used as the routing fallback."""
        return next(iter(self._agents))

    def build_router(self, threshold: float = 0.05) -> "AgentRouter":
        """Build an ``AgentRouter`` using each agent's lexical corpus.

        Only agents with ``corpus_dirs`` are scoreable.  Agents without a
        corpus can only win as the ``default_key`` fallback.  Each agent's
        corpus uses its own retrieval backend; scores of different backends
        aren't comparable, so the router is only meaningful when the scored
        agents share one.

        Args:
            threshold: Minimum top-1 score for a routing decision to be
                accepted (a Jaccard value for the lexical backend).  Queries
                below this score are routed to the default.

        Returns:
            ``AgentRouter`` ready for ``route(query)`` calls.
        """
        from grimoire_ai.agents.router import AgentRouter

        corpora: dict[str, "GrimoireCorpus | FtsCorpus"] = {}
        for key, cfg in self._agents.items():
            if not cfg.corpus_dirs:
                continue
            corpus = self._agent_corpus(cfg)
            if corpus is not None:
                corpora[key] = corpus

        return AgentRouter(
            corpora=corpora,
            default_key=self.default_key,
            threshold=threshold,
        )

    def build_multi_agent_engine(
        self,
        threshold: float = 0.05,
        quantize: bool = False,
    ) -> "MultiAgentEngine":
        """Build a ``MultiAgentEngine`` that routes each query to the best agent.

        The engine shares a single model checkpoint (the default agent's) and
        swaps LoRA adapters and corpora between turns as needed.  Agents whose
        ``lora_path`` file is absent are treated as using base weights only.

        Args:
            threshold: Routing confidence threshold passed to ``AgentRouter``.
            quantize: Apply int8 quantization to the base model.

        Returns:
            ``MultiAgentEngine`` ready for ``chat_stream()`` calls.
        """
        from grimoire_ai.agents.router import MultiAgentEngine

        router = self.build_router(threshold=threshold)

        # Build the shared base engine from the default agent's checkpoint.
        engine = self.build_engine(self.default_key, quantize=quantize)
        # build_engine may have applied the default agent's LoRA; unload it
        # so the engine starts from base weights and _switch_to handles the rest.
        engine.unload_lora()

        # Collect resolved lora_paths and corpora for all agents.
        import warnings
        lora_paths: dict[str, str] = {}
        corpora: dict[str, object] = {}
        for key, cfg in self._agents.items():
            if cfg.lora_path:
                lp = self._resolve(cfg.lora_path)
                if lp.is_file():
                    lora_paths[key] = str(lp)
                else:
                    warnings.warn(
                        f"LoRA file not found for agent '{key}': {lp}. "
                        "Agent will use base weights.",
                        stacklevel=2,
                    )
            corpora[key] = router._corpora.get(key)

        return MultiAgentEngine(
            engine=engine,
            router=router,
            lora_paths=lora_paths,
            corpora=corpora,
            default_key=self.default_key,
        )

    def corpus_files(self, key: str) -> list[Path]:
        """The ``.txt`` files that make up agent *key*'s corpus, in load order.

        With retrieval tiers, only the files that belong to a tier.
        """
        return self._tiered_files(self.get(key))[0]

    def _tiered_files(self, cfg: AgentConfig) -> tuple[list[Path], Optional[list[str]]]:
        """*cfg*'s corpus files and, with tiers, each one's tier (``None`` without).

        A file belongs to the first tier whose ``include`` matches its name;
        files in no tier are left out.
        """
        import fnmatch

        files = self._corpus_txt_files(cfg.corpus_dirs, cfg.corpus_include)
        if not cfg.retrieval_tiers:
            return files, None
        kept: list[Path] = []
        tiers: list[str] = []
        for f in files:
            name = f.name.lower()
            for tier in cfg.retrieval_tiers:
                if any(fnmatch.fnmatchcase(name, pat.lower()) for pat in tier.include):
                    kept.append(f)
                    tiers.append(tier.name)
                    break
        return kept, tiers

    def _corpus_txt_files(
        self, corpus_dirs: list[str], include: Optional[list[str]] = None,
    ) -> list[Path]:
        import fnmatch

        patterns = [pat.lower() for pat in include or []]
        txt_files: list[Path] = []
        for corpus_dir in corpus_dirs:
            p = self._resolve(corpus_dir)
            if p.exists():
                txt_files.extend(
                    f for f in sorted(p.glob("*.txt"))
                    if not patterns or any(fnmatch.fnmatchcase(f.name.lower(), pat) for pat in patterns)
                )
        # Deduplicate (same path listed twice via different corpus_dir entries)
        # to prevent double-counting documents in the Jaccard scorer.
        return list(dict.fromkeys(txt_files))

    def _scan_corpus_dirs(
        self, corpus_dirs: list[str], include: Optional[list[str]] = None,
    ) -> "Optional[GrimoireCorpus]":
        """Collect .txt files from *corpus_dirs* and return a cached GrimoireCorpus.

        Returns ``None`` when no ``.txt`` files are found in any of the listed
        directories (or none matches *include*) so callers can distinguish
        "no corpus" from an empty one.
        """
        txt_files = self._corpus_txt_files(corpus_dirs, include)
        if not txt_files:
            return None
        return self._build_corpus_cached(txt_files, self._cache_path(txt_files))

    def _agent_corpus(self, cfg: AgentConfig) -> "Optional[GrimoireCorpus | FtsCorpus]":
        """The corpus of *cfg*'s files with its retrieval backend; None when it has no files."""
        if cfg.retrieval_backend == "fts5":
            from grimoire_ai.corpus.fts import FtsCorpus, Tier, tier_key

            txt_files, file_tiers = self._tiered_files(cfg)
            if not txt_files:
                return None
            # The tier assignment is part of the cache key, so two agents with
            # the same files in different tiers don't rebuild each other's index.
            cache = self._cache_path(txt_files, "fts", "sqlite", extra=tier_key(txt_files, file_tiers))
            tiers = [Tier(t.name, t.fallback_below) for t in cfg.retrieval_tiers]
            return FtsCorpus.from_files(txt_files, cache, file_tiers=file_tiers, tiers=tiers or None)
        return self._scan_corpus_dirs(cfg.corpus_dirs, cfg.corpus_include)

    @staticmethod
    def _cache_path(
        txt_files: list[Path], kind: str = "lexical", suffix: str = "pkl", extra: str = "",
    ) -> Path:
        """Cache file for exactly this set of source files.

        Keyed by the files' paths: the freshness check compares modification
        times only, so a cache shared between file sets (one
        ``lexical.pkl`` per directory, as before) would hand an agent whose
        set had narrowed the stale index of the wider one. *extra* (the tier
        assignment, for ``fts5``) is folded in when non-empty; without it the
        key is unchanged, so existing caches stay valid.
        """
        import hashlib

        text = "\n".join(str(f) for f in txt_files) + (f"\n{extra}" if extra else "")
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return txt_files[0].parent / ".cache" / f"{kind}-{key}.{suffix}"

    @staticmethod
    def _build_corpus_cached(txt_files: list[Path], cache_path: Path) -> "GrimoireCorpus":
        """Return a GrimoireCorpus from cache if fresh; otherwise build and cache it."""
        import pickle
        from grimoire_ai.corpus.corpus import GrimoireCorpus

        newest_src = max(f.stat().st_mtime for f in txt_files)
        if cache_path.is_file() and cache_path.stat().st_mtime >= newest_src:
            try:
                with cache_path.open("rb") as fh:
                    return pickle.load(fh)
            except Exception:
                pass  # corrupt or stale pickle → rebuild below

        corpus = GrimoireCorpus()
        for txt_file in txt_files:
            corpus.add_text(
                txt_file.read_text(encoding="utf-8", errors="replace"),
                source=txt_file.stem,
            )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with cache_path.open("wb") as fh:
                pickle.dump(corpus, fh, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            pass  # non-fatal if write fails
        return corpus

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _resolve(self, rel: str) -> Path:
        return (self._base / rel).resolve()

    def _load(self) -> None:
        try:
            raw: dict = json.loads(self._path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {self._path}: {exc}") from exc

        for key, entry in raw.items():
            for req in self._REQUIRED:
                if req not in entry:
                    raise ValueError(
                        f"Agent '{key}' is missing required field '{req}'."
                    )
            include = entry.get("corpus_include", [])
            if not isinstance(include, list) or not all(isinstance(x, str) and x for x in include):
                raise ValueError(
                    f"Agent '{key}': corpus_include must be a list of file-name patterns, "
                    f'e.g. ["srd_*.txt"].'
                )
            backend, tiers = self._retrieval_settings(key, entry.get("retrieval", {}))
            corrective_retry = entry.get("corrective_retry", False)
            crag = entry.get("crag", False)
            if corrective_retry and not crag:
                raise ValueError(
                    f"Agent '{key}' has corrective_retry=true but crag is not "
                    f"enabled -- corrective_retry requires \"crag\": true, since "
                    f"it relies on CragFilter's confidence classification."
                )
            self._agents[key] = AgentConfig(
                key=key,
                display_name=entry["display_name"],
                description=entry.get("description", ""),
                checkpoint=entry["checkpoint"],
                vocab=entry["vocab"],
                corpus_dirs=entry.get("corpus_dirs", []),
                corpus_include=include,
                gen_config=entry.get("gen_config", {}),
                lora_path=entry.get("lora_path", ""),
                crag=crag,
                crag_lower_threshold=entry.get("crag_lower_threshold"),
                crag_upper_threshold=entry.get("crag_upper_threshold"),
                corrective_retry=corrective_retry,
                retrieval_backend=backend,
                retrieval_tiers=tiers,
            )

    @staticmethod
    def _retrieval_settings(key: str, retrieval: object) -> tuple[str, list[RetrievalTier]]:
        """Validate an agent's ``retrieval`` block; return its backend and tiers."""
        if not isinstance(retrieval, dict):
            raise ValueError(f'Agent \'{key}\': retrieval must be an object, e.g. {{"backend": "fts5"}}.')
        unknown = sorted(set(retrieval) - {"backend", "tiers"})
        if unknown:
            raise ValueError(
                f"Agent '{key}': unknown retrieval setting(s) {unknown}; only 'backend' and 'tiers' are supported."
            )
        backend = retrieval.get("backend", "lexical")
        if backend not in RETRIEVAL_BACKENDS:
            raise ValueError(
                f"Agent '{key}': retrieval.backend must be one of {list(RETRIEVAL_BACKENDS)}, not {backend!r}."
            )
        if "tiers" not in retrieval:
            return backend, []
        if backend != "fts5":
            raise ValueError(f"Agent '{key}': retrieval.tiers needs \"backend\": \"fts5\".")
        return backend, AgentRegistry._parse_tiers(key, retrieval["tiers"])

    @staticmethod
    def _parse_tiers(key: str, raw: object) -> list[RetrievalTier]:
        """Validate ``retrieval.tiers`` and return them in search order."""
        where = f"Agent '{key}': retrieval.tiers"
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{where} must be a non-empty list of tiers.")
        tiers: list[RetrievalTier] = []
        for i, t in enumerate(raw):
            if not isinstance(t, dict):
                raise ValueError(f"{where}[{i}] must be an object with 'name' and 'include'.")
            unknown = sorted(set(t) - {"name", "include", "fallback_below"})
            if unknown:
                raise ValueError(f"{where}[{i}]: unknown setting(s) {unknown}.")
            name = t.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(f"{where}[{i}] needs a non-empty 'name'.")
            include = t.get("include")
            if not isinstance(include, list) or not include or not all(isinstance(x, str) and x for x in include):
                raise ValueError(f"{where}[{i}] ({name}): 'include' must be a non-empty list of file-name patterns.")
            fallback = t.get("fallback_below")
            if i == 0 and fallback is not None:
                raise ValueError(f"{where}[0] ({name}) is always searched; it takes no 'fallback_below'.")
            if i > 0 and (isinstance(fallback, bool) or not isinstance(fallback, (int, float))):
                raise ValueError(
                    f"{where}[{i}] ({name}) needs a numeric 'fallback_below': "
                    "the best score below which it is searched."
                )
            if name in {x.name for x in tiers}:
                raise ValueError(f"{where}: tier name {name!r} is used twice.")
            tiers.append(RetrievalTier(name, tuple(include), None if fallback is None else float(fallback)))
        return tiers
