"""KG-RAG retrieval: disease entity extraction -> KG node matching -> prompt-aware context pruning.

This is a dependency-light port of ``kg_rag.utility.retrieve_context`` that
reproduces its behaviour exactly (same models, same thresholds, same
ordering) while replacing the Chroma vector store with an equivalent
in-memory cosine search over the disease-node names, and caching sentence
embeddings on disk so that the 306-question benchmark runs in minutes on CPU.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .llm import LLM


@dataclass
class NodeContext:
    node: str                    # matched SPOKE disease node
    sentences: list[str]         # pruned, prompt-aware context sentences (ranked)


@dataclass
class Retrieval:
    question: str
    entities: list[str] | None   # diseases extracted by the LLM (None if extraction failed)
    nodes: list[NodeContext] = field(default_factory=list)

    def sentences(self) -> list[str]:
        return [s for n in self.nodes for s in n.sentences]

    def as_text(self) -> str:
        """Context string formatted exactly as the original KG-RAG implementation."""
        return "".join(". ".join(n.sentences) + ". " for n in self.nodes)


def parse_entity_response(resp: str) -> list[str] | None:
    """Parse the LLM's ``{"Diseases": [...]}`` answer (tolerates ```json fences)."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.strip())
    try:
        diseases = json.loads(text)["Diseases"]
    except (json.JSONDecodeError, KeyError, TypeError):
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return None
        try:
            diseases = json.loads(match.group(0))["Diseases"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return None
    if isinstance(diseases, str):
        diseases = [diseases]
    diseases = [d for d in diseases if isinstance(d, str) and d.strip()]
    return diseases or None


class KGRetriever:
    def __init__(self):
        c = cfg.config()
        self.context_volume = int(c["CONTEXT_VOLUME"])
        self.percentile = float(c["QUESTION_VS_CONTEXT_SIMILARITY_PERCENTILE_THRESHOLD"])
        self.min_similarity = float(c["QUESTION_VS_CONTEXT_MINIMUM_SIMILARITY"])
        self.node_model_name = c["SENTENCE_EMBEDDING_MODEL_FOR_NODE_RETRIEVAL"]
        self.context_model_name = c["SENTENCE_EMBEDDING_MODEL_FOR_CONTEXT_RETRIEVAL"]
        self.cache_dir = cfg.path("EMBEDDING_CACHE_DIR")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(cfg.path("NODE_CONTEXT_PATH"))
        # The original code uses ``.values[0]`` -> keep the first row per node name.
        df = df.drop_duplicates("node_name", keep="first")
        self.node_context: dict[str, str] = dict(zip(df.node_name, df.node_context))
        self.node_names: list[str] = list(df.node_name)
        self._models: dict[str, object] = {}
        self._node_name_emb: np.ndarray | None = None

    # ------------------------------------------------------------------ models
    def _model(self, name: str):
        if name not in self._models:
            from sentence_transformers import SentenceTransformer
            self._models[name] = SentenceTransformer(name, device="cpu")
        return self._models[name]

    def _embed(self, model_name: str, texts: list[str]) -> np.ndarray:
        return self._model(model_name).encode(
            texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        ).astype(np.float32)

    def _cached_embed(self, tag: str, model_name: str, texts: list[str]) -> np.ndarray:
        digest = hashlib.sha1(json.dumps([model_name, texts]).encode()).hexdigest()[:16]
        path = self.cache_dir / f"{tag}_{digest}.npy"
        if path.exists():
            return np.load(path)
        emb = self._embed(model_name, texts)
        np.save(path, emb)
        return emb

    # ------------------------------------------------------------- pipeline
    def extract_entities(self, question: str, llm: LLM) -> list[str] | None:
        sp = cfg.system_prompts()["DISEASE_ENTITY_EXTRACTION"]
        # Same prompt construction as kg_rag.utility.disease_entity_extractor_v2
        resp = llm.generate(sp + "\n" + "Sentence : " + question, sp)
        return parse_entity_response(resp)

    def match_nodes(self, queries: list[str], k: int = 1) -> list[list[str]]:
        """Nearest disease nodes (cosine on MiniLM embeddings) for each query string."""
        if self._node_name_emb is None:
            self._node_name_emb = self._cached_embed("node_names", self.node_model_name, self.node_names)
        q = self._embed(self.node_model_name, queries)
        scores = q @ self._node_name_emb.T
        top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return [[self.node_names[i] for i in row] for row in top]

    def node_sentences(self, node: str) -> list[str]:
        return self.node_context[node].split(". ")

    def node_sentence_embeddings(self, node: str) -> np.ndarray:
        return self._cached_embed("ctx", self.context_model_name, self.node_sentences(node))

    def prune(self, question: str, node: str, cap: int) -> list[str]:
        """Prompt-aware context pruning (percentile + absolute similarity threshold, capped)."""
        sentences = self.node_sentences(node)
        q = self._embed(self.context_model_name, [question])[0]
        sims = self.node_sentence_embeddings(node) @ q
        order = sorted(((float(s), i) for i, s in enumerate(sims)), reverse=True)
        threshold = np.percentile(sims, self.percentile)
        keep = [i for s, i in order if s > threshold and s > self.min_similarity][:cap]
        return [sentences[i] for i in keep]

    def retrieve(self, question: str, llm: LLM, entities: list[str] | None = None,
                 use_given_entities: bool = False) -> Retrieval:
        if not use_given_entities:
            entities = self.extract_entities(question, llm)
        if entities:
            nodes = [hits[0] for hits in self.match_nodes(entities, k=1)]
            cap = int(self.context_volume / len(entities))
        else:  # fall back to matching the whole question against node names
            nodes = self.match_nodes([question], k=5)[0]
            cap = int(self.context_volume / 5)
        return Retrieval(question, entities, [NodeContext(n, self.prune(question, n, cap)) for n in nodes])

    def option_sentences(self, node: str, options: list[str]) -> list[str]:
        """All KG facts of ``node`` that mention one of the candidate answers (used by mode 4)."""
        if not options:
            return []
        pattern = re.compile(r"(?<![\w-])(" + "|".join(re.escape(o) for o in options) + r")(?![\w-])")
        return [s for s in self.node_sentences(node) if pattern.search(s)]
