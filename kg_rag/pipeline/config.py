"""Configuration loading (config.yaml, system_prompts.yaml, prior_knowledge.yaml, .env).

Unlike the original ``kg_rag.utility`` this module has no heavy imports, so the
pipeline can be imported (and unit-tested) without an API key or GPU.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load_yaml(name: str) -> dict:
    with open(ROOT / name, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=None)
def config() -> dict:
    return _load_yaml("config.yaml")


@lru_cache(maxsize=None)
def system_prompts() -> dict:
    return _load_yaml("system_prompts.yaml")


@lru_cache(maxsize=None)
def prior_knowledge() -> dict:
    """``{"hints": [...], "forced_choice": "..."}``"""
    return _load_yaml(config().get("PRIOR_KNOWLEDGE_PATH", "prior_knowledge.yaml"))


def path(key: str) -> Path:
    """Resolve a path-valued config entry relative to the repository root."""
    return ROOT / config()[key]


def google_api_key() -> str | None:
    """Read the Gemini key from the environment, ``.env`` or ``gpt_config.env``.

    Placeholder values shipped with the original repo are ignored.
    """
    from dotenv import dotenv_values

    candidates = [os.environ.get("GOOGLE_API_KEY"), os.environ.get("GEMINI_API_KEY")]
    for env_file in (".env", "gpt_config.env"):
        if (ROOT / env_file).exists():
            values = dotenv_values(ROOT / env_file)
            candidates += [values.get("GOOGLE_API_KEY"), values.get("GEMINI_API_KEY")]
    for key in candidates:
        if key and "YOUR" not in key.upper():
            return key.strip()
    return None
