"""Acesso à API do Gemini (Google AI Studio).

A chave vem da variável de ambiente GEMINI_API_KEY (arquivo .env) ou dos
secrets do Streamlit. Sem chave, `disponivel()` retorna False e o app usa o
modo offline.
"""
from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

from . import config

load_dotenv(config.RAIZ / ".env")

MODELO_TEXTO = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
MODELO_EMBEDDING = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")


def _chave() -> str | None:
    chave = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if chave:
        return chave
    try:
        import streamlit as st

        return st.secrets.get("GEMINI_API_KEY")
    except Exception:
        return None


def disponivel() -> bool:
    return bool(_chave())


@lru_cache(maxsize=1)
def _cliente():
    from google import genai

    return genai.Client(api_key=_chave())


def gerar(prompt: str, instrucao: str, temperatura: float = 0.2) -> str:
    from google.genai import types

    resp = _cliente().models.generate_content(
        model=MODELO_TEXTO,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=instrucao, temperature=temperatura),
    )
    return (resp.text or "").strip()


def embeddings(textos: list[str], tarefa: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    from google.genai import types

    saida = []
    for i in range(0, len(textos), 50):
        resp = _cliente().models.embed_content(
            model=MODELO_EMBEDDING,
            contents=textos[i:i + 50],
            config=types.EmbedContentConfig(task_type=tarefa),
        )
        saida += [e.values for e in resp.embeddings]
    return saida
