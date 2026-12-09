"""RAG sobre a base de conhecimento (cartilhas da Defesa Civil).

Indexação:
- com chave do Gemini: embeddings `gemini-embedding-001` + índice FAISS
- sem chave: TF-IDF (scikit-learn), para o app funcionar offline

O índice FAISS é salvo em data/cache/ e só é refeito se a base mudar.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from . import config, llm

CACHE = config.RAIZ / "data" / "cache"

# palavras muito comuns que atrapalham a busca por TF-IDF
STOPWORDS = """a o as os um uma uns umas de do da dos das no na nos nas em por para pra com sem
que se e ou mas como quando onde qual quais meu minha meus minhas seu sua seus suas eu voce
ele ela eles elas nos lhe isso isto esse essa este esta ja nao sim mais menos muito pouco ao aos
fazer faco devo posso tenho ter ser estar esta sao foi vai vou ha tem""".split()


@dataclass
class Trecho:
    texto: str
    titulo: str
    secao: str
    fonte: str
    url: str

    def citacao(self) -> str:
        return f"{self.titulo} — {self.secao} ({self.fonte})"


def _ler_markdown(caminho: Path) -> list[Trecho]:
    bruto = caminho.read_text(encoding="utf-8")
    meta = {}
    m = re.match(r"^---\n(.*?)\n---\n", bruto, flags=re.S)
    if m:
        for linha in m.group(1).splitlines():
            if ":" in linha:
                k, v = linha.split(":", 1)
                meta[k.strip()] = v.strip()
        bruto = bruto[m.end():]

    trechos = []
    for bloco in re.split(r"\n(?=## )", bruto):
        bloco = bloco.strip()
        if not bloco.startswith("## "):
            continue
        secao, _, corpo = bloco[3:].partition("\n")
        trechos.append(Trecho(
            texto=corpo.strip(),
            titulo=meta.get("titulo", caminho.stem),
            secao=secao.strip(),
            fonte=meta.get("fonte", "base própria"),
            url=meta.get("url", ""),
        ))
    return trechos


def _ler_pdf(caminho: Path, tamanho: int = 1200) -> list[Trecho]:
    try:
        from pypdf import PdfReader
    except ImportError:
        return []
    trechos = []
    for i, pagina in enumerate(PdfReader(str(caminho)).pages, start=1):
        texto = " ".join((pagina.extract_text() or "").split())
        for j in range(0, len(texto), tamanho):
            parte = texto[j:j + tamanho]
            if len(parte) > 200:
                trechos.append(Trecho(parte, caminho.stem, f"página {i}", caminho.name, ""))
    return trechos


def carregar_base(pasta: Path = config.CONHECIMENTO) -> list[Trecho]:
    trechos = []
    for md in sorted(pasta.glob("*.md")):
        if md.name.lower() != "readme.md":
            trechos += _ler_markdown(md)
    for pdf in sorted((pasta / "pdf").glob("*.pdf")):
        trechos += _ler_pdf(pdf)
    return trechos


class Buscador:
    """Busca semântica (Gemini + FAISS) ou lexical (TF-IDF)."""

    def __init__(self, trechos: list[Trecho]):
        self.trechos = trechos
        self.modo = "tfidf"
        textos = [f"{t.titulo}. {t.secao}. {t.texto}" for t in trechos]

        if llm.disponivel():
            try:
                self._montar_faiss(textos)
                self.modo = "gemini+faiss"
                return
            except Exception as erro:  # sem internet, cota estourada etc.
                print(f"[rag] embeddings indisponíveis, usando TF-IDF: {erro}")

        from sklearn.feature_extraction.text import TfidfVectorizer
        self._tfidf = TfidfVectorizer(strip_accents="unicode", lowercase=True, stop_words=STOPWORDS,
                                      ngram_range=(1, 2), sublinear_tf=True)
        self._matriz = self._tfidf.fit_transform(textos)

    def _montar_faiss(self, textos: list[str]) -> None:
        import faiss

        assinatura = hashlib.sha1(json.dumps([asdict(t) for t in self.trechos]).encode()).hexdigest()[:12]
        arq = CACHE / f"faiss_{assinatura}.index"
        if arq.exists():
            self._indice = faiss.read_index(str(arq))
            return
        vetores = np.array(llm.embeddings(textos, tarefa="RETRIEVAL_DOCUMENT"), dtype="float32")
        faiss.normalize_L2(vetores)
        self._indice = faiss.IndexFlatIP(vetores.shape[1])
        self._indice.add(vetores)
        CACHE.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._indice, str(arq))

    def buscar(self, pergunta: str, k: int = 5) -> list[tuple[Trecho, float]]:
        if self.modo == "gemini+faiss":
            import faiss

            q = np.array(llm.embeddings([pergunta], tarefa="RETRIEVAL_QUERY"), dtype="float32")
            faiss.normalize_L2(q)
            notas, idx = self._indice.search(q, k)
            return [(self.trechos[i], float(s)) for i, s in zip(idx[0], notas[0]) if i >= 0]

        q = self._tfidf.transform([pergunta])
        notas = (self._matriz @ q.T).toarray().ravel()
        ordem = np.argsort(-notas)[:k]
        return [(self.trechos[i], float(notas[i])) for i in ordem if notas[i] > 0]
