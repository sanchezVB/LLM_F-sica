"""O vetor semântico da descontaminação: SÓ RELATADO (DOC-12 §3.7.9 B; DOC-04 §6.2).

O DOC-04 §6.2 lista três vetores de contaminação, e o DOC-12 §3.7.9 (B) decide que o
semântico "só é relatado": ele não remove documento. Ele pega paráfrase e tradução,
que o 13-grama e a forma canônica não pegam, mas similaridade de embedding acima de um
limiar não tem a precisão de um casamento exato, e remover por ela tiraria Física
genuína do corpus — o DOC-04 §6.4 lembra que o nosso corpus É a literatura de onde os
benchmarks tiram problemas.

Aqui fica só a CONTA. Dado um codificador (lista de textos → matriz numpy com uma linha
normalizada por texto), sai a maior similaridade de cosseno de cada pedaço de
documento contra os itens de cada benchmark, agregada em contagens acima de 0,80, 0,90
e 0,95. Nada roda aqui com modelo real: quem relata escolhe o codificador e os pedaços.
Só agregados saem — nenhum texto, nenhum id de item (o lacre de `varredura.py`).
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from typing import Any

import numpy as np

from phifm.corpus.decontaminate.varredura import ItemG2

LIMIARES = (0.80, 0.90, 0.95)
Codificador = Callable[[list[str]], np.ndarray]


def pedacos(texto: str, palavras: int = 256, passo: int = 192) -> list[str]:
    """Janelas de `palavras` palavras (separadas por espaço em branco), andando `passo`
    palavras, com a última encostada no fim do texto. Texto curto vira um pedaço só.

    A janela existe porque um embedding de documento inteiro dilui um enunciado copiado
    no meio de um artigo longo; o passo menor que a janela faz o enunciado que cai na
    fronteira de uma janela aparecer inteiro na seguinte.
    """
    if palavras < 1 or passo < 1:
        raise ValueError("palavras e passo têm de ser ≥ 1")
    ws = texto.split()
    if not ws:
        return []
    if len(ws) <= palavras:
        return [" ".join(ws)]
    inicios = list(range(0, len(ws) - palavras + 1, passo))
    if inicios[-1] + palavras < len(ws):
        inicios.append(len(ws) - palavras)
    return [" ".join(ws[i:i + palavras]) for i in inicios]


def texto_do_item(item: ItemG2) -> str:
    """O que se compara de cada item: o enunciado (as soluções ficam de fora, porque o
    sinal de contaminação semântica que interessa é o problema reescrito)."""
    return "\n".join(item.enunciados)


def _normalizar(x: Any, linhas: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != linhas:
        raise ValueError(f"o codificador tem de devolver uma matriz com {linhas} linhas")
    norma = np.linalg.norm(x, axis=1, keepdims=True)
    # o contrato é devolver linhas normalizadas; normalizar de novo não muda nada nesse
    # caso e protege a conta de um codificador que esqueça
    return x / np.where(norma > 0, norma, 1.0)


def relatar_similaridade(pedacos_de_documento: Sequence[str], itens: Sequence[ItemG2],
                         codificador: Codificador, *,
                         documentos: Sequence[Hashable] | None = None,
                         limiares: Sequence[float] = LIMIARES, lote: int = 512,
                         texto: Callable[[ItemG2], str] = texto_do_item) -> dict[str, Any]:
    """A maior similaridade de cosseno de cada pedaço contra os itens de cada benchmark,
    em contagens acima de cada limiar. Só agregados.

    `documentos`, se dado, diz de que documento é cada pedaço, e as contagens saem
    também por documento distinto (o documento conta se algum pedaço dele passa).
    """
    if documentos is not None and len(documentos) != len(pedacos_de_documento):
        raise ValueError("documentos e pedaços têm de ter o mesmo comprimento")
    textos = [texto(it) for it in itens]
    usados = [i for i, t in enumerate(textos) if t.strip()]
    benches = sorted({itens[i].bench for i in usados})
    emb_itens = _normalizar(codificador([textos[i] for i in usados]), len(usados))
    colunas = {b: np.array([j for j, i in enumerate(usados) if itens[i].bench == b],
                           dtype=np.int64) for b in benches}

    maiores: dict[str, list[np.ndarray]] = {b: [] for b in benches}
    for i0 in range(0, len(pedacos_de_documento), max(1, lote)):
        bloco = list(pedacos_de_documento[i0:i0 + max(1, lote)])
        sim = _normalizar(codificador(bloco), len(bloco)) @ emb_itens.T
        for b, cols in colunas.items():
            maiores[b].append(sim[:, cols].max(axis=1))

    def contar(maior: np.ndarray) -> dict[str, Any]:
        r: dict[str, Any] = {"acima": {f"{t:.2f}": int((maior >= t).sum()) for t in limiares},
                             "maior": round(float(maior.max()), 4) if maior.size else None}
        if documentos is not None:
            r["documentos_acima"] = {
                f"{t:.2f}": len({documentos[k] for k in np.flatnonzero(maior >= t).tolist()})
                for t in limiares}
        return r

    por_bench: dict[str, Any] = {}
    qualquer = np.full(len(pedacos_de_documento), -np.inf, dtype=np.float32)
    for b in benches:
        maior = (np.concatenate(maiores[b]) if maiores[b]
                 else np.zeros(0, dtype=np.float32))
        if maior.size:
            qualquer = np.maximum(qualquer, maior)
        por_bench[b] = {"itens": int(colunas[b].size), **contar(maior)}
    return {"vetor": "semantico (so relatado, DOC-12 §3.7.9 B)",
            "pedacos": len(pedacos_de_documento),
            "documentos": len(set(documentos)) if documentos is not None else None,
            "itens": len(usados), "limiares": [float(t) for t in limiares],
            "por_benchmark": por_bench,
            "qualquer_benchmark": contar(qualquer if benches else np.zeros(0, np.float32))}
