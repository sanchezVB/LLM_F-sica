"""Regressão de `canonical._remover_espacos`: a versão linear dá a MESMA saída da anterior.

A anterior (copiada abaixo, LITERALMENTE, como referência) copiava o prefixo e rodava
`_FIM_DE_MACRO.search` nele a cada espaço: quadrática no comprimento. A varredura de
descontaminação (DOC-12 §3.7.9 B) manda a `canonicalizar` qualquer trecho entre dois `$`, e
um `$` de preço mal pareado faz de um documento inteiro um segmento; medido em 2026-12-27:
178 mil caracteres levavam 1 s, e um documento de 2,3 M caracteres levaria minutos.

O que fica trancado:

1. **Saída idêntica** em cadeias aleatórias com macros, espaços de todo tipo (inclusive os
   Unicode que o `\\s` pega e o `\\n` que o `$` da regex antiga trata à parte), letras ASCII
   e não ASCII, barras, dígitos e chaves; e exaustivamente em todas as cadeias curtas de um
   alfabeto que cobre os casos de fronteira.
2. **`canonicalizar` idêntica** com uma e outra versão no lugar.
3. **Linear**: um milhão de caracteres em poucos segundos (a anterior levaria ~30 s).
"""
from __future__ import annotations

import itertools
import random
import re
import sys
import time
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from phifm.core.latex import canonical  # noqa: E402

# ── a implementação anterior, copiada literalmente de canonical.py (até 2026-12-27) ──

_ESPACOS = re.compile(r"\s+")
_FIM_DE_MACRO = re.compile(r"\\[A-Za-z]+$")


def _remover_espacos(s: str) -> str:
    """Remove espaço, preservando o que delimita nome de macro.

    Em modo matemático o LaTeX ignora espaço na renderização: `m a` e `ma`
    produzem o mesmo resultado. Mas o espaço é o que termina o nome de uma
    macro — `\\pi x` sem ele vira `\\pix`, macro distinta e inexistente.

    Regra: o espaço só sobrevive entre `\\nome` e uma letra.
    """
    partes: list[str] = []
    i = 0
    for m in _ESPACOS.finditer(s):
        partes.append(s[i:m.start()])
        precisa = bool(_FIM_DE_MACRO.search(s[: m.start()])) and bool(
            s[m.end():m.end() + 1].isalpha()
        )
        if precisa:
            partes.append(" ")
        i = m.end()
    partes.append(s[i:])
    return "".join(partes)


referencia = _remover_espacos

# ── geradores ────────────────────────────────────────────────────────────────

MACROS = ["\\pi", "\\alpha", "\\frac", "\\a", "\\Z", "\\mathrm", "\\mathbf", "\\times",
          "\\cdot", "\\quad", "\\left", "\\right", "\\sqrt", "\\hbar", "\\vec", "\\x"]
ESPACOS = [" ", " ", " ", "  ", "\t", "\n", "\n\n", "\r", "\r\n", "\x0b", "\x0c", "\x1c",
           "\x1f", "\x85", "\xa0", "\u2002", "\u2009", "\u2028", "\u3000", " \n ", "\n "]
LETRAS = ["a", "b", "x", "y", "Z", "Q", "é", "ß", "Ω", "ω", "ж", "物", "İ", "ǅ", "ª", "ﬁ",
          "\u0301", "ǅemal", "ab", "XYZ"]
OUTROS = ["\\", "\\\\", "\\,", "\\;", "\\ ", "\\{", "{", "}", "^", "_", "$", "&", "=", "+",
          "-", ".", ",", "(", ")", "0", "1", "9", "٣", "²", "12", "3.5", "%", "'", "~"]
FICHAS = MACROS + ESPACOS + LETRAS + OUTROS


def cadeia(rng: random.Random, k: int) -> str:
    return "".join(rng.choice(FICHAS) for _ in range(k))


@pytest.mark.parametrize("semente", range(8))
def test_saida_identica_em_cadeias_aleatorias(semente):
    rng = random.Random(semente)
    for _ in range(4000):
        s = cadeia(rng, rng.randint(0, 60))
        assert canonical._remover_espacos(s) == referencia(s), repr(s)


def test_saida_identica_em_todas_as_cadeias_curtas():
    """Exaustivo até 5 caracteres num alfabeto com cada caso de fronteira: barra, letra
    ASCII nas duas caixas, letra não ASCII (que é alfabética mas não fecha macro),
    espaço comum, `\\n` (o caso do `$`), espaço Unicode, dígito e chave."""
    alfabeto = ["\\", "a", "Z", "é", " ", "\n", "\u3000", "1", "{"]
    for k in range(6):
        for t in itertools.product(alfabeto, repeat=k):
            s = "".join(t)
            assert canonical._remover_espacos(s) == referencia(s), repr(s)


@pytest.mark.parametrize("semente", [101, 102])
def test_canonicalizar_identica_com_as_duas_versoes(semente, monkeypatch):
    rng = random.Random(semente)
    latex = ["\\frac{1}{2} m v^{2}", "E = mc^2", "\\begin{align} a &= b \\\\ c &= d \\end{align}",
             "$x$", "\\pi x", "\\alpha\\,\\beta", "\\mathbf{A} \\cdot \\mathbf{B}", "a \\cdot b",
             "x^{ 2 }", "\\left( x \\right)", "\\label{eq}", "\\quad", "\\dfrac{a}{b}", "\\ne"]
    entradas = []
    for _ in range(1500):
        partes = [rng.choice(latex + FICHAS) for _ in range(rng.randint(0, 25))]
        entradas.append(rng.choice([" ", "", "\n"]).join(partes))
    novas = [canonical.canonicalizar(s) for s in entradas]
    monkeypatch.setattr(canonical, "_remover_espacos", referencia)
    antigas = [canonical.canonicalizar(s) for s in entradas]
    assert novas == antigas


def test_linear_em_um_milhao_de_caracteres():
    rng = random.Random(7)
    pedacos = ["\\pi x", "a b", "\\alpha  y", "1 2", "{ } ", "\\frac {a} {b}", "é f"]
    s = " ".join(rng.choice(pedacos) for _ in range(160_000))
    assert len(s) > 1_000_000
    t0 = time.perf_counter()
    canonical._remover_espacos(s)
    segundos = time.perf_counter() - t0
    # linear: ~0,1–0,5 s; a anterior (quadrática) levaria ~30 s neste tamanho
    assert segundos < 10, f"{segundos:.1f} s em {len(s):,} caracteres"
    # e a mesma saída num trecho em que a referência ainda é rápida
    trecho = s[:20_000]
    assert canonical._remover_espacos(trecho) == referencia(trecho)
