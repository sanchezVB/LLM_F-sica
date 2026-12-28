"""Varredura de descontaminação do corpus do CPT contra os itens do G2 (DOC-12 §3.7.9 B;
DOC-04 §6).

A PRÉ-CONDIÇÃO da medida do ΦGen, na letra do DOC-12 §3.7.9 (B):

    O corpus final é varrido contra TODOS os itens do G2 (dev, teste, reserva e
    exemplos). Sai o documento que:
    - tiver ≥1 13-grama de palavras de um enunciado ou de uma solução. Frase-feita é o
      13-grama presente em ≥3 itens de benchmark ou em >1.000 documentos;
    - contiver a forma canônica de um gabarito com ≥8 fichas.
    O vetor semântico só é relatado. As remoções são publicadas por benchmark.

O DOC-04 §6.2 dá três vetores. Aqui ficam os dois que REMOVEM; o semântico, que só é
relatado, está em `semantico.py`. O núcleo é puro (numpy, pyarrow, sem torch); o
script `scripts/varrer_contaminacao.py` liga os carregadores reais e roda a passada.

## O lacre

Os itens do G2 entram SÓ em memória. Nada aqui escreve, imprime ou registra texto de
item:

- o parcial de cada arquivo guarda referências de documento (a linha no parquet) e ids
  INTERNOS de 13-grama e de gabarito — posições nas tabelas do índice, que só existem
  em memória e são refeitas dos itens a cada execução;
- `itens_atingidos.json` guarda ids de item e é LACRADO: só o SHA-256 dele vai ao
  relatório, como a lista de suspeitos do §3.7.9 (A);
- o relatório só tem agregados;
- os campos de texto do `ItemG2` e as tabelas do índice ficam fora do `repr`, para que
  nem um traceback os mostre.

**Os parciais (`<saida>/parcial/`) e as LINHAS de `remocoes.parquet` também são
lacrados: ninguém abre o texto dos documentos que eles listam até o veredito do ΦGen.**
O corpus não é lacrado, e o parcial diz, para cada id interno de gabarito, TODAS as
linhas que o contêm (e, para cada 13-grama, até 1.001). Cruzar a matemática comum a
esses documentos reconstrói a forma canônica do gabarito de um item de teste, e o
mesmo vale para o texto em volta de um 13-grama (revisão de 2026-12-27, conferido com
um item sintético). Os parciais ficam no disco mesmo assim: trocar a leitura da
frase-feita (abaixo) é refazer só a finalização, a partir deles. Cada parcial e o
relatório (campo `lacre`) dizem isso por escrito.

Este módulo não importa `phifm.eval`: os carregadores do G2 entram por injeção. Além
de deixar os testes usarem itens sintéticos, isso preserva o contrato "camadas em
ordem" do import-linter (pyproject.toml): `phifm.eval.g2_itens` importa
`phifm.verify`, que fica ACIMA de `phifm.corpus`, e o import-linter segue a cadeia.

## Os itens: TODOS os do G2 (DOC-12 §3.7.2)

O §3.7.9 B diz "dev, teste, reserva e exemplos", e o §3.7.2 lista o desenvolvimento:

- **Física.** O UGPhysics por toda lista da partição (dev, teste, reserva,
  teste_g2_2); o OlympiadBench dev (`OE_TO_physics_zh_CEE`) e teste; o PHYBench; o
  SciBench dev (`_sol`) e teste; os exemplos few-shot. No OlympiadBench entram TODAS as
  soluções de cada item: o `g2_itens` expõe só a primeira, e o script acrescenta as
  outras (`solucoes` do objeto do carregador).
- **MMLU.** dev, validation e test: o §3.7.2 põe o dev (285) e o validation (1.531) no
  desenvolvimento do G2.
- **IFEval.** O teste, o dev de 20 instruções escritas pelo projeto (com a chave
  prefixada por `dev/`, para não colidir com as do teste) e o envelope do G2.3 INTEIRO
  — cabeçalho e demonstrações —, como um item de "exemplos": o envelope é lido como o
  código que o usa o lê (o texto todo), sem análise do formato. Cada demonstração é
  trecho dele, então todo 13-grama dela é 13-grama do envelope.
- **EvalPlus.** HumanEval+ e MBPP+ (teste) e o MBPP fora do MBPP+ (o dev, TODAS as
  tarefas, no benchmark `mbpp`): enunciado no formato de prompt que o G2 usa, solução =
  o código de referência.

## Vetor textual: 13-gramas de palavras

A normalização é a CONGELADA do G2 (`phifm.eval.g2.ngramas`): `re.findall(r"\\w+",
texto.lower())` e `" ".join` de 13 palavras seguidas. Aqui ela é refeita para o corpus
inteiro (~156 GB de texto) sem montar uma única cadeia de 13 palavras:

1. **Vocabulário só dos itens.** Cada palavra dos itens ganha um id ≥1; palavra do
   documento fora dele vira 0. Um 13-grama do documento que contenha 0 não pode ser de
   item, e a janela é descartada.
2. **Hash de 64 bits por janela, em numpy:** h = Σⱼ T[idᵢ₊ⱼ]·Cⱼ (mod 2⁶⁴), com T e C
   sorteados de uma semente fixa. Nenhum laço Python por janela; o laço é por palavra
   (o `findall` e o `dict.get`, ambos em C) e por documento.
3. **Conferência exata.** Hash igual só PROPÕE: a janela sai se a tupla de 13 ids for
   igual, elemento a elemento, à do 13-grama do item. Duas tuplas de item com o mesmo
   hash são recusadas na montagem (sorteia-se outra semente), e por isso a tabela tem
   uma tupla por hash e nenhuma ocorrência se perde. A equivalência com
   `g2.ngramas` é provada por teste de propriedade
   (`tests/regression/test_varredura_contaminacao.py`) e conferida pelo script antes de
   cada execução.

**Frase-feita por itens: as duas leituras.** A regra diz "presente em ≥3 itens de
benchmark". Contar itens ao pé da letra isenta o enunciado principal de um problema do
OlympiadBench com ≥3 subquestões: o enunciado de cada subitem é contexto + questão, e o
contexto vira frase-feita dele mesmo (revisão de 2026-12-27: com 3 subitens de um
contexto de 30 palavras, só 6 dos 13-gramas eram buscados, e um documento com o
contexto e os rótulos "(a)", "(b)" ficava). Por decisão do coordenador (2026-12-27), a
leitura PADRÃO conta PROBLEMAS distintos: os subitens do OlympiadBench com o mesmo
contexto (`phifm.eval.g2.agrupar_por_contexto`, que o script aplica em memória a cada
partição e passa no rótulo `problema`) são um problema, e todo outro item é um
problema. O `grupo` do UGPhysics na partição NÃO entra: ele é componente conexo por
13-grama comum, e faria de uma frase genérica uma não-frase-feita. A leitura literal
fica disponível: o índice busca também os 13-gramas que são frase-feita por itens e
não por problemas; a finalização calcula as remoções nas DUAS leituras;
`remocoes.parquet` sai na pedida (padrão: problemas); e o relatório traz as duas, com
`leitura_da_frase_feita`. Como problemas ⊆ itens, frase-feita por problemas implica
frase-feita por itens: esse 13-grama não remove em leitura nenhuma e nem é buscado.

**Frase-feita por documentos:** o 13-grama presente em >1.000 documentos distintos do
corpus varrido, decidido só depois da passada inteira. Para isso o parcial guarda, por
13-grama, a contagem exata de documentos do arquivo e até 1.001 linhas: um 13-grama com
mais de 1.001 linhas num só arquivo já é frase-feita, e as linhas que faltam não
mudariam nenhuma remoção.

## Vetor do gabarito: forma canônica com ≥8 fichas

A forma canônica é `phifm.core.latex.canonical.canonicalizar` (importada, não copiada).
Vale a forma com ≥8 fichas no tokenizer do Qwen3 (`tokenizer.json` da
Qwen3-1.7B-Base, sem fichas especiais), contadas pela biblioteca `tokenizers` quando
ela importa e, senão, por um subprocesso na `.venv-treino` que troca JSON por
stdin/stdout — nada vai a arquivo temporário nem a log.

No documento, cada segmento matemático (`segmentos_matematicos`) é canonicalizado, e
o documento sai se alguma forma válida for SUBCADEIA da forma canônica de algum
segmento. A busca é exata e sem laço por gabarito por segmento: as formas canônicas
dos segmentos de um lote de documentos são juntadas em bytes UTF-8, separadas por
NUL (que nenhuma forma válida contém, então nenhuma ocorrência atravessa segmentos);
cada gabarito cai num balde pela janela w = maior potência de 2 ≤ seu comprimento
(teto 64); por balde, um hash polinomial rolante (mod 2⁶⁴, prefixos em `cumsum`) acha
as posições cujo prefixo de w bytes tem o hash do prefixo de algum gabarito; o hash do
trecho inteiro filtra; e `bytes.startswith` confere. Toda ocorrência verdadeira passa
nas três etapas, então nenhuma se perde; subcadeia de bytes UTF-8 é subcadeia de texto.

**Fronteira numérica** (decisão do coordenador, 2026-12-27). A regra diz "contiver", e
um número contém outro: `1.5\\times10^{-5}` está dentro de `21.5\\times10^{-5}`, e o
Qwen3 parte cada dígito numa ficha, então gabarito numérico passa das 8 fichas com
folga. Por isso: se a forma canônica do gabarito começa com dígito ou `.`, a
ocorrência não pode vir logo depois de um dígito ou `.`; se termina em dígito, não pode
vir logo antes de um dígito. Dígito é ASCII (0–9), conferido por byte: o byte vizinho
de um caractere não ASCII nunca é dígito ASCII, e o NUL entre segmentos também não. O
relatório conta quantos documentos saem só por gabaritos puramente numéricos.

**Segmentos longos.** `canonicalizar` era quadrática no comprimento do segmento, e um
`$` de preço mal pareado faz de um documento inteiro um segmento. Ela ficou linear
(`_remover_espacos`, com teste de propriedade), e mesmo assim cada parcial conta e
cronometra os segmentos com mais de `SEGMENTO_LONGO` caracteres: o relatório dá o total,
para que o tempo da passada fique auditável. Nenhum segmento é truncado, porque isso
quebraria a exatidão.

## Decisões que a regra não especifica (o porquê de cada uma)

- **Itens.** Contam uma vez por (benchmark, id): o mesmo item no `teste` e no
  `teste_g2_2` é um item só, com as duas partições anotadas. Os exemplos few-shot são
  itens de dev (UG-dev para UG, OlympiadBench e PHYBench; SciBench-dev para o SciBench,
  como em `g2_prompt.escolher_exemplos`) e só ganham a partição "exemplos".
- **MMLU.** Enunciado = pergunta + alternativas no formato do G2.3 (`A. …`), sem o
  `Answer:`: os 13-gramas que atravessam da pergunta para as alternativas pegam cópias
  do item formatado, e a letra entre alternativas vira a mesma palavra em `(A)`, `A)` e
  `A.`. A letra do gabarito fica de fora do vetor do gabarito.
- **SciBench.** Os gabaritos são o do corretor (`repr` do valor na unidade) e a
  `resposta_exibida` (o número do livro com a potência de 10, o mesmo que o exemplo
  few-shot mostra); valem os dois porque o documento escreveria o segundo.
- **Segmentos.** Comentários LaTeX NÃO saem (o modelo treina neles); não há o filtro de
  "equação trivial" do `extrair.py`, que perderia gabarito numérico sem operador; `\\\\`
  e `\\$` são mascarados antes de parear delimitadores.
- **Corpus.** Documento = linha de um parquet listado no `checksum_index` do manifesto
  da etapa (os `.json` e `.html` das pastas ficam fora). Antes de listar, a cadeia é
  conferida como o consumidor a confere (`phifm.training.cpt.dados.ler_cadeia`): o
  `hash_raiz` é derivável da lista de etapas, e o BLAKE3 do manifesto de cada etapa é o
  `hash_manifesto` que a raiz registra; senão, `CadeiaQuebrada` antes de horas de
  passada. O BLAKE3 de cada parquet é conferido contra o manifesto antes de varrê-lo, e
  texto nulo conta como vazio.

## A saída (a interface com quem aplica as remoções)

`<saida>/remocoes.parquet`: etapa, arquivo (relativo à pasta da etapa, com `/`), linha
(0-based no parquet), vetor (`13grama`, `gabarito` ou `ambos`), benchmarks (lista);
ordenado por (etapa, arquivo, linha). `<saida>/relatorio.json`: só agregados, com
`sha256_remocoes` (dos bytes de `remocoes.parquet`), `raiz_da_cadeia` (o `hash_raiz`
de `data/processed/MANIFESTO-RAIZ.json`), `parametros.etapas` (as etapas varridas) e
`por_etapa[etapa].arquivos` (quantos parquet da etapa foram varridos).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import multiprocessing as mp
import os
import re
import subprocess
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from phifm.core.latex.canonical import canonicalizar

RAIZ = Path(__file__).resolve().parents[4]
MANIFESTO_RAIZ = RAIZ / "data/processed/MANIFESTO-RAIZ.json"
SAIDA_BASE = RAIZ / "data/processed/descontaminacao"
TOKENIZER = RAIZ / "models/base/Qwen3-1.7B-Base/tokenizer.json"
PYTHON_TREINO = RAIZ / ".venv-treino/Scripts/python.exe"

# ── a regra (DOC-12 §3.7.9 B) ────────────────────────────────────────────────
N = 13                    # 13-gramas de palavras
MIN_ITENS = 3             # frase-feita: presente em ≥3 itens (problemas) de benchmark
MAX_DOCUMENTOS = 1000     # frase-feita: presente em >1.000 documentos
FICHAS_MIN = 8            # gabarito vale com ≥8 fichas no tokenizer do Qwen3
# como contar os "≥3 itens" da frase-feita (ver a docstring): por problemas distintos
# (o padrão, decisão do coordenador em 2026-12-27) ou por itens distintos (a letra)
LEITURAS = ("problemas", "itens")
LEITURA_PADRAO = "problemas"

ETAPAS = ("redpajama_fisica", "openwebmath_fisica", "pes2o_fisica", "redpajama_math_cs")
VETORES = ("13grama", "gabarito", "ambos")
NORMALIZACAO = ("re.findall(r'\\w+', texto.lower()); ' '.join de n palavras seguidas "
                "(phifm.eval.g2.ngramas, congelada)")
PROBLEMA = ("os subitens do OlympiadBench com o mesmo contexto "
            "(phifm.eval.g2.agrupar_por_contexto, em cada partição) são um problema; todo "
            "outro item é um problema (o 'grupo' do UGPhysics da partição não entra)")
FRONTEIRA_NUMERICA = ("forma canônica que começa com dígito ou '.' não casa logo depois de "
                      "dígito ou '.'; que termina em dígito não casa logo antes de dígito "
                      "(dígito ASCII, conferido por byte)")
VETOR_SEMANTICO = "nao medido aqui; relatado a parte (DOC-12 §3.7.9 B)"
LACRE = {
    "itens_atingidos.json": "lacrado: ids de item; só o SHA-256 sai no relatório",
    "parcial/": ("lacrado até o veredito do ΦGen: ninguém abre o texto dos documentos "
                 "listados. Cruzar os documentos de um id interno de gabarito (ou de "
                 "13-grama) reconstrói o gabarito (ou o texto) de um item de teste. Fica "
                 "no disco porque a troca de leitura da frase-feita é refeita a partir "
                 "dele, sem refazer a passada"),
    "remocoes.parquet": ("as LINHAS são lacradas do mesmo jeito: o arquivo serve para "
                         "tirar os documentos do corpus por (etapa, arquivo, linha), e "
                         "ninguém abre o texto dos documentos listados até o veredito"),
    "ate": "o veredito do ΦGen (DOC-12 §3.7.3 e §3.7.9)",
}
LACRE_DO_PARCIAL = ("LACRADO até o veredito do ΦGen: ninguém abre o texto dos documentos "
                    "listados aqui (DOC-12 §3.7.9 B; varredura.py, 'O lacre')")

# ── os itens do G2 ───────────────────────────────────────────────────────────
CONJUNTOS_FISICA = {"olympiadbench": ("dev", "teste"), "phybench": ("teste",),
                    "scibench": ("dev", "teste")}
# de onde vêm os exemplos few-shot de cada benchmark (g2_prompt.escolher_exemplos)
FONTE_DOS_EXEMPLOS = {"ugphysics": "ugphysics", "olympiadbench": "ugphysics",
                      "phybench": "ugphysics", "scibench": "scibench"}
SPLITS_MMLU = ("dev", "validation", "test")
CONJUNTOS_EVALPLUS = (("humaneval", "humaneval_plus"), ("mbpp", "mbpp_plus"))
BENCH_MBPP_DEV = "mbpp"            # o MBPP fora do MBPP+: o dev do EvalPlus
ID_DO_ENVELOPE = "envelope"        # o envelope do IFEval, um item de "exemplos"
_LETRAS = "ABCDEFGHIJ"

# ── execução ─────────────────────────────────────────────────────────────────
VERSAO = 3                     # muda a impressão do índice e invalida os parciais
SEMENTE = 20261227
JANELA_MAX = 64                # teto da janela do balde de gabaritos (bytes)
LINHAS_POR_LEITURA = 64        # linhas por lote do pyarrow
ALVO_DO_LOTE = 4 << 20         # caracteres de texto por lote varrido
LIMITE_DOS_DADOS = 2 << 20     # bytes canônicos por busca de gabarito
BUFFER_PARQUET = 1 << 20       # leitura em fluxo: sem isso, o pyarrow lê a coluna inteira
SEGMENTO_LONGO = 100_000       # caracteres: acima disso o segmento é contado e cronometrado
TRABALHADORES = min(8, max(1, (os.cpu_count() or 2) - 2))
_CACHE_CANONICA_MAX = 200_000
_CACHE_SEGMENTO_MAX = 64       # só segmentos curtos (os que se repetem) vão ao cache


class ParciaisIncompletos(RuntimeError):
    """A finalização só existe sobre a passada inteira: a frase-feita por documentos
    depende de todos os arquivos."""


class CadeiaQuebrada(RuntimeError):
    """O corpus não é o que a cadeia de manifestos atesta (a raiz, o manifesto da etapa
    ou o parquet)."""


# ══════════════════════════════════════════════════════════════════════════════
# §1 — Os itens
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class ItemG2:
    """Um item do G2, só em memória. Os textos ficam fora do `repr`.

    `problema` é o rótulo que junta subitens de um mesmo problema na frase-feita por
    problemas (vazio: o item é o seu próprio problema). Só o OlympiadBench o tem."""

    bench: str
    id: str
    particoes: tuple[str, ...]
    enunciados: tuple[str, ...] = field(default=(), repr=False)
    solucoes: tuple[str, ...] = field(default=(), repr=False)
    gabaritos: tuple[str, ...] = field(default=(), repr=False)
    problema: str = field(default="", repr=False)


@dataclass(frozen=True)
class Carregadores:
    """Os carregadores do G2, por injeção (o núcleo não importa `phifm.eval`).

    - `fisica(bench, conjunto)`: objetos com `bench`, `id`, `enunciado`, `solucao`,
      `gabaritos` e `extra` (os de `phifm.eval.g2_itens.carregar`) e, opcionais,
      `solucoes` (TODAS as soluções do item; a `solucao` entra também) e `problema`
      (rótulo do problema dentro da partição: itens com o mesmo rótulo no mesmo
      benchmark são um problema só). O script dá os dois ao OlympiadBench;
    - `particao()`: o conteúdo de `g2_particao.json` (só as CHAVES do UGPhysics são
      usadas; os valores ficam com o carregador);
    - `exemplos()`: o conteúdo de `g2_exemplos.json`;
    - `mmlu(split)`, `ifeval()`, `evalplus(conjunto)`: os do G2.3 (o teste; no MMLU,
      cada split de `SPLITS_MMLU`);
    - `mbpp_dev()`: as tarefas do MBPP fora do MBPP+ (dicts com `task_id`, `prompt` e
      `canonical_solution`);
    - `ifeval_dev()`: as instruções de dev do IFEval (dicts com `key` e `prompt`);
    - `envelope_ifeval()`: o texto do envelope do IFEval, inteiro.
    """

    fisica: Callable[[str, str], Sequence[Any]]
    particao: Callable[[], Mapping[str, Any]]
    exemplos: Callable[[], Mapping[str, Any]]
    mmlu: Callable[[str], Sequence[Mapping[str, Any]]] | None = None
    ifeval: Callable[[], Sequence[Mapping[str, Any]]] | None = None
    evalplus: Callable[[str], Sequence[Mapping[str, Any]]] | None = None
    mbpp_dev: Callable[[], Sequence[Mapping[str, Any]]] | None = None
    ifeval_dev: Callable[[], Sequence[Mapping[str, Any]]] | None = None
    envelope_ifeval: Callable[[], str] | None = None


def conjuntos_do_ugphysics(particao: Mapping[str, Any]) -> tuple[str, ...]:
    """As chaves de `particao["ugphysics"]` cujo valor é LISTA (dev, teste, reserva,
    teste_g2_2...), descobertas pelo tipo: os valores não são lidos aqui."""
    return tuple(k for k, v in particao["ugphysics"].items() if isinstance(v, list))


def enunciado_mmlu(x: Mapping[str, Any]) -> str:
    """Pergunta + alternativas, no formato do G2.3 (`g2_mmlu.formatar`) sem o `Answer:`."""
    alternativas = "".join(f"{letra}. {str(c).strip()}\n"
                           for letra, c in zip(_LETRAS, x["choices"], strict=False))
    return f"{str(x['question']).strip()}\n{alternativas}"


def _textos(*valores: Any) -> tuple[str, ...]:
    return tuple(str(v) for v in valores if isinstance(v, str) and v.strip())


def montar_itens(car: Carregadores, *, splits_mmlu: Sequence[str] = SPLITS_MMLU,
                 conjuntos_evalplus: Sequence[tuple[str, str]] = CONJUNTOS_EVALPLUS,
                 ) -> list[ItemG2]:
    """Todos os itens do G2, EM MEMÓRIA, um por (benchmark, id).

    Física pelas listas da partição (UGPhysics: toda chave que é lista; OlympiadBench e
    SciBench: dev e teste; PHYBench: teste) e pelos exemplos few-shot; G2.3 pelo MMLU
    (dev, validation e test), IFEval (teste, dev e o envelope), HumanEval+, MBPP+ e o
    MBPP fora do MBPP+ (dev). Um item repetido entre partições é um item só, com as
    partições somadas; se os textos divergirem (não deveriam: o carregador é o mesmo),
    fica a união, que é o lado conservador.
    """
    acum: dict[tuple[str, str], dict[str, list[str]]] = {}

    def juntar(bench: str, id_: str, particao: str, enunciados: tuple[str, ...],
               solucoes: tuple[str, ...], gabaritos: tuple[str, ...],
               problema: str = "") -> None:
        e = acum.setdefault((bench, id_), {"particoes": [], "enunciados": [],
                                           "solucoes": [], "gabaritos": [],
                                           "problemas": []})
        for chave, valores in (("particoes", (particao,)), ("enunciados", enunciados),
                               ("solucoes", solucoes), ("gabaritos", gabaritos),
                               ("problemas", (problema,) if problema else ())):
            for v in valores:
                if v not in e[chave]:
                    e[chave].append(v)

    def de_fisica(it: Any, particao: str) -> None:
        bench = str(it.bench)
        gabs = [g for g in (getattr(it, "gabaritos", ()) or ()) if isinstance(g, str)]
        extra = getattr(it, "extra", None) or {}
        if bench == "scibench" and isinstance(extra.get("resposta_exibida"), str):
            gabs.append(extra["resposta_exibida"])
        problema = getattr(it, "problema", None)
        juntar(bench, str(it.id), particao, _textos(getattr(it, "enunciado", None)),
               _textos(getattr(it, "solucao", None), *(getattr(it, "solucoes", None) or ())),
               tuple(g for g in gabs if g.strip()),
               problema if isinstance(problema, str) else "")

    for conjunto in conjuntos_do_ugphysics(car.particao()):
        for it in car.fisica("ugphysics", conjunto):
            de_fisica(it, conjunto)
    for bench, conjuntos in CONJUNTOS_FISICA.items():
        for conjunto in conjuntos:
            for it in car.fisica(bench, conjunto):
                de_fisica(it, conjunto)

    for alvo, e in sorted((car.exemplos().get("exemplos") or {}).items()):
        fonte = FONTE_DOS_EXEMPLOS.get(alvo)
        if fonte is None:
            raise ValueError(f"exemplos de um benchmark sem fonte conhecida: {alvo!r}")
        for id_ in e.get("ids", []):
            if (fonte, str(id_)) not in acum:
                # o id não é impresso: a lista dos exemplos é do protocolo, não daqui
                raise ValueError(f"um exemplo few-shot de {alvo} não está nos itens de "
                                 f"{fonte}: a partição ou os exemplos mudaram")
            juntar(fonte, str(id_), "exemplos", (), (), ())

    if car.mmlu is not None:
        for split in splits_mmlu:
            for x in car.mmlu(split):
                juntar("mmlu", str(x["id"]), split, (enunciado_mmlu(x),), (), ())
    if car.ifeval is not None:
        for x in car.ifeval():
            juntar("ifeval", str(x["key"]), "teste", _textos(x.get("prompt")), (), ())
    if car.ifeval_dev is not None:
        # as chaves do dev foram escritas pelo projeto e podem repetir as do teste
        for x in car.ifeval_dev():
            juntar("ifeval", f"dev/{x['key']}", "dev", _textos(x.get("prompt")), (), ())
    if car.envelope_ifeval is not None:
        envelope = _textos(car.envelope_ifeval())
        if envelope:
            juntar("ifeval", ID_DO_ENVELOPE, "exemplos", envelope, (), ())
    if car.evalplus is not None:
        for conjunto, bench in conjuntos_evalplus:
            for x in car.evalplus(conjunto):
                juntar(bench, str(x["task_id"]), "teste", _textos(x.get("prompt")),
                       _textos(x.get("canonical_solution")), ())
    if car.mbpp_dev is not None:
        for x in car.mbpp_dev():
            juntar(BENCH_MBPP_DEV, str(x["task_id"]), "dev", _textos(x.get("prompt")),
                   _textos(x.get("canonical_solution")), ())

    # O problema de cada item. Um item com dois rótulos (o mesmo (benchmark, id) em duas
    # partições, o que não deveria acontecer) une os dois problemas: é o lado
    # conservador — menos problemas, menos frase-feita, mais remoção.
    pai: dict[tuple[str, str], tuple[str, str]] = {}

    def representante(x: tuple[str, str]) -> tuple[str, str]:
        while pai.setdefault(x, x) != x:
            pai[x] = pai[pai[x]]
            x = pai[x]
        return x

    for (bench, _), e in acum.items():
        rotulos = [(bench, r) for r in e["problemas"]]
        for r in rotulos[1:]:
            a, b = representante(rotulos[0]), representante(r)
            if a != b:
                pai[max(a, b)] = min(a, b)

    return [ItemG2(b, i, tuple(e["particoes"]), tuple(e["enunciados"]),
                   tuple(e["solucoes"]), tuple(e["gabaritos"]),
                   representante((b, e["problemas"][0]))[1] if e["problemas"] else "")
            for (b, i), e in sorted(acum.items())]


# ══════════════════════════════════════════════════════════════════════════════
# §2 — Vetor textual: 13-gramas
# ══════════════════════════════════════════════════════════════════════════════

_PALAVRA = re.compile(r"\w+")
_ZERO = np.zeros(1, dtype=np.int32)


def palavras(texto: str) -> list[str]:
    """As palavras de `texto` pela normalização CONGELADA do G2 (`g2.ngramas`)."""
    return _PALAVRA.findall(texto.lower())


def ngramas_texto(texto: str, n: int = N) -> set[str]:
    """A forma lenta, igual a `phifm.eval.g2.ngramas`: só para conferência e testes."""
    p = palavras(texto)
    return {" ".join(p[i:i + n]) for i in range(len(p) - n + 1)}


def _ids(ws: Sequence[str], vocab: Mapping[str, int]) -> np.ndarray:
    return np.fromiter(map(vocab.get, ws, itertools.repeat(0)), dtype=np.int32,
                       count=len(ws))


def _hash_janelas(v: np.ndarray, coef: np.ndarray, n: int) -> np.ndarray:
    """h[i] = Σⱼ v[i+j]·coef[j] (mod 2⁶⁴), para cada janela de n posições de `v`."""
    nw = v.shape[0] - n + 1
    h = v[:nw] * coef[0]
    for j in range(1, n):
        h += v[j:j + nw] * coef[j]
    return h


def _hash_linhas(tabela: np.ndarray, gramas: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """O mesmo hash de `_hash_janelas`, para tuplas de ids já montadas (m × n)."""
    if gramas.shape[0] == 0:
        return np.zeros(0, dtype=np.uint64)
    return (tabela[gramas] * coef[None, :]).sum(axis=1, dtype=np.uint64)


def _como_void(linhas: np.ndarray) -> np.ndarray:
    linhas = np.ascontiguousarray(linhas, dtype=np.int32)
    return linhas.view(np.dtype((np.void, 4 * linhas.shape[1]))).ravel()


# ══════════════════════════════════════════════════════════════════════════════
# §3 — Vetor do gabarito
# ══════════════════════════════════════════════════════════════════════════════

AMBIENTES_MATEMATICOS = ("equation", "eqnarray", "align", "alignat", "flalign", "gather",
                         "multline", "displaymath", "math", "dmath", "split")
_AMBIENTE = re.compile(r"\\begin\{(" + "|".join(AMBIENTES_MATEMATICOS) + r")\*?\}(.*?)"
                       r"\\end\{\1\*?\}", re.S)
# display antes de inline, e `$$` antes de `$` (extrair.py §2): `$$…$$` contém `$…$`
_DELIMITADOS = (
    (re.compile(r"\\\[(.*?)\\\]", re.S), "\\["),
    (re.compile(r"\$\$(.*?)\$\$", re.S), "$$"),
    (re.compile(r"\\\((.*?)\\\)", re.S), "\\("),
    (re.compile(r"\$([^$]*)\$"), "$"),
)
SEGMENTOS = ("ambientes " + ", ".join(AMBIENTES_MATEMATICOS) + " (com ou sem *)",
             "\\[...\\]", "$$...$$", "\\(...\\)", "$...$")
# a fronteira numérica, por byte (ver a docstring)
_DIGITOS = frozenset(b"0123456789")
_DIGITO_OU_PONTO = frozenset(b"0123456789.")
# "puramente numérico", só para o diagnóstico do relatório: um número com sinal,
# decimal, expoente `e` e potência de 10 opcionais, na forma canônica
_NUMERICO = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
                       r"(?:(?:\\times)?10\^(?:\{[+-]?\d+\}|[+-]?\d+))?", re.ASCII)
NUMERICO = ("a forma canônica inteira é um número: sinal, decimal, expoente e/ou "
            "(\\times)10^{k} opcionais")


def _colher(padrao: re.Pattern[str], fonte: str, texto: str, saida: list[str]) -> str:
    """Colhe o conteúdo de cada ocorrência (o ÚLTIMO grupo do padrão: nos ambientes o
    primeiro é o nome), tirado do texto ORIGINAL pelas posições, e devolve a fonte com
    as ocorrências trocadas por espaços do mesmo comprimento, para que nada seja
    colhido duas vezes e as posições continuem alinhadas."""
    pedacos: list[str] = []
    fim = 0
    grupo = padrao.groups
    for m in padrao.finditer(fonte):
        a, b = m.span(grupo)
        if b > a:
            saida.append(texto[a:b])
        pedacos.append(fonte[fim:m.start()])
        pedacos.append(" " * (m.end() - m.start()))
        fim = m.end()
    if not pedacos:
        return fonte
    pedacos.append(fonte[fim:])
    return "".join(pedacos)


def segmentos_matematicos(texto: str) -> list[str]:
    """Os segmentos matemáticos do documento, sem os delimitadores.

    Os padrões são os de `canonical.py` (modo matemático e ambientes) mais `flalign` e
    `dmath` do `extrair.py`, na ordem que evita partir uma equação: ambientes, `\\[ \\]`,
    `$$ $$`, `\\( \\)`, `$ $`. Antes de parear, uma cópia de mesmo comprimento mascara
    `\\\\` (quebra de linha: `\\\\[2pt]` não abre display) e `\\$` (cifrão literal: não
    abre nem fecha); o segmento é tirado do texto original. Comentários ficam, e não há
    filtro de tamanho: um gabarito numérico sem operador tem de poder casar.
    """
    if "$" not in texto and "\\" not in texto:
        return []
    fonte = texto.replace("\\\\", "\x02\x02").replace("\\$", "\x02\x02")
    saida: list[str] = []
    if "\\begin" in fonte:
        fonte = _colher(_AMBIENTE, fonte, texto, saida)
    for padrao, marca in _DELIMITADOS:
        if marca in fonte:
            fonte = _colher(padrao, fonte, texto, saida)
    return saida


_CACHE_CANONICA: dict[str, str] = {}


def _canonica(segmento: str) -> str:
    """`canonicalizar`, com cache só para os segmentos curtos (`$x$`, `$\\alpha$`...),
    que são os que se repetem; os longos quase nunca voltam."""
    if len(segmento) > _CACHE_SEGMENTO_MAX:
        return canonicalizar(segmento)
    c = _CACHE_CANONICA.get(segmento)
    if c is None:
        if len(_CACHE_CANONICA) >= _CACHE_CANONICA_MAX:
            _CACHE_CANONICA.clear()
        c = _CACHE_CANONICA[segmento] = canonicalizar(segmento)
    return c


_CODIGO_DO_CONTADOR = (
    "import json, sys\n"
    "from tokenizers import Tokenizer\n"
    "d = json.loads(sys.stdin.buffer.read().decode('ascii'))\n"
    "t = Tokenizer.from_file(d['tokenizer'])\n"
    "e = t.encode_batch(d['textos'], add_special_tokens=False)\n"
    "sys.stdout.write(json.dumps({'fichas': [len(x.ids) for x in e]}))\n"
)


class ContadorDeFichasQwen3:
    """Fichas no tokenizer do Qwen3, sem fichas especiais.

    Usa a biblioteca `tokenizers` quando ela importa; senão, um subprocesso na
    `.venv-treino` que recebe os textos por stdin e devolve as contagens por stdout,
    em JSON ASCII. Nunca arquivo temporário, nunca log: os textos são gabaritos. Se o
    subprocesso falhar, a saída de erro dele NÃO é mostrada, pelo mesmo motivo.
    """

    def __init__(self, tokenizer: Path = TOKENIZER, python_treino: Path = PYTHON_TREINO,
                 em_processo: bool = True):
        self.tokenizer = Path(tokenizer)
        self.python_treino = Path(python_treino)
        self._tok: Any = None
        self.modo = "subprocesso .venv-treino"
        if em_processo:
            try:
                from tokenizers import Tokenizer
            except ImportError:
                pass
            else:
                self._tok = Tokenizer.from_file(str(self.tokenizer))
                self.modo = "tokenizers em processo"

    def __call__(self, textos: Sequence[str]) -> list[int]:
        textos = list(textos)
        if not textos:
            return []
        if self._tok is not None:
            return [len(e.ids) for e in self._tok.encode_batch(textos,
                                                               add_special_tokens=False)]
        if not self.python_treino.exists():
            raise RuntimeError("sem `tokenizers` nesta venv e sem a .venv-treino: não há "
                               "como contar as fichas do gabarito")
        entrada = json.dumps({"tokenizer": str(self.tokenizer), "textos": textos},
                             ensure_ascii=True).encode("ascii")
        r = subprocess.run([str(self.python_treino), "-I", "-c", _CODIGO_DO_CONTADOR],
                           input=entrada, capture_output=True, timeout=900, check=False)
        if r.returncode != 0:
            raise RuntimeError(f"o contador de fichas na .venv-treino saiu com "
                               f"{r.returncode} (a saída de erro não é mostrada: pode "
                               f"conter gabarito)")
        fichas = json.loads(r.stdout.decode("ascii"))["fichas"]
        if len(fichas) != len(textos):
            raise RuntimeError("o contador de fichas devolveu um número errado de contagens")
        return [int(x) for x in fichas]

    def sha256_tokenizer(self) -> str | None:
        return sha256_de(self.tokenizer) if self.tokenizer.exists() else None


# hash polinomial rolante sobre bytes: H(x) = Σₜ (xₜ+1)·Cᵗ (mod 2⁶⁴). Com C ímpar, C tem
# inverso B mod 2⁶⁴, e o hash da janela [i, i+w) sai de prefixos: (Q[i+w] − Q[i])·Bⁱ.
_BASE_C = (int(np.random.default_rng(SEMENTE).integers(1 << 62, 1 << 63)) << 1) | 1
_BASE_B = pow(_BASE_C, -1, 1 << 64)
_POTENCIAS: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _potencias(n: int, c: int = _BASE_C, b: int = _BASE_B) -> tuple[np.ndarray, np.ndarray]:
    """(Cʲ, Bʲ) para j < n, em uint64; cresce dobrando e fica guardado no processo."""
    atual = _POTENCIAS.get(c)
    if atual is None or atual[0].size < n:
        tam = max(n, 1 << 16, 2 * (atual[0].size if atual is not None else 0))
        cp = np.full(tam, c, dtype=np.uint64)
        cp[0] = 1
        np.cumprod(cp, out=cp)
        bp = np.full(tam, b, dtype=np.uint64)
        bp[0] = 1
        np.cumprod(bp, out=bp)
        atual = _POTENCIAS[c] = (cp, bp)
    return atual


def _hash_bytes(dados: bytes) -> np.ndarray:
    """Os hashes de todos os prefixos de `dados` (índice k = hash dos k+1 primeiros)."""
    cp, _ = _potencias(len(dados) + 1)
    x = np.frombuffer(dados, dtype=np.uint8).astype(np.uint64) + np.uint64(1)
    return np.cumsum(x * cp[:len(dados)], dtype=np.uint64)


@dataclass(repr=False)
class BaldeDePadroes:
    """Os gabaritos de uma janela w: hash do prefixo de w bytes (ordenado), id do
    gabarito, hash completo e comprimento, alinhados."""

    w: int
    prefixos: np.ndarray
    ids: np.ndarray
    completos: np.ndarray
    comprimentos: np.ndarray

    def __repr__(self) -> str:
        return f"BaldeDePadroes(w={self.w}, padroes={self.ids.size})"


def _baldes(padroes: Sequence[bytes]) -> tuple[BaldeDePadroes, ...]:
    por_w: dict[int, list[int]] = defaultdict(list)
    for j, p in enumerate(padroes):
        por_w[min(JANELA_MAX, 1 << (len(p).bit_length() - 1))].append(j)
    baldes = []
    for w in sorted(por_w):
        ids = np.array(por_w[w], dtype=np.int64)
        pref = np.empty(ids.size, dtype=np.uint64)
        comp = np.empty(ids.size, dtype=np.uint64)
        tam = np.empty(ids.size, dtype=np.int64)
        for t, j in enumerate(ids.tolist()):
            h = _hash_bytes(padroes[j])
            pref[t], comp[t], tam[t] = h[w - 1], h[-1], len(padroes[j])
        ordem = np.argsort(pref, kind="stable")
        baldes.append(BaldeDePadroes(w, pref[ordem], ids[ordem], comp[ordem], tam[ordem]))
    return tuple(baldes)


# ══════════════════════════════════════════════════════════════════════════════
# §4 — O índice
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(repr=False)
class IndiceBusca:
    """O que os trabalhadores recebem (pelo `initializer`, só em memória): as tabelas
    de busca. Nenhum id de item: quem é dono de cada 13-grama e gabarito fica no
    processo principal (`Indice`)."""

    n: int
    teto: int                       # linhas guardadas por 13-grama por arquivo
    vocab: dict[str, int]
    tabela: np.ndarray              # uint64 (V+1,): o valor de cada id; 0 = fora
    coef: np.ndarray                # uint64 (n,), ímpares
    hashes: np.ndarray              # uint64 (m,), ordenados, sem repetição
    gramas: np.ndarray              # int32 (m, n), alinhado com `hashes`
    padroes: tuple[bytes, ...]      # formas canônicas válidas, em UTF-8, ordenadas
    baldes: tuple[BaldeDePadroes, ...]
    impressao: str = ""

    def __repr__(self) -> str:
        return (f"IndiceBusca(n={self.n}, vocabulario={len(self.vocab)}, "
                f"gramas={self.hashes.size}, gabaritos={len(self.padroes)}, "
                f"impressao={self.impressao[:12]})")

    def bytes_estimados(self) -> int:
        arrays = (self.tabela, self.coef, self.hashes, self.gramas)
        baldes = sum(a.nbytes for b in self.baldes
                     for a in (b.prefixos, b.ids, b.completos, b.comprimentos))
        return (sum(a.nbytes for a in arrays) + baldes + sum(len(p) + 33 for p in self.padroes)
                + sum(len(w) + 120 for w in self.vocab))


@dataclass(repr=False)
class Indice:
    """O índice inteiro, no processo principal: a busca, os itens e os donos.

    Os donos de um 13-grama buscado são TODOS os itens que o têm (`donos_do_grama`):
    na leitura por problemas, um 13-grama abaixo do limiar de problemas pode estar em
    muitos itens (os subitens de um problema), e cada um deles é atingido."""

    busca: IndiceBusca
    itens: tuple[ItemG2, ...]
    donos_inicio: np.ndarray                   # int64 (m+1,)
    donos_itens: np.ndarray                    # int32: índices em `itens`
    difere_entre_leituras: np.ndarray          # bool (m,): frase-feita só por itens
    donos_padroes: tuple[tuple[int, ...], ...]
    padroes_numericos: np.ndarray              # bool (gabaritos válidos,)
    estatisticas: dict[str, Any]
    parametros: dict[str, Any]

    def __repr__(self) -> str:
        return f"Indice(itens={len(self.itens)}, busca={self.busca!r})"

    def donos_do_grama(self, g: int) -> np.ndarray:
        return self.donos_itens[self.donos_inicio[g]:self.donos_inicio[g + 1]]


def _impressao(b: IndiceBusca) -> str:
    """SHA-256 das tabelas: os ids internos dos parciais só valem com o MESMO índice."""
    h = hashlib.sha256()
    h.update(json.dumps({"versao": VERSAO, "n": b.n, "teto": b.teto, "base": _BASE_C,
                         "janela_max": JANELA_MAX,
                         "fronteira_numerica": FRONTEIRA_NUMERICA}).encode())
    for w in sorted(b.vocab, key=b.vocab.__getitem__):
        h.update(w.encode("utf-8", "surrogatepass") + b"\n")
    for a in (b.tabela, b.coef, b.hashes, b.gramas):
        h.update(np.ascontiguousarray(a).tobytes())
    for p in b.padroes:
        h.update(len(p).to_bytes(8, "little") + p)
    return h.hexdigest()


def _construir_textual(itens: Sequence[ItemG2], n: int, min_itens: int, semente: int
                       ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray,
                                  dict[str, Any]]:
    """As tabelas de busca dos 13-gramas que NÃO são frase-feita por problemas, com os
    donos de cada um (todos os itens, em CSR) e a marca dos que são frase-feita por
    itens (a leitura literal), alinhados com a tabela."""
    if min_itens < 1:
        raise ValueError("min_itens tem de ser ≥ 1")
    textos = [[palavras(t) for t in (*it.enunciados, *it.solucoes)] for it in itens]
    vocab = {w: i + 1 for i, w in
             enumerate(sorted({w for por_item in textos for ws in por_item for w in ws}))}
    # o problema de cada item, denso: o rótulo dentro do benchmark, ou o próprio item
    chaves: dict[tuple[str, str, str], int] = {}
    problema_do_item = np.array(
        [chaves.setdefault((it.bench, "p", it.problema) if it.problema
                           else (it.bench, "i", it.id), len(chaves)) for it in itens],
        dtype=np.int64)
    n_problemas = max(1, len(chaves))

    linhas, dono = [], []
    for k, por_item in enumerate(textos):
        janelas = [sliding_window_view(_ids(ws, vocab), n) for ws in por_item if len(ws) >= n]
        if janelas:
            unicas = np.unique(_como_void(np.concatenate(janelas)))
            linhas.append(unicas)
            dono.append(np.full(unicas.size, k, dtype=np.int32))
    if linhas:
        todas = np.concatenate(linhas)
        dono_por_linha = np.concatenate(dono)
        unicas, inversa, contagem = np.unique(todas, return_inverse=True, return_counts=True)
        inversa = inversa.reshape(-1)
        gramas_todos = unicas.view(np.int32).reshape(-1, n)
    else:
        dono_por_linha = np.zeros(0, dtype=np.int32)
        inversa = contagem = np.zeros(0, dtype=np.int64)
        gramas_todos = np.zeros((0, n), dtype=np.int32)

    # itens distintos de cada 13-grama (`contagem`: um par (13-grama, item) por linha) e
    # problemas distintos (os pares (13-grama, problema), sem repetição)
    if contagem.size:
        pares = np.unique(inversa.astype(np.int64) * n_problemas
                          + problema_do_item[dono_por_linha])
        problemas = np.bincount(pares // n_problemas, minlength=contagem.size)
    else:
        problemas = np.zeros(0, dtype=np.int64)
    frase_itens = contagem >= min_itens
    frase_problemas = problemas >= min_itens
    fica = ~frase_problemas                       # os buscados: removem em alguma leitura

    # os donos dos buscados, agrupados por 13-grama (na ordem dos índices dos 13-gramas)
    ordem = np.argsort(inversa, kind="stable")
    donos_seq = dono_por_linha[ordem][fica[inversa[ordem]]]
    cont_fica = contagem[fica]
    gramas = np.ascontiguousarray(gramas_todos[fica])
    difere = frase_itens[fica]

    for tentativa in range(16):
        rng = np.random.default_rng([semente, tentativa])
        top = np.iinfo(np.uint64).max
        tabela = rng.integers(0, top, size=len(vocab) + 1, dtype=np.uint64, endpoint=True)
        coef = rng.integers(0, top, size=n, dtype=np.uint64, endpoint=True) | np.uint64(1)
        hashes = _hash_linhas(tabela, gramas, coef)
        if np.unique(hashes).size == hashes.size:
            break
    else:  # pragma: no cover - 16 colisões seguidas em 64 bits não acontecem
        raise RuntimeError("colisão de hash entre 13-gramas de itens em 16 sementes")
    ordem_h = np.argsort(hashes, kind="stable")

    # os donos na ordem final (a do hash), em CSR: os de g ficam em
    # donos_itens[donos_inicio[g]:donos_inicio[g+1]]
    cnt = cont_fica[ordem_h]
    ini = (np.cumsum(cont_fica) - cont_fica)[ordem_h]
    acumulado = np.cumsum(cnt)
    idx = np.arange(int(cnt.sum()), dtype=np.int64) + np.repeat(ini - (acumulado - cnt), cnt)
    donos_itens = donos_seq[idx].astype(np.int32)
    donos_inicio = np.concatenate(([0], acumulado)).astype(np.int64)

    benches = sorted({it.bench for it in itens})
    bench_do_item = np.array([benches.index(it.bench) for it in itens], dtype=np.int32)
    por_bench = {}
    for ib, b in enumerate(benches):
        sel = bench_do_item[dono_por_linha] == ib if dono_por_linha.size else np.zeros(0, bool)
        distintos = np.unique(inversa[sel]) if sel.any() else np.zeros(0, np.int64)
        por_bench[b] = {"distintos": int(distintos.size),
                        "frase_feita_por_problemas": int(frase_problemas[distintos].sum()),
                        "frase_feita_por_itens": int(frase_itens[distintos].sum())}
    tabelas = {"vocab": vocab, "tabela": tabela, "coef": coef, "hashes": hashes[ordem_h],
               "gramas": gramas[ordem_h]}
    est = {"vocabulario": len(vocab), "distintos_nos_itens": int(contagem.size),
           "frase_feita_por_problemas": int(frase_problemas.sum()),
           "frase_feita_por_itens": int(frase_itens.sum()),
           "diferem_entre_leituras": int(difere.sum()),
           "buscados": int(fica.sum()), "por_benchmark": por_bench}
    return tabelas, donos_inicio, donos_itens, difere[ordem_h], est


def _construir_gabaritos(itens: Sequence[ItemG2], contar_fichas: Callable[[Sequence[str]],
                         Sequence[int]], fichas_min: int
                         ) -> tuple[tuple[bytes, ...], tuple[tuple[int, ...], ...],
                                    np.ndarray, dict]:
    por_forma: dict[str, set[int]] = defaultdict(set)
    formas_do_gabarito: list[tuple[str, str]] = []      # (bench, forma) por gabarito
    est: dict[str, Counter] = defaultdict(Counter)
    for k, it in enumerate(itens):
        for g in it.gabaritos:
            est[it.bench]["gabaritos"] += 1
            c = canonicalizar(g)
            if not c or "\x00" in c:
                est[it.bench]["forma_vazia"] += 1
                continue
            por_forma[c].add(k)
            formas_do_gabarito.append((it.bench, c))
    formas = sorted(por_forma)
    fichas = dict(zip(formas, contar_fichas(formas), strict=True)) if formas else {}
    validas = {f for f in formas if fichas[f] >= fichas_min}
    distintas: dict[str, set[str]] = defaultdict(set)
    for bench, c in formas_do_gabarito:
        if c in validas:
            est[bench]["validos"] += 1
            distintas[bench].add(c)
        else:
            est[bench]["abaixo_do_minimo"] += 1
    pares = sorted((f.encode("utf-8", "surrogatepass"), f) for f in validas)
    padroes = tuple(p for p, _ in pares)
    donos = tuple(tuple(sorted(por_forma[f])) for _, f in pares)
    numericos = np.array([bool(_NUMERICO.fullmatch(f)) for _, f in pares], dtype=bool)
    por_bench = {b: {"gabaritos": est[b]["gabaritos"], "forma_vazia": est[b]["forma_vazia"],
                     "abaixo_do_minimo": est[b]["abaixo_do_minimo"],
                     "validos": est[b]["validos"],
                     "formas_validas_distintas": len(distintas[b]),
                     "formas_validas_numericas": sum(bool(_NUMERICO.fullmatch(f))
                                                     for f in distintas[b])}
                 for b in sorted({it.bench for it in itens})}
    return padroes, donos, numericos, {
        "formas_distintas": len(formas), "formas_validas_distintas": len(padroes),
        "formas_validas_numericas": int(numericos.sum()), "por_benchmark": por_bench}


def construir_indice(itens: Sequence[ItemG2], *,
                     contar_fichas: Callable[[Sequence[str]], Sequence[int]],
                     n: int = N, min_itens: int = MIN_ITENS, fichas_min: int = FICHAS_MIN,
                     max_documentos: int = MAX_DOCUMENTOS, semente: int = SEMENTE) -> Indice:
    """O índice dos dois vetores, a partir dos itens (em memória).

    `min_itens` é o limiar da frase-feita por itens, em problemas (a leitura padrão) e
    em itens (a literal); qualquer valor ≥ 1 vale, porque os donos de cada 13-grama
    buscado são guardados todos."""
    itens = tuple(itens)
    chaves = [(it.bench, it.id) for it in itens]
    if len(set(chaves)) != len(chaves):
        raise ValueError("itens repetidos por (benchmark, id): use montar_itens")
    tab, donos_inicio, donos_itens, difere, est_g = _construir_textual(itens, n, min_itens,
                                                                       semente)
    padroes, donos_padroes, numericos, est_k = _construir_gabaritos(itens, contar_fichas,
                                                                     fichas_min)
    busca = IndiceBusca(n=n, teto=max_documentos + 1, padroes=padroes,
                        baldes=_baldes(padroes), **tab)
    busca.impressao = _impressao(busca)

    por_bench: dict[str, dict[str, Any]] = {}
    problemas_do_bench: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for it in itens:
        e = por_bench.setdefault(it.bench, {"itens": 0, "problemas": 0,
                                            "por_particao": Counter(), "solucoes": 0,
                                            "com_solucao": 0, "com_gabarito": 0})
        e["itens"] += 1
        e["por_particao"].update(it.particoes)
        e["solucoes"] += len(it.solucoes)
        e["com_solucao"] += bool(it.solucoes)
        e["com_gabarito"] += bool(it.gabaritos)
        problemas_do_bench[it.bench].add(("p", it.problema) if it.problema else ("i", it.id))
    for b, e in por_bench.items():
        e["problemas"] = len(problemas_do_bench[b])
        e["por_particao"] = dict(sorted(e["por_particao"].items()))
    est = {"itens": {"total": len(itens), "por_benchmark": dict(sorted(por_bench.items()))},
           "gramas": est_g, "gabaritos": est_k,
           "memoria_do_indice_por_trabalhador_mb": round(busca.bytes_estimados() / 1e6, 1)}
    parametros = {"n": n, "min_itens_frase_feita": min_itens,
                  "frase_feita_por_itens": {
                      "problemas": f"≥{min_itens} problemas distintos (leitura padrão): "
                                   + PROBLEMA,
                      "itens": f"≥{min_itens} itens distintos (a leitura literal)"},
                  "max_documentos_frase_feita": max_documentos, "fichas_min": fichas_min,
                  "normalizacao": NORMALIZACAO,
                  "forma_canonica": "phifm.core.latex.canonical.canonicalizar",
                  "fronteira_numerica_do_gabarito": FRONTEIRA_NUMERICA,
                  "segmentos_matematicos": list(SEGMENTOS), "janela_max_gabarito": JANELA_MAX,
                  "segmento_longo_caracteres": SEGMENTO_LONGO, "versao": VERSAO}
    return Indice(busca, itens, donos_inicio, donos_itens, difere, donos_padroes, numericos,
                  est, parametros)


# ══════════════════════════════════════════════════════════════════════════════
# §5 — A busca num lote de documentos (roda no trabalhador)
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class ResultadoDoLote:
    """Pares (documento do lote, id interno), sem repetição, e contadores."""

    gramas_doc: np.ndarray
    gramas_id: np.ndarray
    padroes_doc: np.ndarray
    padroes_id: np.ndarray
    segmentos: int = 0
    falhas_canonizacao: int = 0
    segmentos_longos: int = 0              # com mais de SEGMENTO_LONGO caracteres
    segundos_segmentos_longos: float = 0.0  # canonizando os longos
    maior_segmento: int = 0                # caracteres
    segundos_13grama: float = 0.0
    segundos_gabarito: float = 0.0
    # Ocorrências que SÓ a fronteira numérica recusou (o gabarito dentro de outro
    # número): não removem, e servem ao diagnóstico da leitura literal na finalização.
    poupados_doc: np.ndarray = field(default_factory=lambda: _VAZIO)
    poupados_id: np.ndarray = field(default_factory=lambda: _VAZIO)


_VAZIO = np.zeros(0, dtype=np.int64)


def _buscar_gramas(a: np.ndarray, busca: IndiceBusca) -> tuple[np.ndarray, np.ndarray]:
    """(posição, id do 13-grama) de cada janela de `a` que É um 13-grama buscado."""
    n, m = busca.n, busca.hashes.size
    if a.size < n or m == 0:
        return _VAZIO, _VAZIO
    zeros = np.concatenate(([0], np.cumsum(a == 0, dtype=np.int64)))
    pos = np.flatnonzero(zeros[n:] == zeros[:-n])          # janelas sem palavra de fora
    if pos.size == 0:
        return _VAZIO, _VAZIO
    h = _hash_janelas(busca.tabela[a], busca.coef, n)[pos]
    k = np.searchsorted(busca.hashes, h)
    np.minimum(k, m - 1, out=k)
    ok = busca.hashes[k] == h
    pos, k = pos[ok], k[ok]
    if pos.size:
        ok = (sliding_window_view(a, n)[pos] == busca.gramas[k]).all(axis=1)
        pos, k = pos[ok], k[ok]
    return pos.astype(np.int64), k.astype(np.int64)


def _buscar_padroes(dados: bytes, busca: IndiceBusca,
                    poupados: list[tuple[int, int]] | None = None,
                    ) -> tuple[np.ndarray, np.ndarray]:
    """(posição, id do gabarito) de TODAS as ocorrências dos gabaritos em `dados` que
    respeitam a fronteira numérica (ver a docstring do módulo).

    `poupados`, se dado, recebe (posição, id) das ocorrências que só a fronteira recusou:
    a leitura literal de "contém a forma canônica" (substring pura) as contaria."""
    n = len(dados)
    if n == 0 or not busca.padroes:
        return _VAZIO, _VAZIO
    _, bp = _potencias(n + 1)
    q = np.zeros(n + 1, dtype=np.uint64)
    q[1:] = _hash_bytes(dados)
    achados_pos: list[int] = []
    achados_id: list[int] = []
    for balde in busca.baldes:
        w = balde.w
        if n < w:
            continue
        nw = n - w + 1
        hw = (q[w:] - q[:nw]) * bp[:nw]
        k = np.searchsorted(balde.prefixos, hw)
        np.minimum(k, balde.prefixos.size - 1, out=k)
        cand = np.flatnonzero(balde.prefixos[k] == hw)
        if cand.size == 0:
            continue
        hv = hw[cand]
        esq = np.searchsorted(balde.prefixos, hv, side="left")
        cont = np.searchsorted(balde.prefixos, hv, side="right") - esq
        pos = np.repeat(cand, cont)
        kb = np.repeat(esq, cont) + (np.arange(pos.size) - np.repeat(np.cumsum(cont) - cont,
                                                                      cont))
        fim = pos + balde.comprimentos[kb]
        dentro = fim <= n
        pos, kb, fim = pos[dentro], kb[dentro], fim[dentro]
        ok = (q[fim] - q[pos]) * bp[pos] == balde.completos[kb]
        for p, j in zip(pos[ok].tolist(), balde.ids[kb[ok]].tolist(), strict=True):
            padrao = busca.padroes[j]
            if not dados.startswith(padrao, p):
                continue
            f = p + len(padrao)
            # `1.5…` dentro de `21.5…` ou de `0.1.5…`; `…10^8` dentro de `…10^85`
            dentro_de_outro_numero = (
                (p > 0 and padrao[0] in _DIGITO_OU_PONTO and dados[p - 1] in _DIGITO_OU_PONTO)
                or (f < n and padrao[-1] in _DIGITOS and dados[f] in _DIGITOS))
            if dentro_de_outro_numero:
                if poupados is not None:
                    poupados.append((p, j))
                continue
            achados_pos.append(p)
            achados_id.append(j)
    return np.array(achados_pos, dtype=np.int64), np.array(achados_id, dtype=np.int64)


def _pares_unicos(doc: np.ndarray, ids: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    if doc.size == 0:
        return _VAZIO, _VAZIO
    u = np.unique(doc.astype(np.int64) * m + ids)
    return u // m, u % m


def varrer_textos(textos: Sequence[str], busca: IndiceBusca, *,
                  vetores: Iterable[str] = ("13grama", "gabarito")) -> ResultadoDoLote:
    """Os dois vetores num lote de documentos (o índice do documento é a posição no lote).

    13-grama: os ids de todos os documentos vão para um vetor só, com um 0 entre um
    documento e o seguinte, para que nenhuma janela atravesse documentos. Gabarito: as
    formas canônicas dos segmentos, juntadas por NUL, em blocos de até
    `LIMITE_DOS_DADOS` bytes; os segmentos com mais de `SEGMENTO_LONGO` caracteres são
    contados e cronometrados.
    """
    vetores = set(vetores)
    r = ResultadoDoLote(_VAZIO, _VAZIO, _VAZIO, _VAZIO)
    if "13grama" in vetores and busca.hashes.size:
        t0 = time.perf_counter()
        blocos: list[np.ndarray] = []
        inicios = np.zeros(len(textos) + 1, dtype=np.int64)
        get = busca.vocab.get
        total = 0
        for d, t in enumerate(textos):
            ws = _PALAVRA.findall(t.lower()) if t else []
            blocos.append(np.fromiter(map(get, ws, itertools.repeat(0)), dtype=np.int32,
                                      count=len(ws)))
            blocos.append(_ZERO)
            total += len(ws) + 1
            inicios[d + 1] = total
        a = np.concatenate(blocos) if blocos else np.zeros(0, dtype=np.int32)
        pos, k = _buscar_gramas(a, busca)
        doc = np.searchsorted(inicios, pos, side="right") - 1
        r.gramas_doc, r.gramas_id = _pares_unicos(doc, k, busca.hashes.size)
        r.segundos_13grama = time.perf_counter() - t0
    if "gabarito" in vetores and busca.padroes:
        t0 = time.perf_counter()
        limiar = SEGMENTO_LONGO
        partes: list[bytes] = []
        for t in textos:
            canon = []
            for s in (segmentos_matematicos(t) if t else ()):
                r.segmentos += 1
                r.maior_segmento = max(r.maior_segmento, len(s))
                t1 = time.perf_counter() if len(s) > limiar else None
                try:
                    c = _canonica(s)
                except Exception:  # noqa: BLE001 - contada e relatada, nunca calada
                    r.falhas_canonizacao += 1
                    c = ""
                if t1 is not None:
                    r.segmentos_longos += 1
                    r.segundos_segmentos_longos += time.perf_counter() - t1
                if c:
                    canon.append(c)
            partes.append("\x00".join(canon).encode("utf-8", "surrogatepass"))
        docs, ids, pdocs, pids = [], [], [], []
        i0 = 0
        while i0 < len(partes):
            i1, tam = i0 + 1, len(partes[i0]) + 1
            while i1 < len(partes) and tam + len(partes[i1]) + 1 <= LIMITE_DOS_DADOS:
                tam += len(partes[i1]) + 1
                i1 += 1
            bloco = partes[i0:i1]
            inicio_bloco = np.cumsum([0] + [len(p) + 1 for p in bloco[:-1]])
            poupados: list[tuple[int, int]] = []
            pos, pid = _buscar_padroes(b"\x00".join(bloco), busca, poupados)
            docs.append(i0 + np.searchsorted(inicio_bloco, pos, side="right") - 1)
            ids.append(pid)
            if poupados:
                pp = np.array([x for x, _ in poupados], dtype=np.int64)
                pdocs.append(i0 + np.searchsorted(inicio_bloco, pp, side="right") - 1)
                pids.append(np.array([j for _, j in poupados], dtype=np.int64))
            i0 = i1
        if docs:
            r.padroes_doc, r.padroes_id = _pares_unicos(np.concatenate(docs),
                                                        np.concatenate(ids), len(busca.padroes))
        if pdocs:
            r.poupados_doc, r.poupados_id = _pares_unicos(
                np.concatenate(pdocs), np.concatenate(pids), len(busca.padroes))
        r.segundos_gabarito = time.perf_counter() - t0
    return r


# ══════════════════════════════════════════════════════════════════════════════
# §6 — O corpus e a passada
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class ArquivoDoCorpus:
    etapa: str
    arquivo: str             # relativo à pasta da etapa, com '/'
    caminho: Path
    blake3: str | None       # o do checksum_index; None = não conferir


def sha256_de(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while bloco := f.read(1 << 22):
            h.update(bloco)
    return h.hexdigest()


def listar_arquivos(etapas: Sequence[str] = ETAPAS, *, raiz: Path = RAIZ,
                    manifesto_raiz: Path | None = None) -> tuple[list[ArquivoDoCorpus], str]:
    """Os parquet de cada etapa, pelo `checksum_index` do manifesto da etapa (não por
    glob), e o `hash_raiz` da cadeia — CONFERIDA antes, como o consumidor a confere
    (`phifm.training.cpt.dados.ler_cadeia`), com as funções da própria cadeia
    (`canonical_hash` e `hash_arquivo`, o BLAKE3 de `phifm.core.schema`):

    - o `hash_raiz` tem de ser derivável da lista de etapas da raiz;
    - o BLAKE3 do manifesto de cada etapa pedida tem de ser o `hash_manifesto` que a
      raiz registra para ela.

    Sem isso, um manifesto de etapa reescrito depois da raiz (uma refiltragem que troca
    um parquet e atualiza o `_manifesto_etapa.json` sem regenerar o MANIFESTO-RAIZ)
    passaria pela conferência do BLAKE3 de cada parquet, e a varredura carimbaria a
    raiz antiga: o consumidor recusaria só depois de horas de passada. Aqui a recusa é
    `CadeiaQuebrada`, antes de ler qualquer parquet.
    """
    from phifm.core.schema.manifest import canonical_hash
    from phifm.core.schema.reprodutibilidade import ManifestoRaiz, hash_arquivo

    caminho_raiz = Path(manifesto_raiz or raiz / "data/processed/MANIFESTO-RAIZ.json")
    try:
        mr = ManifestoRaiz.model_validate_json(caminho_raiz.read_text(encoding="utf-8"))
    except ValueError as e:     # o ValidationError do pydantic é ValueError
        raise CadeiaQuebrada(f"{caminho_raiz.name} não é um MANIFESTO-RAIZ válido") from e
    recalculado = canonical_hash([e.model_dump(mode="json") for e in mr.etapas])
    if recalculado != mr.hash_raiz:
        raise CadeiaQuebrada(f"{caminho_raiz.name}: a lista de etapas dá {recalculado[:16]}… "
                             f"e o arquivo diz {mr.hash_raiz[:16]}…; a raiz foi editada à mão")
    por_nome = {e.etapa: e for e in mr.etapas}
    arquivos: list[ArquivoDoCorpus] = []
    for etapa in etapas:
        if etapa not in por_nome:
            raise ValueError(f"a etapa {etapa!r} não está no MANIFESTO-RAIZ")
        ref = por_nome[etapa]
        caminho_manifesto = raiz / ref.caminho
        if not caminho_manifesto.is_file():
            raise CadeiaQuebrada(f"o manifesto da etapa {etapa!r} não existe: "
                                 f"{caminho_manifesto}")
        h = hash_arquivo(caminho_manifesto)
        if h != ref.hash_manifesto:
            raise CadeiaQuebrada(
                f"o manifesto de {etapa!r} tem BLAKE3 {h[:16]}… e a raiz registra "
                f"{ref.hash_manifesto[:16]}…: o manifesto mudou depois da raiz (regere o "
                f"MANIFESTO-RAIZ com scripts/manifesto_corpus.py --construir)")
        me = json.loads(caminho_manifesto.read_text(encoding="utf-8"))
        pasta = raiz / me["raiz"] if me.get("raiz") else caminho_manifesto.parent
        for rel, b3 in sorted(me["checksum_index"].items()):
            rel = rel.replace("\\", "/")
            if rel.endswith(".parquet"):
                arquivos.append(ArquivoDoCorpus(etapa, rel, pasta / rel, b3))
    return arquivos, mr.hash_raiz


def caminho_do_parcial(saida: Path, a: ArquivoDoCorpus) -> Path:
    return Path(saida) / "parcial" / a.etapa / f"{a.arquivo}.json"


def _gravar_atomico(caminho: Path, conteudo: bytes) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(caminho.name + ".tmp")
    tmp.write_bytes(conteudo)
    for tentativa in range(5):
        try:
            os.replace(tmp, caminho)
            return
        except PermissionError:  # o Windows segura o destino por um instante (antivírus)
            if tentativa == 4:
                raise
            time.sleep(0.2 * (tentativa + 1))


def ler_parcial(saida: Path, a: ArquivoDoCorpus, busca: IndiceBusca) -> dict | None:
    """O parcial do arquivo, se ele ainda vale: mesmo parquet (tamanho, mtime e BLAKE3
    do manifesto), mesmo índice e teto suficiente. Senão, None (refazer).

    O parcial é LACRADO (ver a docstring do módulo): só o código o lê."""
    p = caminho_do_parcial(saida, a)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        st = a.caminho.stat()
    except (OSError, ValueError):
        return None
    ok = (d.get("versao") == VERSAO and d.get("etapa") == a.etapa
          and d.get("arquivo") == a.arquivo and d.get("tamanho") == st.st_size
          and d.get("mtime_ns") == st.st_mtime_ns
          and d.get("impressao_do_indice") == busca.impressao
          and d.get("teto_de_documentos", 0) >= busca.teto
          and (a.blake3 is None or d.get("blake3") == a.blake3))
    return d if ok else None


_BUSCA: IndiceBusca | None = None


def _iniciar_trabalhador(busca: IndiceBusca, pool_do_sistema: bool = False) -> None:
    """`initializer` do Pool: o índice chega em memória, uma vez por processo."""
    global _BUSCA
    _BUSCA = busca
    if pool_do_sistema:
        # medido em 2026-12-27 num parquet de 1,3 GB: o mimalloc retém ~60 MB a mais
        import pyarrow as pa

        pa.set_memory_pool(pa.system_memory_pool())


def _lotes(caminho: Path) -> Iterable[tuple[list[str], int]]:
    """(textos, bytes UTF-8) em lotes de ~`ALVO_DO_LOTE` caracteres, lendo o parquet em
    fluxo: só a coluna `texto`, sem `pre_buffer` e com `buffer_size`."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(caminho), buffer_size=BUFFER_PARQUET, pre_buffer=False)
    lote: list[str] = []
    tam = nbytes = 0
    for rb in pf.iter_batches(batch_size=LINHAS_POR_LEITURA, columns=["texto"],
                              use_threads=False):
        col = rb.column(0)
        nbytes += int(pc.sum(pc.binary_length(col)).as_py() or 0)
        for t in col.to_pylist():
            t = t or ""
            lote.append(t)
            tam += len(t)
            if tam >= ALVO_DO_LOTE:
                yield lote, nbytes
                lote, tam, nbytes = [], 0, 0
    if lote or nbytes:
        yield lote, nbytes


def _varrer_arquivo(tarefa: dict[str, Any]) -> dict[str, Any]:
    """Um parquet → um parcial (gravado de forma atômica, LACRADO). Roda no trabalhador."""
    from phifm.core.schema.reprodutibilidade import hash_arquivo

    busca = _BUSCA
    if busca is None:
        raise RuntimeError("trabalhador sem índice: _iniciar_trabalhador não rodou")
    t0 = time.perf_counter()
    caminho = Path(tarefa["caminho"])
    st = caminho.stat()
    b3 = None
    if tarefa.get("blake3"):
        b3 = hash_arquivo(caminho)
        if b3 != tarefa["blake3"]:
            raise CadeiaQuebrada(f"{tarefa['etapa']}/{tarefa['arquivo']}: o BLAKE3 não é o "
                                 f"do manifesto da etapa")
    gramas: dict[int, list[Any]] = {}
    gabs: dict[int, list[int]] = defaultdict(list)
    poupados: dict[int, list[int]] = defaultdict(list)
    docs = nbytes = segs = falhas = longos = maior = 0
    t13 = tgab = tlongos = 0.0
    for textos, b in _lotes(caminho):
        r = varrer_textos(textos, busca)
        for d, g in zip((docs + r.gramas_doc).tolist(), r.gramas_id.tolist(), strict=True):
            e = gramas.get(g)
            if e is None:
                gramas[g] = [1, [d]]
            else:
                e[0] += 1
                if len(e[1]) < busca.teto:
                    e[1].append(d)
        for d, g in zip((docs + r.padroes_doc).tolist(), r.padroes_id.tolist(), strict=True):
            gabs[g].append(d)
        for d, g in zip((docs + r.poupados_doc).tolist(), r.poupados_id.tolist(),
                        strict=True):
            poupados[g].append(d)
        docs += len(textos)
        nbytes += b
        segs += r.segmentos
        falhas += r.falhas_canonizacao
        longos += r.segmentos_longos
        maior = max(maior, r.maior_segmento)
        t13 += r.segundos_13grama
        tgab += r.segundos_gabarito
        tlongos += r.segundos_segmentos_longos
    st2 = caminho.stat()
    if (st2.st_size, st2.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
        raise CadeiaQuebrada(f"{tarefa['etapa']}/{tarefa['arquivo']} mudou durante a leitura")
    total = time.perf_counter() - t0
    parcial = {
        "lacre": LACRE_DO_PARCIAL,
        "versao": VERSAO, "etapa": tarefa["etapa"], "arquivo": tarefa["arquivo"],
        "tamanho": st.st_size, "mtime_ns": st.st_mtime_ns, "blake3": b3,
        "impressao_do_indice": busca.impressao, "teto_de_documentos": busca.teto,
        "documentos": docs, "bytes_texto": nbytes, "segmentos": segs,
        "falhas_canonizacao": falhas, "segmentos_longos": longos, "maior_segmento": maior,
        "gramas": [[g, e[0], e[1]] for g, e in sorted(gramas.items())],
        "gabaritos": [[g, sorted(set(v))] for g, v in sorted(gabs.items())],
        "gabaritos_poupados_pela_fronteira": [[g, sorted(set(v))]
                                              for g, v in sorted(poupados.items())],
        "segundos": {"total": round(total, 3), "13grama": round(t13, 3),
                     "gabarito": round(tgab, 3), "segmentos_longos": round(tlongos, 3),
                     "leitura_e_resto": round(max(0.0, total - t13 - tgab), 3)},
        "gravado_em": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _gravar_atomico(Path(tarefa["parcial"]), json.dumps(parcial).encode("utf-8"))
    return {"etapa": tarefa["etapa"], "arquivo": tarefa["arquivo"], "documentos": docs,
            "bytes_texto": nbytes, "com_13grama": len({d for e in gramas.values()
                                                        for d in e[1]}),
            "com_gabarito": len({d for v in gabs.values() for d in v}),
            "segmentos_longos": longos, "segundos_segmentos_longos": round(tlongos, 1),
            "maior_segmento": maior, "segundos": round(total, 1)}


def varrer(busca: IndiceBusca, arquivos: Sequence[ArquivoDoCorpus], saida: Path, *,
           trabalhadores: int = TRABALHADORES, limite_arquivos: int | None = None,
           ao_terminar: Callable[[dict[str, Any], int, int], None] | None = None,
           ) -> dict[str, int]:
    """A passada: um parcial por parquet, retomável (o que já vale é pulado).

    Com `trabalhadores` > 1, um Pool *spawn* (o Windows não tem fork) recebe o índice
    pelo `initializer`; o trabalhador é `_varrer_arquivo`, deste módulo importável.
    """
    valido = [ler_parcial(saida, a, busca) is not None for a in arquivos]
    feitos = [a for a, v in zip(arquivos, valido, strict=True) if v]
    pendentes = [a for a, v in zip(arquivos, valido, strict=True) if not v]
    if limite_arquivos is not None:
        pendentes = pendentes[:max(0, limite_arquivos)]
    # o maior primeiro (escalonamento LPT): um parquet de 360 MB do arXiv leva minutos, e
    # deixá-lo para o fim prenderia a passada num trabalhador só. O limite acima escolhe
    # QUAIS arquivos (na ordem do manifesto); isto só muda a ORDEM em que rodam.
    pendentes = sorted(pendentes, key=lambda a: -a.caminho.stat().st_size)
    tarefas = [{"etapa": a.etapa, "arquivo": a.arquivo, "caminho": str(a.caminho),
                "blake3": a.blake3, "parcial": str(caminho_do_parcial(saida, a))}
               for a in pendentes]
    feitos_agora = 0
    if tarefas and trabalhadores <= 1:
        _iniciar_trabalhador(busca)
        for t in tarefas:
            r = _varrer_arquivo(t)
            feitos_agora += 1
            if ao_terminar:
                ao_terminar(r, feitos_agora, len(tarefas))
    elif tarefas:
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(trabalhadores, len(tarefas)), initializer=_iniciar_trabalhador,
                      initargs=(busca, True)) as pool:
            for r in pool.imap_unordered(_varrer_arquivo, tarefas):
                feitos_agora += 1
                if ao_terminar:
                    ao_terminar(r, feitos_agora, len(tarefas))
    return {"arquivos": len(arquivos), "ja_feitos": len(feitos),
            "processados_agora": feitos_agora,
            "faltam": len(arquivos) - len(feitos) - feitos_agora}


# ══════════════════════════════════════════════════════════════════════════════
# §7 — A finalização
# ══════════════════════════════════════════════════════════════════════════════

Ref = tuple[int, int]          # (arquivo na lista, linha no parquet)


def _faixa(k: int) -> str:
    return ("1" if k == 1 else "2-10" if k <= 10 else "11-100" if k <= 100
            else "101-1000" if k <= 1000 else ">1000")


def finalizar(indice: Indice, arquivos: Sequence[ArquivoDoCorpus], saida: Path, *,
              raiz_da_cadeia: str, leitura: str = LEITURA_PADRAO,
              extras: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Junta os parciais e grava `remocoes.parquet`, `itens_atingidos.json` (lacrado) e
    `relatorio.json` (só agregados). Recusa se faltar parcial válido de algum arquivo.

    As remoções e os itens atingidos saem na `leitura` pedida da frase-feita por itens
    ("problemas", o padrão, ou "itens", a literal); o relatório traz as duas. Trocar de
    leitura é rodar esta função de novo sobre os MESMOS parciais: a passada não muda.
    """
    if leitura not in LEITURAS:
        raise ValueError(f"leitura {leitura!r} desconhecida: use uma de {LEITURAS}")
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.perf_counter()
    busca = indice.busca
    saida = Path(saida)
    parciais = [(a, ler_parcial(saida, a, busca)) for a in arquivos]
    faltam = sum(d is None for _, d in parciais)
    if faltam:
        raise ParciaisIncompletos(f"faltam {faltam} de {len(arquivos)} arquivos com parcial "
                                  f"válido: rode a passada até o fim antes de finalizar")

    m = busca.hashes.size
    cont = np.zeros(m, dtype=np.int64)
    refs: dict[int, list[Ref]] = defaultdict(list)
    refs_gab: dict[int, list[Ref]] = defaultdict(list)
    refs_poupados: dict[int, list[Ref]] = defaultdict(list)
    por_etapa: dict[str, Counter] = {}
    tempos: Counter = Counter()
    gravados = []
    for ia, (a, d) in enumerate(parciais):
        e = por_etapa.setdefault(a.etapa, Counter())
        e["arquivos"] += 1
        e["documentos_lidos"] += d["documentos"]
        e["bytes_texto"] += d["bytes_texto"]
        e["segmentos_matematicos"] += d["segmentos"]
        e["falhas_canonizacao"] += d["falhas_canonizacao"]
        e["segmentos_longos"] += d["segmentos_longos"]
        e["maior_segmento"] = max(e["maior_segmento"], d["maior_segmento"])
        e["segundos_segmentos_longos"] += d["segundos"].get("segmentos_longos", 0.0)
        tempos.update(d["segundos"])
        gravados.append(d["gravado_em"])
        for g, n_docs, linhas in d["gramas"]:
            cont[g] += n_docs
            lst = refs[g]
            if len(lst) < busca.teto:
                lst.extend((ia, x) for x in linhas[:busca.teto - len(lst)])
        for g, linhas in d["gabaritos"]:
            refs_gab[g].extend((ia, x) for x in linhas)
        for g, linhas in d["gabaritos_poupados_pela_fronteira"]:
            refs_poupados[g].extend((ia, x) for x in linhas)

    frase_doc = cont > busca.teto - 1
    difere = indice.difere_entre_leituras
    itens = indice.itens
    todos_benches = sorted({it.bench for it in itens})

    # O vetor do gabarito é o mesmo nas duas leituras.
    docs_gab: dict[Ref, set[str]] = defaultdict(set)
    gabs_do_doc: dict[Ref, list[int]] = defaultdict(list)
    atingidos_gab: set[int] = set()
    for g, lst in refs_gab.items():
        donos = indice.donos_padroes[g]
        atingidos_gab.update(donos)
        benches = {itens[i].bench for i in donos}
        for ref in lst:
            docs_gab[ref].update(benches)
            gabs_do_doc[ref].append(g)

    # O do 13-grama, nas duas: a literal pula os 13-gramas que são frase-feita por itens.
    docs13: dict[str, dict[Ref, set[str]]] = {nome: defaultdict(set) for nome in LEITURAS}
    atingidos13: dict[str, set[int]] = {nome: set() for nome in LEITURAS}
    for g, lst in refs.items():
        if frase_doc[g]:
            continue
        if len(lst) != cont[g]:   # invariante: abaixo do teto, nenhuma linha foi cortada
            raise RuntimeError("parcial inconsistente: contagem ≠ linhas de um 13-grama")
        donos = indice.donos_do_grama(g).tolist()
        benches = {itens[i].bench for i in donos}
        for nome in LEITURAS:
            if nome == "itens" and difere[g]:
                continue
            atingidos13[nome].update(donos)
            alvo = docs13[nome]
            for ref in lst:
                alvo[ref].update(benches)

    def remocoes_da(nome: str) -> dict[Ref, tuple[set[str], set[str]]]:
        r = {ref: (b13, docs_gab.get(ref, set())) for ref, b13 in docs13[nome].items()}
        for ref, bgab in docs_gab.items():
            if ref not in r:
                r[ref] = (set(), bgab)
        return r

    def resumo(rem: dict[Ref, tuple[set[str], set[str]]], atingidos: set[int]
               ) -> dict[str, Any]:
        pb: dict[str, Counter] = defaultdict(Counter)
        vetores: Counter = Counter()
        for b13, bgab in rem.values():
            vetores["ambos" if b13 and bgab else ("13grama" if b13 else "gabarito")] += 1
            for b in b13 | bgab:
                pb[b]["documentos_removidos"] += 1
                pb[b]["13grama"] += b in b13
                pb[b]["gabarito"] += b in bgab
        ating = Counter(itens[i].bench for i in atingidos)
        return {"documentos_removidos": len(rem),
                "por_vetor": {v: vetores[v] for v in VETORES},
                "itens_atingidos": len(atingidos),
                "por_benchmark": {b: {"documentos_removidos": pb[b]["documentos_removidos"],
                                      "por_vetor": {"13grama": pb[b]["13grama"],
                                                    "gabarito": pb[b]["gabarito"]},
                                      "itens_atingidos": ating[b]}
                                  for b in todos_benches}}

    remocoes = {nome: remocoes_da(nome) for nome in LEITURAS}
    atingidos_por_leitura = {nome: atingidos13[nome] | atingidos_gab for nome in LEITURAS}
    rem = remocoes[leitura]
    atingidos = atingidos_por_leitura[leitura]

    # Diagnósticos SÓ RELATADOS (não mudam nenhuma remoção), na leitura pedida. O
    # gabarito não tem frase-feita na regra (o filtro dele é o das ≥8 fichas): um
    # gabarito genérico (`\frac{1}{2}mv^{2}` tem 10 fichas) pode tirar dezenas de
    # milhares de documentos de Física legítima, e quem decide isso é o dono do
    # protocolo. Então se conta quantos gabaritos passam do mesmo limiar de documentos da
    # frase-feita do 13-grama, e quantos documentos saem SÓ por eles; e quantos saem SÓ
    # por gabaritos puramente numéricos (a fronteira numérica já vale na busca).
    docs_por_gab = {g: len(lst) for g, lst in refs_gab.items()}
    frequentes = {g for g, k in docs_por_gab.items() if k > busca.teto - 1}
    numericos = indice.padroes_numericos
    so_frequente: Counter = Counter()
    so_numerico: Counter = Counter()
    for ref, (b13, _) in rem.items():
        if b13:
            continue
        gs = gabs_do_doc[ref]
        benches = {itens[i].bench for g in gs for i in indice.donos_padroes[g]}
        if all(g in frequentes for g in gs):
            so_frequente["total"] += 1
            so_frequente.update(benches)
        if all(numericos[g] for g in gs):
            so_numerico["total"] += 1
            so_numerico.update(benches)
    faixas = Counter(_faixa(k) for k in docs_por_gab.values())
    # E a fronteira numérica: os documentos que a leitura literal (substring pura)
    # removeria A MAIS, porque neles o gabarito só aparece dentro de outro número. Quem
    # já sai por outro motivo, ou pelo mesmo gabarito noutra posição, não conta.
    poupados_por_ref: dict[Ref, set[str]] = defaultdict(set)
    for g, lst in refs_poupados.items():
        benches = {itens[i].bench for i in indice.donos_padroes[g]}
        for ref in lst:
            if ref not in rem:
                poupados_por_ref[ref].update(benches)
    so_fronteira: Counter = Counter()
    for benches in poupados_por_ref.values():
        so_fronteira["total"] += 1
        so_fronteira.update(benches)

    linhas_saida = []
    for (ia, linha), (b13, bgab) in rem.items():
        a = parciais[ia][0]
        vetor = "ambos" if b13 and bgab else ("13grama" if b13 else "gabarito")
        linhas_saida.append((a.etapa, a.arquivo, linha, vetor, sorted(b13 | bgab)))
        por_etapa[a.etapa][vetor] += 1
    linhas_saida.sort(key=lambda x: (x[0], x[1], x[2]))

    saida.mkdir(parents=True, exist_ok=True)
    tabela = pa.table({
        "etapa": pa.array([x[0] for x in linhas_saida], pa.string()),
        "arquivo": pa.array([x[1] for x in linhas_saida], pa.string()),
        "linha": pa.array([x[2] for x in linhas_saida], pa.int64()),
        "vetor": pa.array([x[3] for x in linhas_saida], pa.string()),
        "benchmarks": pa.array([x[4] for x in linhas_saida], pa.list_(pa.string())),
    })
    tmp = saida / "remocoes.parquet.tmp"
    pq.write_table(tabela, tmp, compression="zstd")
    os.replace(tmp, saida / "remocoes.parquet")
    sha_remocoes = sha256_de(saida / "remocoes.parquet")

    por_item_bench: dict[str, list[str]] = {b: [] for b in todos_benches}
    for i in atingidos:
        por_item_bench[itens[i].bench].append(itens[i].id)
    lacrado = {b: sorted(v) for b, v in por_item_bench.items()}
    _gravar_atomico(saida / "itens_atingidos.json",
                    (json.dumps(lacrado, ensure_ascii=False, indent=1, sort_keys=True)
                     + "\n").encode("utf-8"))
    sha_itens = sha256_de(saida / "itens_atingidos.json")

    resumos = {nome: resumo(remocoes[nome], atingidos_por_leitura[nome]) for nome in LEITURAS}
    presentes = cont > 0
    eficazes = {"problemas": presentes & ~frase_doc,
                "itens": presentes & ~frase_doc & ~difere}
    for nome in LEITURAS:
        resumos[nome]["gramas_eficazes"] = int(eficazes[nome].sum())
    longos = {e: {"quantos": c["segmentos_longos"],
                  "segundos": round(c["segundos_segmentos_longos"], 1),
                  "maior_segmento_caracteres": c["maior_segmento"]}
              for e, c in sorted(por_etapa.items())}
    relatorio = {
        "o_que_e": ("varredura de descontaminação do corpus do CPT contra os itens do G2 "
                    "(DOC-12 §3.7.9 B; DOC-04 §6): só agregados; o texto dos itens nunca "
                    "sai da memória"),
        "leitura_da_frase_feita": leitura,
        "parametros": {**indice.parametros, "etapas": sorted({a.etapa for a in arquivos}),
                       "conferencia_blake3_dos_parquets": all(a.blake3 for a in arquivos),
                       **(dict(extras or {}).get("parametros") or {})},
        "itens": indice.estatisticas["itens"],
        "gramas": {**indice.estatisticas["gramas"],
                   "presentes_no_corpus": int(presentes.sum()),
                   "frase_feita_por_documentos": int(frase_doc.sum()),
                   "ocorrencias_em_frase_feita_por_documentos": int(cont[frase_doc].sum()),
                   "eficazes": int(eficazes[leitura].sum())},
        "gabaritos": {**indice.estatisticas["gabaritos"],
                      "presentes_no_corpus": len(refs_gab),
                      "documentos_por_gabarito": {f: faixas[f] for f in
                                                  ("1", "2-10", "11-100", "101-1000", ">1000")},
                      "so_relatado_frequentes": {
                          "limiar_de_documentos": busca.teto - 1,
                          "gabaritos_acima_do_limiar": len(frequentes),
                          "documentos_removidos_so_por_eles": so_frequente["total"],
                          "por_benchmark": {b: so_frequente[b] for b in todos_benches
                                            if so_frequente[b]},
                          "nota": ("a regra tira estes documentos (DOC-12 §3.7.9 B); a conta "
                                   "só mostra quanto da remoção vem de gabaritos genéricos")},
                      "so_relatado_numericos": {
                          "definicao": NUMERICO,
                          "gabaritos_numericos_presentes": sum(bool(numericos[g])
                                                               for g in refs_gab),
                          "documentos_removidos_so_por_eles": so_numerico["total"],
                          "por_benchmark": {b: so_numerico[b] for b in todos_benches
                                            if so_numerico[b]},
                          "nota": ("diagnóstico: documentos cujo ÚNICO motivo de saída são "
                                   "gabaritos puramente numéricos, já com a fronteira "
                                   "numérica aplicada")},
                      "so_relatado_fronteira": {
                          "gabaritos_com_ocorrencia_poupada": len(refs_poupados),
                          "documentos_que_so_a_fronteira_poupou": so_fronteira["total"],
                          "por_benchmark": {b: so_fronteira[b] for b in todos_benches
                                            if so_fronteira[b]},
                          "nota": ("a leitura literal de 'contém a forma canônica' "
                                   "(substring pura, sem a fronteira numérica) removeria "
                                   "estes documentos a mais: neles o gabarito só aparece "
                                   "dentro de outro número (1.5×10⁻⁵ em 21.5×10⁻⁵)")}},
        "leituras": {
            "escolhida": leitura,
            **resumos,
            "gramas_que_diferem": {
                "no_indice": int(difere.sum()),
                "presentes_no_corpus": int((presentes & difere).sum()),
                "eficazes": int((presentes & difere & ~frase_doc).sum()),
                "o_que_e": ("13-gramas buscados que são frase-feita por itens e não por "
                            "problemas: removem na leitura por problemas e não na literal")},
            "documentos_que_diferem": len(remocoes["problemas"].keys()
                                          - remocoes["itens"].keys()),
            "nota": ("as duas leituras vêm dos MESMOS parciais; a por problemas remove tudo "
                     "o que a literal remove e mais os documentos acima"),
        },
        "por_etapa": {e: {"arquivos": c["arquivos"], "documentos_lidos": c["documentos_lidos"],
                          "bytes_texto": c["bytes_texto"],
                          "segmentos_matematicos": c["segmentos_matematicos"],
                          "falhas_canonizacao": c["falhas_canonizacao"],
                          "segmentos_longos": c["segmentos_longos"],
                          "documentos_removidos": {"13grama": c["13grama"],
                                                   "gabarito": c["gabarito"],
                                                   "ambos": c["ambos"],
                                                   "total": c["13grama"] + c["gabarito"]
                                                   + c["ambos"]}}
                      for e, c in sorted(por_etapa.items())},
        "por_benchmark": {b: {"documentos_removidos": x["documentos_removidos"],
                              "por_vetor": x["por_vetor"],
                              "itens_atingidos": len(lacrado[b]),
                              "itens": indice.estatisticas["itens"]["por_benchmark"][b]["itens"]}
                          for b, x in resumos[leitura]["por_benchmark"].items()},
        "total": {"documentos_lidos": sum(c["documentos_lidos"] for c in por_etapa.values()),
                  "bytes_texto": sum(c["bytes_texto"] for c in por_etapa.values()),
                  "documentos_removidos": len(linhas_saida),
                  "itens_atingidos": len(atingidos)},
        "nota_por_benchmark": ("um documento atribuído a mais de um benchmark conta em cada "
                               "um; a soma por benchmark pode passar do total"),
        "segmentos_longos": {
            "limiar_de_caracteres": SEGMENTO_LONGO,
            "quantos": sum(x["quantos"] for x in longos.values()),
            "segundos_canonizando": round(sum(c["segundos_segmentos_longos"]
                                              for c in por_etapa.values()), 1),
            "maior_segmento_caracteres": max((x["maior_segmento_caracteres"]
                                              for x in longos.values()), default=0),
            "por_etapa": longos,
            "nota": ("segmentos matemáticos acima do limiar, contados e cronometrados em "
                     "cada parcial; nenhum é truncado")},
        "lacre": LACRE,
        "sha256_remocoes": sha_remocoes,
        "sha256_itens_atingidos": sha_itens,
        "impressao_do_indice": busca.impressao,
        "raiz_da_cadeia": raiz_da_cadeia,
        "passada": {"primeiro_parcial": min(gravados) if gravados else None,
                    "ultimo_parcial": max(gravados) if gravados else None,
                    "segundos_de_trabalhador": {k: round(v, 1) for k, v in sorted(tempos.items())}},
        "vetor_semantico": VETOR_SEMANTICO,
    }
    for k, val in dict(extras or {}).items():
        if k != "parametros":
            relatorio[k] = val
    relatorio["finalizado_em"] = datetime.now(UTC).isoformat(timespec="seconds")
    relatorio["segundos_da_finalizacao"] = round(time.perf_counter() - t0, 2)
    _gravar_atomico(saida / "relatorio.json",
                    (json.dumps(relatorio, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return relatorio


# ══════════════════════════════════════════════════════════════════════════════
# §8 — Conferência da normalização contra a referência congelada
# ══════════════════════════════════════════════════════════════════════════════

_TEXTOS_DE_CONFERENCIA = (
    "A partícula de massa m desliza sem atrito num plano inclinado de ângulo θ e "
    "chega ao fim com velocidade v; calcule a altura h do plano em função de v e g.",
    "İSTANBUL straße STRASSE ΣΟΦΙΑΣ ΟΔΟΣ ǅemal ﬁnal café cafe\u0301 x_1 __init__ "
    "物理学 的 能量 守恒 ²³ ٣ 12 345 $E = mc^2$ \\frac{a}{b} \n\n fim do texto, ok.",
    "the quick brown fox jumps over the lazy dog and then the quick brown fox jumps "
    "again over the lazy dog while the lazy dog sleeps under the old oak tree today",
)


def conferir_normalizacao(referencia: Callable[[str, int], set[str]], n: int = N) -> None:
    """Prova curta, a cada execução, de que a busca rápida acha EXATAMENTE os n-gramas
    da referência (`phifm.eval.g2.ngramas`) em textos com acentos, grego, CJK, dígitos,
    sublinhado, LaTeX e caixa especial. Levanta se divergir."""
    itens = [ItemG2("conferencia", str(i), ("teste",), (t,), (), ())
             for i, t in enumerate(_TEXTOS_DE_CONFERENCIA)]
    ind = construir_indice(itens, contar_fichas=lambda ts: [0] * len(ts), n=n)
    inv = {i: w for w, i in ind.busca.vocab.items()}
    esperado_itens = set().union(*(referencia(t, n) for t in _TEXTOS_DE_CONFERENCIA))
    achado_itens = {" ".join(inv[int(x)] for x in linha) for linha in ind.busca.gramas}
    if achado_itens != esperado_itens:
        raise AssertionError("os n-gramas dos itens divergem da normalização congelada")
    docs = [t.upper() + " " + t for t in _TEXTOS_DE_CONFERENCIA] + ["", "nada aqui"]
    r = varrer_textos(docs, ind.busca, vetores=("13grama",))
    for d, t in enumerate(docs):
        esperado = referencia(t, n) & esperado_itens
        achado = {" ".join(inv[int(x)] for x in ind.busca.gramas[g])
                  for g in r.gramas_id[r.gramas_doc == d].tolist()}
        if achado != esperado:
            raise AssertionError("a busca rápida diverge da normalização congelada")
