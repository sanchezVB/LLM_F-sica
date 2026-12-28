#!/usr/bin/env python3
"""A varredura de descontaminação do corpus do CPT (DOC-12 §3.7.9 B; DOC-04 §6).

    .venv\\Scripts\\python.exe scripts\\varrer_contaminacao.py --so-indice
    .venv\\Scripts\\python.exe scripts\\varrer_contaminacao.py --limite-arquivos 2 --saida <tmp>
    .venv\\Scripts\\python.exe scripts\\varrer_contaminacao.py --saida <pasta>        # a passada
    .venv\\Scripts\\python.exe scripts\\varrer_contaminacao.py --saida <pasta> --finalizar
    .venv\\Scripts\\python.exe scripts\\varrer_contaminacao.py --saida <pasta> --finalizar --leitura itens

O núcleo está em `phifm.corpus.decontaminate.varredura`; aqui só a ligação com os
carregadores do G2 (`g2_itens`, `g2_mmlu`, `g2_ifeval`, `g2_evalplus`), com o manifesto
do corpus e com a linha de comando.

## Os itens: TODOS os do G2 (DOC-12 §3.7.2 e §3.7.9 B)

- **Física:** `g2_itens.carregar`. No OlympiadBench, um adaptador AQUI (o núcleo não
  importa `phifm.eval`) lê os mesmos parquet que o carregador congelado lê, casa pelo
  mesmo id — conferindo que o conjunto de ids bate; o erro mostra só contagens — e
  acrescenta a cada item TODAS as soluções (o carregador expõe só a primeira) e o
  problema a que ele pertence: `g2.agrupar_por_contexto`, em memória, em cada partição
  (a frase-feita por problemas; ver a docstring do núcleo).
- **MMLU:** dev, validation e test (`g2_mmlu.carregar`).
- **IFEval:** o teste (`g2_ifeval.carregar()`), o dev de 20 instruções
  (`g2_ifeval.carregar(configs/eval/g2_ifeval_dev20.jsonl)`, o mesmo do
  `medir_g2_ifeval.py dev`) e o envelope INTEIRO (`g2_ifeval.ENVELOPE`, lido como
  `g2_ifeval.consulta` o lê: cabeçalho e demonstrações, sem análise do formato).
- **EvalPlus:** HumanEval+ e MBPP+ (`g2_evalplus.carregar`) e o MBPP fora do MBPP+ —
  TODAS as tarefas, pela regra de `medir_g2_evalplus.sobreposicao`: as de
  `data/raw/benchmarks/mbpp/full/*.parquet` cujo `task_id` não é o `Mbpp/<n>` de uma do
  MBPP+. O enunciado é o prompt no formato de `medir_g2_evalplus.tarefas_dev` (a
  descrição e o 1º assert entre aspas triplas); a solução é o `code`.

## As duas fases

1. **A passada** (sem `--finalizar`): um parcial por parquet em `<saida>/parcial/`,
   gravado de forma atômica, com referências de documento e ids internos — nunca
   texto. É RETOMÁVEL: rodar de novo pula os parciais que ainda valem (mesmo parquet,
   mesmo índice) e refaz o resto. `--limite-arquivos` limita quantos pendentes entram
   nesta execução (ensaio). A saída padrão tem a data de HOJE no nome: para retomar
   noutro dia, passe a mesma `--saida`.
2. **A finalização** (`--finalizar`): só depois da passada inteira, porque a
   frase-feita por documentos (>1.000) depende de todos os arquivos. Grava
   `remocoes.parquet`, `itens_atingidos.json` (LACRADO: nunca impresso; só o SHA-256
   vai ao relatório) e `relatorio.json` (só agregados).

Antes de listar os parquet, a cadeia de manifestos é conferida (o `hash_raiz` é
derivável da raiz, e o manifesto de cada etapa é o que a raiz registra): uma cadeia
quebrada sai com código 2 antes de qualquer leitura.

## A leitura da frase-feita

`--leitura problemas` (o padrão) conta os "≥3 itens" da frase-feita em problemas
distintos; `--leitura itens` é a letra da regra. O índice e os parciais servem às duas:
trocar de leitura é rodar `--finalizar --leitura ...` de novo, sem refazer a passada. O
relatório traz as duas leituras em `leituras`, e `remocoes.parquet` sai na pedida.

## O que se imprime, e o lacre

Só contagens e agregados: nenhum texto de item, nenhum id de item. Os itens do G2 só
existem em memória, e o índice é refeito deles a cada execução (~segundos). Os parciais
e as linhas de `remocoes.parquet` são LACRADOS até o veredito do ΦGen: ninguém abre o
texto dos documentos listados (cruzá-los reconstrói gabaritos de itens de teste).

## Memória

Cada trabalhador recebe o índice inteiro (o `--so-indice` diz o tamanho) e lê o parquet
em fluxo (~150–200 MB medidos num parquet de 1,3 GB de texto). Com 16 GB e outras
tarefas, comece com o padrão (min(8, CPUs−2)) e baixe `--trabalhadores` se faltar RAM.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from phifm.core.console import utf8  # noqa: E402

utf8()

from phifm.corpus.decontaminate import varredura as v  # noqa: E402

# os subconjuntos que `g2_itens.olympiadbench` lê em cada partição (o mapa é local àquela
# função congelada; a conferência dos ids em `fisica_com_todas_as_solucoes` pega uma
# divergência)
SUBCONJUNTOS_OLYMPIAD = {"teste": "OE_TO_physics_en_COMP", "dev": "OE_TO_physics_zh_CEE"}
MBPP = Path("data/raw/benchmarks/mbpp/full")             # o MBPP de medir_g2_evalplus.py
IFEVAL_DEV = Path("configs/eval/g2_ifeval_dev20.jsonl")  # o DEV20 de medir_g2_ifeval.py
COBERTURA = {
    "ugphysics": "toda lista de g2_particao.json (dev, teste, reserva, teste_g2_2) e os "
                 "exemplos few-shot",
    "olympiadbench": "dev (OE_TO_physics_zh_CEE) e teste (OE_TO_physics_en_COMP), com "
                     "TODAS as soluções; subitens de mesmo contexto são um problema",
    "phybench": "teste",
    "scibench": "dev (_sol) e teste, e os exemplos few-shot",
    "mmlu": "dev, validation e test",
    "ifeval": "teste, dev (configs/eval/g2_ifeval_dev20.jsonl) e o envelope inteiro "
              "(exemplos)",
    "humaneval_plus": "teste",
    "mbpp_plus": "teste",
    "mbpp": "dev: TODAS as tarefas do MBPP fora do MBPP+",
}


def argumentos(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--so-indice", action="store_true",
                   help="monta o índice e imprime só as contagens")
    p.add_argument("--etapas", nargs="+", default=list(v.ETAPAS),
                   help="etapas do MANIFESTO-RAIZ (espaço ou vírgula); padrão: as quatro")
    p.add_argument("--saida", type=Path, default=None,
                   help="padrão: data/processed/descontaminacao/<data de hoje>")
    p.add_argument("--trabalhadores", type=int, default=v.TRABALHADORES,
                   help=f"processos (padrão min(8, CPUs-2) = {v.TRABALHADORES})")
    p.add_argument("--limite-arquivos", type=int, default=None,
                   help="no máximo N parquet pendentes nesta execução (ensaio)")
    p.add_argument("--finalizar", action="store_true",
                   help="junta os parciais da passada inteira e grava as saídas")
    p.add_argument("--leitura", choices=v.LEITURAS, default=None,
                   help="na finalização: frase-feita por ≥3 PROBLEMAS (padrão) ou por ≥3 "
                        "ITENS (a letra); troca sem refazer a passada")
    a = p.parse_args(argv)
    if a.leitura is not None and not a.finalizar:
        p.error("--leitura só vale com --finalizar: a passada é a mesma nas duas leituras")
    a.leitura = a.leitura or v.LEITURA_PADRAO
    a.etapas = [e for x in a.etapas for e in x.split(",") if e.strip()]
    return a


# ── os adaptadores (testáveis com peças sintéticas) ──────────────────────────


def fisica_com_todas_as_solucoes(carregar: Callable[[str, str], Sequence[Any]],
                                 pasta_olympiad: Path,
                                 agrupar: Callable[[Sequence[str | None], Sequence[str]],
                                                   list[int]],
                                 ) -> Callable[[str, str], list[Any]]:
    """O `fisica` dos Carregadores: `carregar` (o `g2_itens.carregar`) e, no
    OlympiadBench, TODAS as soluções e o problema de cada item.

    Lê o MESMO parquet que o carregador congelado lê na partição e casa pelo MESMO id
    (`str(x["id"])`). Se o conjunto de ids não bater, levanta mostrando só contagens. O
    problema é o agrupamento de `agrupar` (o `g2.agrupar_por_contexto`, como
    `scripts/particionar_g2.py` o aplica: contextos e questões de todas as linhas do
    parquet), rotulado pela partição e pelo índice do representante — nenhum id."""
    def fisica(bench: str, conjunto: str) -> list[Any]:
        itens = list(carregar(bench, conjunto))
        if bench != "olympiadbench":
            return itens
        import pyarrow.parquet as pq

        sub = SUBCONJUNTOS_OLYMPIAD[conjunto]
        linhas = pq.read_table(Path(pasta_olympiad) / sub / f"{sub}.parquet",
                               columns=["id", "context", "question", "solution"]).to_pylist()
        ids = [str(x["id"]) for x in linhas]
        dos_itens = {str(it.id) for it in itens}
        if len(set(ids)) != len(ids) or len(itens) != len(ids) or set(ids) != dos_itens:
            raise RuntimeError(
                f"OlympiadBench {conjunto}: o parquet tem {len(ids)} linhas com "
                f"{len(set(ids))} ids distintos, o carregador deu {len(itens)} itens com "
                f"{len(dos_itens)} ids, e {len(set(ids) & dos_itens)} são comuns: os ids "
                f"não batem (nenhum id é mostrado)")
        grupo = agrupar([x["context"] for x in linhas], [x["question"] for x in linhas])
        por_id = {i: (x, g) for i, x, g in zip(ids, linhas, grupo, strict=True)}
        saida = []
        for it in itens:
            x, g = por_id[str(it.id)]
            sols = x.get("solution")
            sols = [sols] if isinstance(sols, str) else list(sols or [])
            saida.append(SimpleNamespace(
                bench=it.bench, id=it.id, enunciado=it.enunciado,
                solucao=getattr(it, "solucao", None), gabaritos=it.gabaritos,
                extra=getattr(it, "extra", None) or {},
                solucoes=tuple(s for s in sols if isinstance(s, str) and s.strip()),
                problema=f"{conjunto}/{g}"))
        return saida
    return fisica


def tarefas_mbpp_dev(pasta_mbpp: Path, ids_do_mbpp_plus: Callable[[], set[int]]
                     ) -> list[dict[str, Any]]:
    """As tarefas do MBPP fora do MBPP+ (o dev do EvalPlus, DOC-12 §3.7.2), TODAS.

    A regra é a de `medir_g2_evalplus.sobreposicao`: entra a tarefa de
    `<pasta_mbpp>/*.parquet` cujo `task_id` não está no MBPP+. O id e o prompt são os de
    `medir_g2_evalplus.tarefas_dev` (`MbppDev/<n>`; a descrição e o 1º assert entre aspas
    triplas, o formato do MBPP+); a solução é o `code`. Sem o sorteio das 20 e sem o
    filtro do ponto de entrada de `tarefas_dev`: aqueles servem à geração, e aqui vale a
    tarefa inteira."""
    import pyarrow.parquet as pq

    plus = ids_do_mbpp_plus()
    tarefas = []
    for f in sorted(Path(pasta_mbpp).glob("*.parquet")):
        for x in pq.read_table(f, columns=["task_id", "text", "code", "test_list"]).to_pylist():
            if x["task_id"] in plus:
                continue
            testes = list(x.get("test_list") or [])
            corpo = f"{x['text']}\n{testes[0]}" if testes else f"{x['text']}"
            tarefas.append({"task_id": f"MbppDev/{x['task_id']}",
                            "prompt": f'"""\n{corpo}\n"""\n',
                            "canonical_solution": x.get("code")})
    return tarefas


def carregadores_reais(raiz: Path = RAIZ) -> v.Carregadores:
    """Os do G2. Só aqui `phifm.eval` entra: o núcleo fica abaixo de `phifm.verify`."""
    from phifm.eval import g2, g2_evalplus, g2_ifeval, g2_itens, g2_mmlu

    particao = raiz / "data/processed/avaliacao/g2_particao.json"
    exemplos = raiz / "data/processed/avaliacao/g2_exemplos.json"

    def ids_do_mbpp_plus() -> set[int]:
        return {int(t["task_id"].split("/")[1]) for t in g2_evalplus.carregar("mbpp")}

    return v.Carregadores(
        fisica=fisica_com_todas_as_solucoes(
            g2_itens.carregar, g2_itens.BENCH / "olympiadbench/OlympiadBench",
            g2.agrupar_por_contexto),
        particao=lambda: json.loads(particao.read_text(encoding="utf-8")),
        exemplos=lambda: json.loads(exemplos.read_text(encoding="utf-8")),
        mmlu=g2_mmlu.carregar, ifeval=g2_ifeval.carregar, evalplus=g2_evalplus.carregar,
        mbpp_dev=lambda: tarefas_mbpp_dev(raiz / MBPP, ids_do_mbpp_plus),
        ifeval_dev=lambda: g2_ifeval.carregar(raiz / IFEVAL_DEV),
        envelope_ifeval=lambda: g2_ifeval.ENVELOPE.read_text(encoding="utf-8"))


# ── o que se imprime: só contagens ───────────────────────────────────────────


def imprimir_indice(indice: v.Indice, segundos: float) -> None:
    e = indice.estatisticas
    print(f"índice em {segundos:.1f} s · {e['itens']['total']:,} itens · memória do índice "
          f"~{e['memoria_do_indice_por_trabalhador_mb']:,.0f} MB por trabalhador")
    for b, x in e["itens"]["por_benchmark"].items():
        parts = ", ".join(f"{k} {n:,}" for k, n in x["por_particao"].items())
        prob = (f" · {x['problemas']:,} problemas" if x["problemas"] != x["itens"] else "")
        print(f"  {b:15s} {x['itens']:6,} itens ({parts}){prob} · soluções "
              f"{x['solucoes']:,} em {x['com_solucao']:,} itens · com gabarito "
              f"{x['com_gabarito']:,}")
    g = e["gramas"]
    mi = indice.parametros["min_itens_frase_feita"]
    print(f"13-gramas: {g['distintos_nos_itens']:,} distintos nos itens · frase-feita por ≥{mi}"
          f" problemas {g['frase_feita_por_problemas']:,} · por ≥{mi} itens (a letra) "
          f"{g['frase_feita_por_itens']:,} · diferem {g['diferem_entre_leituras']:,} · "
          f"buscados {g['buscados']:,} · vocabulário {g['vocabulario']:,}")
    k = e["gabaritos"]
    print(f"gabaritos: {k['formas_distintas']:,} formas canônicas distintas · válidas (≥"
          f"{indice.parametros['fichas_min']} fichas) {k['formas_validas_distintas']:,}, "
          f"das quais numéricas {k['formas_validas_numericas']:,}")
    for b, x in k["por_benchmark"].items():
        if x["gabaritos"]:
            print(f"  {b:15s} {x['gabaritos']:6,} gabaritos · válidos {x['validos']:,} · "
                  f"abaixo do mínimo {x['abaixo_do_minimo']:,} · vazios {x['forma_vazia']:,}")


def imprimir_relatorio(rel: dict) -> None:
    t = rel["total"]
    print(f"finalizado na leitura por {rel['leitura_da_frase_feita']}: "
          f"{t['documentos_lidos']:,} documentos · {t['bytes_texto'] / 1e9:,.1f} GB de texto"
          f" · {t['documentos_removidos']:,} removidos · {t['itens_atingidos']:,} itens "
          f"atingidos")
    for e, x in rel["por_etapa"].items():
        r = x["documentos_removidos"]
        print(f"  {e:20s} {x['documentos_lidos']:10,} docs · removidos {r['total']:,} "
              f"(13-grama {r['13grama']:,}, gabarito {r['gabarito']:,}, ambos {r['ambos']:,})")
    for b, x in rel["por_benchmark"].items():
        print(f"  {b:15s} removidos {x['documentos_removidos']:,} (13-grama "
              f"{x['por_vetor']['13grama']:,}, gabarito {x['por_vetor']['gabarito']:,}) · "
              f"itens atingidos {x['itens_atingidos']:,} de {x['itens']:,}")
    le = rel["leituras"]
    d = le["gramas_que_diferem"]
    print(f"leituras: por problemas {le['problemas']['documentos_removidos']:,} removidos · "
          f"por itens {le['itens']['documentos_removidos']:,} · diferem "
          f"{le['documentos_que_diferem']:,} documentos e {d['no_indice']:,} 13-gramas "
          f"({d['eficazes']:,} eficazes no corpus)")
    g = rel["gramas"]
    print(f"frase-feita por >{rel['parametros']['max_documentos_frase_feita']} documentos: "
          f"{g['frase_feita_por_documentos']:,} 13-gramas · eficazes {g['eficazes']:,}")
    k = rel["gabaritos"]
    print(f"gabaritos: saem só por frequentes {k['so_relatado_frequentes']['documentos_removidos_so_por_eles']:,}"
          f" · só por numéricos {k['so_relatado_numericos']['documentos_removidos_so_por_eles']:,}"
          f" · poupados só pela fronteira numérica "
          f"{k['so_relatado_fronteira']['documentos_que_so_a_fronteira_poupou']:,}")
    s = rel["segmentos_longos"]
    print(f"segmentos com mais de {s['limiar_de_caracteres']:,} caracteres: {s['quantos']:,} "
          f"({s['segundos_canonizando']:,.1f} s canonizando; o maior tem "
          f"{s['maior_segmento_caracteres']:,})")
    print(f"sha256_remocoes {rel['sha256_remocoes']}")
    print(f"sha256_itens_atingidos {rel['sha256_itens_atingidos']} (a lista fica lacrada)")
    print(f"raiz_da_cadeia {rel['raiz_da_cadeia']}")
    print("LACRE: parcial/ e as linhas de remocoes.parquet são lacrados até o veredito; "
          "ninguém abre o texto dos documentos listados")


def main(argv: list[str] | None = None, *, raiz: Path = RAIZ,
         carregadores: v.Carregadores | None = None, contar_fichas=None) -> int:
    a = argumentos(argv)
    from phifm.core.schema.reprodutibilidade import git_sha_curto
    from phifm.eval import g2

    # a busca rápida tem de achar exatamente o que a normalização congelada acha
    v.conferir_normalizacao(g2.ngramas)
    tokenizer = raiz / "models/base/Qwen3-1.7B-Base/tokenizer.json"
    contador = contar_fichas or v.ContadorDeFichasQwen3(
        tokenizer=tokenizer, python_treino=raiz / ".venv-treino/Scripts/python.exe")
    t0 = time.perf_counter()
    itens = v.montar_itens(carregadores or carregadores_reais(raiz))
    indice = v.construir_indice(itens, contar_fichas=contador)
    del itens
    imprimir_indice(indice, time.perf_counter() - t0)
    if a.so_indice:
        return 0

    try:
        arquivos, hash_raiz = v.listar_arquivos(a.etapas, raiz=raiz)
    except v.CadeiaQuebrada as e:
        print(f"cadeia quebrada: {e}")
        return 2
    saida = a.saida or raiz / "data/processed/descontaminacao" / date.today().isoformat()
    print(f"corpus: {len(arquivos)} parquet em {len(a.etapas)} etapas · saída {saida}")

    if a.finalizar:
        extras = {
            "parametros": {"tokenizer": "models/base/Qwen3-1.7B-Base/tokenizer.json",
                           "sha256_tokenizer": (v.sha256_de(tokenizer) if tokenizer.exists()
                                                else None),
                           "contador_de_fichas": getattr(contador, "modo", "injetado"),
                           "cobertura": (COBERTURA if carregadores is None
                                         else "carregadores injetados")},
            "git_sha": git_sha_curto(),
            "script": "scripts/varrer_contaminacao.py",
        }
        try:
            rel = v.finalizar(indice, arquivos, saida, raiz_da_cadeia=hash_raiz,
                              leitura=a.leitura, extras=extras)
        except v.ParciaisIncompletos as e:
            print(f"não finalizado: {e}")
            return 2
        imprimir_relatorio(rel)
        return 0

    t1 = time.perf_counter()

    def progresso(r: dict, feitos: int, total: int) -> None:
        dec = time.perf_counter() - t1
        longos = (f" · {r['segmentos_longos']:,} segmentos longos "
                  f"({r['segundos_segmentos_longos']:.0f} s)" if r["segmentos_longos"] else "")
        print(f"  {r['etapa']}/{r['arquivo']} · {r['documentos']:,} docs · "
              f"{r['bytes_texto'] / 1e6:,.0f} MB · {r['segundos']:.0f} s{longos} · "
              f"{feitos}/{total} · faltam ~{dec / feitos * (total - feitos) / 60:.0f} min",
              flush=True)

    try:
        r = v.varrer(indice.busca, arquivos, saida, trabalhadores=a.trabalhadores,
                     limite_arquivos=a.limite_arquivos, ao_terminar=progresso)
    except v.CadeiaQuebrada as e:
        print(f"cadeia quebrada: {e}")
        return 2
    print(f"passada: {r['ja_feitos']} já feitos · {r['processados_agora']} agora · "
          f"faltam {r['faltam']} de {r['arquivos']} · {time.perf_counter() - t1:.0f} s")
    print("completa: rode com --finalizar" if r["faltam"] == 0
          else "incompleta: rode de novo (retoma do que falta)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
