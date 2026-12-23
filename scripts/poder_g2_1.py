#!/usr/bin/env python3
"""O poder do G2.1 recalculado com as bases MEDIDAS (DOC-12 §3.7.6: o poder foi simulado
"com premissas não medidas, que serão recalculadas com a base medida sem mudar a regra").

    .venv\\Scripts\\python.exe scripts\\poder_g2_1.py [--modelo 1.7B 8B] [--replicas 150]

O que faz, por base:
1. Recorrige as gerações de teste (CPU, o código congelado, como `corrigir_g2_teste.py`) e
   monta a nota de cada item, avg@k. As notas por item ficam FORA do git
   (`g2_saidas/teste_<modelo>_base_notas.json`, com o hash da configuração) e nunca são
   impressas: o lacre (§3.7.3) deixa o processo consumi-las, não alguém lê-las. A média por
   benchmark tem de bater com o agregado versionado.
2. Simula um ΦGen com ganho verdadeiro de Δ pontos em cada benchmark (o macro é a média,
   logo Δ_macro = Δ): a nota do item i é Binomial(k_b, p_i')/k_b, com p_i a nota medida da
   base, e a base fica como foi medida. O ganho é uniforme (p_i' = p_i + Δ/100) ou
   concentrado em 30% dos itens, sorteados (p_i' = p_i + Δ/0,3, teto 1), o que alarga a
   variância do delta pareado. Os 30% são HIPÓTESE, sem dado por trás: vieram do cenário de
   estresse da revisão e foram adotados depois de ver o uniforme (DOC-12 item 33). Aplica
   `g2.decidir_g2_1` como está (bootstrap pareado por agrupamento, 10.000 réplicas) e conta
   quantas vezes PASSA.
3. Cenários: (a) ganho uniforme; (b) ganho concentrado; (c) concentrado com marcas de
   memorização nova, que a condição 3 tira, sorteadas ao acaso nas taxas do placebo 8B×1,7B
   (DOC-12 item 31), com a lista híbrida e com a de 13 fichas; (d) as mesmas marcas 3× mais
   prováveis nos itens que ganharam (o estresse da revisão); (e) gulosa (k=1), só para
   comparar com o erro-padrão declarado: a regra decide com avg@k. Com 150 réplicas, o poder tem erro de Monte Carlo de ~3 pontos (1 erro-padrão a 80%).
4. Grava a cada cenário e retoma do que já está gravado, com as mesmas réplicas e notas.

Sai só com agregados: o erro-padrão do macro, o poder por ganho e o ganho em que ele chega
a 80%. A guarda `__main__` é obrigatória: o corretor isolado sobe por spawn.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from phifm.eval import g2, g2_geracao, g2_itens  # noqa: E402

AVAL = RAIZ / "data/processed/avaliacao"
SAIDAS = AVAL / "g2_saidas"
GANHOS = (0.0, 8.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0)
# as taxas de "memorização nova" do placebo 8B×1,7B (DOC-12 item 31): lista híbrida e de 13 fichas
MARCAS_PLACEBO = {"ugphysics": 0.056, "olympiadbench": 0.097, "phybench": 0.020, "scibench": 0.259}
MARCAS_PLACEBO_13 = {"ugphysics": 0.133, "olympiadbench": 0.106, "phybench": 0.160, "scibench": 0.259}
FRACAO_CONCENTRADA = 0.3      # o ganho cai em 30% dos itens: HIPÓTESE, sem dado por trás
RAZAO_ESTRESSE = 3.0          # as marcas são 3× mais prováveis nos itens que ganharam
SEMENTE = g2.SEMENTE_G2 + 11
O_QUE_E = ("G2.1: o poder da regra (DOC-12 §3.7.6) recalculado com as bases medidas, sem mudar a "
           "regra. O ΦGen é simulado sobre a nota medida de cada item da base, em sete cenários: o "
           "ganho uniforme nos itens; o ganho concentrado em 30% deles; o concentrado com as marcas "
           "de memorização nova ao acaso, nas taxas do placebo da lista híbrida e da de 13 fichas; as "
           "mesmas marcas 3× mais prováveis nos itens que ganham, com cada lista; e uma amostra por "
           "item no ΦGen (k=1), concentrado, que a regra não usa. Os quatro cenários com marcas "
           "sorteiam as mesmas réplicas; os outros, réplicas diferentes. Nas mesmas réplicas, a regra "
           "sem a condição 3 é a condição 1 quando a condição 2 passa em todas, o que se lê no "
           "por_ganho")
NOTA_PONTOS_DE_80 = (
    "O ganho_efetivo_para_poder_80 é interpolado linearmente no Δ_macro médio que saiu, numa grade "
    "de 1 ponto (pontos_de_80); no probit, o ponto desce de 0,005 a 0,23 (DOC-12 §3.7.4 itens 32 e "
    "37). Os cenários com 'simulado_em' trazem a data e os segundos da simulação. Os sem esse campo "
    "vêm de execuções anteriores: os quatro de 2026-11-16 (o uniforme, o concentrado, o concentrado "
    "com as marcas da híbrida e o k=1), cujo ponto efetivo foi derivado em 2026-11-18 do por_ganho "
    "gravado; e os três de 2026-12-21 (as marcas da lista de 13 fichas e as marcas 3×, com as duas "
    "listas), com o ponto calculado ao simular, numa execução de 2.271 s nas duas bases")


# ── as notas da base, por item ───────────────────────────────────────────────


def notas_por_item(itens, amostras: list[dict], vereditos: dict, k: dict[str, int]) -> dict:
    """{bench: [avg@k de cada item, na ordem de `itens`]}: a fração de amostras PASS, com as
    k_b amostras de cada item (falta é erro, nota 0)."""
    from phifm.eval.g2_corretor import Veredito

    passes: dict[tuple, int] = {}
    for a in amostras:
        chave = (a["bench"], a["item_id"])
        passes[chave] = passes.get(chave, 0) + (vereditos[(a["bench"], a["item_id"], a["j"])] == Veredito.PASS)
    notas: dict[str, list[float]] = {}
    for i in itens:
        notas.setdefault(i.bench, []).append(passes.get((i.bench, i.id), 0) / k[i.bench])
    return notas


def notas_da_base(modelo: str, itens, k: dict[str, int]) -> tuple[dict, str, Path]:
    """As notas por item da base, recorrigidas aqui ou lidas do arquivo fora do git."""
    import medir_g2 as m
    from phifm.eval.g2_correcao import CorretorIsolado
    from phifm.eval.g2_corretor import Veredito

    saida = SAIDAS / f"teste_{modelo}_base_veredito.jsonl"
    hashes = {d["hash_config"] for d in g2_geracao.ler_jsonl(saida)}
    if len(hashes) != 1:
        raise SystemExit(f"{saida.name} tem {len(hashes)} hashes de configuração; esperado 1")
    hc = hashes.pop()
    codigo = g2.codigo_do_corretor(RAIZ)
    cache = SAIDAS / f"teste_{modelo}_base_notas.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        if d["hash_config"] == hc and d["codigo_sha256"] == codigo:
            return d["notas"], hc, cache
    por_id = {(i.bench, i.id): i for i in itens}
    amostras = m._amostras(saida, hc, por_id)
    esperadas = sum(k[i.bench] for i in itens)
    if len(amostras) != esperadas or any(a["parada"] == "erro" for a in amostras):
        raise SystemExit(f"{modelo}: {len(amostras)} amostras de {esperadas}, ou linha 'erro'")
    t0 = time.time()
    vereditos = {}
    with CorretorIsolado() as cor:
        for a in amostras:
            if a["truncada"]:
                v = Veredito.TRUNCADO
            else:
                v = cor.corrigir(por_id[(a["bench"], a["item_id"])], a["texto"])
            vereditos[(a["bench"], a["item_id"], a["j"])] = v
    notas = notas_por_item(itens, amostras, vereditos, k)
    cache.write_text(json.dumps({"o_que_e": "notas por item (avg@k) da base no teste do G2.1; "
                                             "fora do git (lacre), só o processo as consome",
                                 "modelo": modelo, "hash_config": hc, "codigo_sha256": codigo,
                                 "segundos": round(time.time() - t0), "notas": notas}),
                     encoding="utf-8")
    return notas, hc, cache


def conferir_com_o_agregado(modelo: str, notas: dict) -> dict[str, float]:
    """A média das notas por benchmark tem de ser o `acerto` do agregado versionado."""
    agg = json.loads((AVAL / f"g2_teste_{modelo}_base_veredito.json").read_text(encoding="utf-8"))
    medias = {}
    for b, ns in notas.items():
        medias[b] = round(float(np.mean(ns)), 4)
        if abs(medias[b] - agg["por_benchmark"][b]["acerto"]) > 1e-4:
            raise SystemExit(f"{modelo} {b}: as notas dão {medias[b]}, o agregado diz "
                             f"{agg['por_benchmark'][b]['acerto']}")
    return medias


def grupos_do_teste(itens) -> dict[str, list[int] | None]:
    """Os agrupamentos do bootstrap (§3.7.6): os grupos de 13-grama no UG e os do
    OlympiadBench, pela partição; itens no PHYBench e no SciBench."""
    part = json.loads((AVAL / "g2_particao.json").read_text(encoding="utf-8"))
    grupos: dict[str, list[int] | None] = {}
    for b in g2.BENCH_G2_1:
        ids = [i.id for i in itens if i.bench == b]
        if b in part:
            rotulos = {g: n for n, g in enumerate(sorted({part[b]["grupo"][i] for i in ids}))}
            grupos[b] = [rotulos[part[b]["grupo"][i]] for i in ids]
        else:
            grupos[b] = None
    return grupos


# ── a simulação ──────────────────────────────────────────────────────────────


def simular_phigen(rng: np.random.Generator, notas_base: dict, k: dict[str, int],
                   ganho: float, fracao: float | None = None) -> dict[str, np.ndarray]:
    """As notas de um ΦGen com ganho verdadeiro de `ganho` pontos em cada benchmark: uniforme
    nos itens ou, com `fracao`, concentrado numa fração sorteada deles (p_i + Δ/fração, com
    teto 1). A concentração é hipótese (DOC-12 item 33) e alarga a variância do delta."""
    return simular_com_escolhidos(rng, notas_base, k, ganho, fracao)[0]


def simular_com_escolhidos(rng: np.random.Generator, notas_base: dict, k: dict[str, int],
                           ganho: float, fracao: float | None
                           ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """As notas e quais itens ganharam (todos, quando o ganho é uniforme)."""
    saida, quais = {}, {}
    for b, p in notas_base.items():
        p = np.asarray(p, dtype=float)
        if fracao is None:
            escolhidos = np.ones(len(p), dtype=bool)
            alvo = p + ganho / 100
        else:
            escolhidos = rng.random(len(p)) < fracao
            alvo = p + np.where(escolhidos, ganho / 100 / fracao, 0.0)
        saida[b] = rng.binomial(k[b], np.clip(alvo, 0, 1)) / k[b]
        quais[b] = escolhidos
    return saida, quais


def marcas(rng: np.random.Generator, notas_base: dict, taxas: dict[str, float] | None,
           ganharam: dict[str, np.ndarray] | None = None, razao: float = 1.0) -> dict:
    """As marcas de memorização nova, sorteadas na taxa total de cada benchmark. Com
    `razao` > 1, um item que ganhou tem `razao`× a chance dos outros de ser marcado, e a taxa
    total não muda: P(não ganhou) = r / (1 + (razao−1)·f), com f a fração que ganhou."""
    saida = {}
    for b, p in notas_base.items():
        if not taxas:
            saida[b] = np.zeros(len(p), dtype=bool)
        elif ganharam is None or razao == 1.0:
            saida[b] = rng.random(len(p)) < taxas[b]
        else:
            f = float(np.mean(ganharam[b]))
            base = taxas[b] / (1 + (razao - 1) * f)
            saida[b] = rng.random(len(p)) < np.where(ganharam[b], min(1.0, razao * base), base)
    return saida


def poder(notas_base: dict, grupos: dict, k: dict[str, int], ganhos=GANHOS, replicas: int = 150,
          n_bootstrap: int = g2.N_BOOTSTRAP, taxas_de_marcas: dict | None = None,
          fracao: float | None = None, semente: int = SEMENTE, aviso=None,
          razao_marcas: float = 1.0) -> dict:
    """Por ganho: a fração de réplicas em que o G2.1 PASSA, o erro-padrão do macro (a meia
    largura do IC 95% / 1,96), o Δ_macro médio que saiu, e o ganho em que o poder chega a
    80%, por interpolação."""
    rng = np.random.default_rng(semente)
    por_ganho = {}
    for ganho in ganhos:
        t0 = time.time()
        passa, ep, delta, c1, c2, c3 = [], [], [], [], [], []
        for _ in range(replicas):
            phigen, ganharam = simular_com_escolhidos(rng, notas_base, k, ganho, fracao)
            d = g2.decidir_g2_1(phigen, {b: np.asarray(p) for b, p in notas_base.items()}, grupos,
                                marcas(rng, notas_base, taxas_de_marcas, ganharam, razao_marcas),
                                n_bootstrap=n_bootstrap, semente=int(rng.integers(2**31)))
            passa.append(d["passa"])
            lo, hi = d["todos"]["ic_macro"]
            ep.append((hi - lo) / 2 / 1.96)
            delta.append(d["todos"]["delta_macro"])
            c1.append(d["condicoes"]["ic_macro_acima_do_limiar"])
            c2.append(d["condicoes"]["nenhum_benchmark_piora"])
            c3.append(d["condicoes"]["sem_memorizacao_nova"])
        por_ganho[str(ganho)] = {"poder": round(float(np.mean(passa)), 4),
                                 "erro_padrao_macro": round(float(np.mean(ep)), 4),
                                 "delta_macro_medio": round(float(np.mean(delta)), 4),
                                 "condicao_1": round(float(np.mean(c1)), 4),
                                 "condicao_2": round(float(np.mean(c2)), 4),
                                 "condicao_3": round(float(np.mean(c3)), 4)}
        if aviso:
            aviso(f"ganho +{ganho:g}: poder {por_ganho[str(ganho)]['poder']:.2f}, EP "
                  f"{por_ganho[str(ganho)]['erro_padrao_macro']:.2f} · {time.time() - t0:.0f} s")
    return {"replicas": replicas, "n_bootstrap": n_bootstrap, "por_ganho": por_ganho,
            **pontos_de_80(por_ganho),
            "erro_padrao_macro": round(float(np.mean([v["erro_padrao_macro"]
                                                      for v in por_ganho.values()])), 4)}


def _onde_cruza(xs: list[float], ys: list[float], alvo: float = 0.8) -> float | None:
    for a, b, ya, yb in zip(xs[:-1], xs[1:], ys[:-1], ys[1:], strict=True):
        if ya < alvo <= yb:
            return round(a + (alvo - ya) / (yb - ya) * (b - a), 2)
    return None


def pontos_de_80(por_ganho: dict) -> dict:
    """Onde o poder chega a 80%, por interpolação: no ganho NOMINAL e no EFETIVO (o Δ_macro
    médio que saiu). No ganho concentrado, o teto de nota 1 corta parte do ganho nos itens
    fáceis, e o efetivo fica abaixo do nominal. O eixo efetivo foi escolhido depois de ver
    o nominal (DOC-12 item 33). A interpolação é linear, numa grade de 1 ponto."""
    gs = sorted(por_ganho, key=float)
    ys = [por_ganho[g]["poder"] for g in gs]
    efetivos = [por_ganho[g].get("delta_macro_medio") for g in gs]
    return {"ganho_para_poder_80": _onde_cruza([float(g) for g in gs], ys),
            "ganho_efetivo_para_poder_80": (_onde_cruza(efetivos, ys)
                                            if None not in efetivos else None)}


def main() -> int:
    import medir_g2 as m

    p = argparse.ArgumentParser()
    p.add_argument("--modelo", nargs="+", choices=tuple(m.MODELOS), default=["1.7B", "8B"])
    p.add_argument("--replicas", type=int, default=150)
    p.add_argument("--bootstrap", type=int, default=g2.N_BOOTSTRAP)
    a = p.parse_args()
    g2.exigir_aceite_e_congelamento()
    fora = m.excluidos("teste")
    itens = [i for b in g2.BENCH_G2_1 for i in g2_itens.carregar(b, "teste")
             if i.id not in fora.get(b, set())]
    grupos = grupos_do_teste(itens)
    k = m.K_TESTE
    resultado = {"o_que_e": O_QUE_E,
                 "premissas": {"ganho": "Δ_b = Δ em cada benchmark (o macro é a média); uniforme nos "
                                        "itens, ou concentrado numa fração sorteada deles (p_i + Δ/fração, teto 1)",
                               "fracao_concentrada": FRACAO_CONCENTRADA,
                               "phigen": "Binomial(k_b, p_i')/k_b, p_i = nota medida da base",
                               "base": "fixa, como medida", "k": k,
                               "agrupamentos": {b: (len(set(g)) if g else "itens") for b, g in grupos.items()},
                               "itens": {b: sum(i.bench == b for i in itens) for b in g2.BENCH_G2_1},
                               "marcas_placebo": MARCAS_PLACEBO,
                               "marcas_placebo_13_fichas": MARCAS_PLACEBO_13,
                               "razao_estresse": RAZAO_ESTRESSE, "semente": SEMENTE},
                 "por_base": {}}
    destino = AVAL / "g2_poder_g2_1.json"
    antes = json.loads(destino.read_text(encoding="utf-8")) if destino.exists() else {}
    resultado["por_base"] = dict(antes.get("por_base", {}))      # nada do que já existe se perde
    resultado["nota_pontos_de_80"] = NOTA_PONTOS_DE_80

    def gravar():
        destino.write_text(json.dumps(resultado, ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8")

    def aviso(txt):
        print("   " + txt, flush=True)

    for modelo in a.modelo:
        print(f"{modelo}: corrigindo o teste (ou lendo as notas guardadas)", flush=True)
        notas, hc, cache = notas_da_base(modelo, itens, k)
        medias = conferir_com_o_agregado(modelo, notas)
        print(f"{modelo}: notas conferidas com o agregado: {medias}", flush=True)
        por = {"hash_config": hc, "acerto_por_benchmark": medias,
               "sha256_notas": hashlib.sha256(cache.read_bytes()).hexdigest(), "cenarios": {}}
        feitos = antes.get("por_base", {}).get(modelo, {})
        if feitos.get("sha256_notas") == por["sha256_notas"]:
            por["cenarios"] = {n: c for n, c in feitos.get("cenarios", {}).items()
                               if (c.get("replicas"), c.get("n_bootstrap")) == (a.replicas, a.bootstrap)}
        resultado["por_base"][modelo] = por
        for nome, kk, taxas, fracao, razao in (
                ("regra_ganho_uniforme", k, None, None, 1.0),
                ("regra_ganho_concentrado_30", k, None, FRACAO_CONCENTRADA, 1.0),
                ("regra_com_marcas_do_placebo", k, MARCAS_PLACEBO, FRACAO_CONCENTRADA, 1.0),
                ("regra_com_marcas_do_placebo_13", k, MARCAS_PLACEBO_13, FRACAO_CONCENTRADA, 1.0),
                ("regra_hibrida_marcas_3x", k, MARCAS_PLACEBO, FRACAO_CONCENTRADA, RAZAO_ESTRESSE),
                ("regra_13_marcas_3x", k, MARCAS_PLACEBO_13, FRACAO_CONCENTRADA, RAZAO_ESTRESSE),
                ("gulosa_k1", dict.fromkeys(k, 1), None, FRACAO_CONCENTRADA, 1.0)):
            if nome in por["cenarios"]:
                print(f"{modelo} · {nome}: já gravado", flush=True)
                continue
            print(f"{modelo} · {nome}:", flush=True)
            t0 = time.time()
            por["cenarios"][nome] = poder(notas, grupos, kk, replicas=a.replicas,
                                          n_bootstrap=a.bootstrap, taxas_de_marcas=taxas,
                                          fracao=fracao, razao_marcas=razao, aviso=aviso)
            por["cenarios"][nome]["simulado_em"] = time.strftime("%Y-%m-%d")  # data local
            por["cenarios"][nome]["segundos"] = round(time.time() - t0)
            gravar()
    gravar()  # os metadados saem atualizados mesmo sem cenário novo
    for modelo, por in resultado["por_base"].items():
        for nome, c in por["cenarios"].items():
            print(f"{modelo} {nome}: EP {c['erro_padrao_macro']:.2f} · 80% em +{c['ganho_para_poder_80']} · "
                  f"a +10: {c['por_ganho']['10.0']['poder']:.3f} · a +12: {c['por_ganho']['12.0']['poder']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
