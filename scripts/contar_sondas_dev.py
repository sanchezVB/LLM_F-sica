#!/usr/bin/env python3
"""As contagens do DEV das sondas S1/S2 que o rascunho do artigo do portão G2 usa (§4.2), refeitas
de arquivos versionados (DOC-12 §3.7.4 itens 28 e 37). Só o dev: nada do teste, nada de `g2_saidas/`.

    .venv\\Scripts\\python.exe scripts\\contar_sondas_dev.py

Lê:
- `g2_particao.json` (os ids do UG-dev) e `g2_fichas_dev.json` (as fichas da solução de cada
  item, para saber onde a S2 se aplica);
- `g2_sondas_dev_1.7B_base.json`, com as listas do dev, que não são lacradas;
- os vereditos k=1 do dev: `g2_dev_1.7B_base_it1.json`, `_it2` e `g2_dev_8B_base_it1.json`;
- o tipo de resposta dos itens do UG-dev, do arquivo do UGPhysics (fora do git), pelo rótulo do
  UGPhysics (`answer_type`) e pelo tipo efetivo do corretor (`g2_itens.tipo_efetivo`).

Grava `g2_sondas_dev_contagens.json`, só com totais:
- a S2 no UG por tipo de resposta, pelo rótulo e pelo tipo efetivo, e por tercil do tamanho do
  resto da solução;
- as comparações com o acerto: os marcados e os não marcados pela S2 da 1,7B que acertam, nos
  itens de dev em comum com cada rodada k=1, só onde a S2 se aplica; no UG da iteração 1 da
  1,7B, também com os itens em que ela não se aplica. O p (Fisher bilateral, sem correção para
  múltiplas comparações) sai das contagens, no conferidor do rascunho.

A amostra do UG-dev é a de `scripts/medir_g2_sondas.py`: 300 ids, sorteados com a semente
`g2.SEMENTE_G2 + 700` sobre os ids em ordem.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from phifm.eval import g2, g2_itens, g2_sondas  # noqa: E402

AVAL = RAIZ / "data/processed/avaliacao"
SAIDA = AVAL / "g2_sondas_dev_contagens.json"
SONDAS_DEV = "g2_sondas_dev_1.7B_base.json"
RODADAS = (("g2_dev_1.7B_base_it1.json", "1.7B_it1"), ("g2_dev_1.7B_base_it2.json", "1.7B_it2"),
           ("g2_dev_8B_base_it1.json", "8B_it1"))
TIPOS = ("EX", "NV")          # os outros tipos vão juntos


def ler(nome: str):
    caminho = AVAL / nome
    if "g2_saidas" in caminho.parts:
        raise ValueError("g2_saidas é lacrado até o veredito")
    return json.loads(caminho.read_text(encoding="utf-8"))


def amostra_ug(ids, n: int) -> list[str]:
    """A amostra do UG-dev das sondas: `n` ids sorteados sobre os ids em ordem."""
    return random.Random(g2.SEMENTE_G2 + 700).sample(sorted(ids), n)


def s2_aplica(n_fichas: int) -> bool:
    """A S2 se aplica com solução e com resto de ≥13 fichas (`g2_sondas.corte_s2`)."""
    return g2_sondas.corte_s2((), range(n_fichas)) is not None


def resto_da_solucao(n_fichas: int) -> int:
    return n_fichas - round(g2_sondas.S2_FRACAO * n_fichas)


def tercis(restos: dict[str, int]) -> list[list[str]]:
    """Os ids em três grupos pelo tamanho do resto da solução (empate pelo id); o último leva a
    sobra."""
    ordem = [i for _, i in sorted((r, i) for i, r in restos.items())]
    t = len(ordem) // 3
    return [ordem[:t], ordem[t:2 * t], ordem[2 * t:]]


def fracao(ids, marcados: set[str]) -> dict:
    ids = list(ids)
    return {"suspeitos": sum(i in marcados for i in ids), "aplicaveis": len(ids)}


def por_tipo(tipos: dict[str, str], marcados: set[str]) -> dict:
    """A S2 por tipo de resposta: EX, NV e os outros juntos."""
    grupos: dict[str, list[str]] = {}
    for i, t in tipos.items():
        grupos.setdefault(t if t in TIPOS else "outros", []).append(i)
    return {t: fracao(grupos.get(t, []), marcados) for t in (*TIPOS, "outros")}


def acerto_k1(vereditos: dict[str, str], bench: str) -> dict[str, bool]:
    """O acerto da amostra 0 de cada item de um benchmark, numa rodada k=1."""
    saida = {}
    for chave, v in vereditos.items():
        b, i, j = chave.split("|")
        if b == bench and j == "0":
            saida[i] = v == "pass"
    return saida


def comparar(itens, marcados: set[str], acerto: dict[str, bool]) -> dict:
    """Marcados e não marcados que acertam, nos itens em comum com a rodada."""
    comuns = [i for i in itens if i in acerto]
    m = [i for i in comuns if i in marcados]
    nm = [i for i in comuns if i not in marcados]
    return {"marcados": {"acertam": sum(acerto[i] for i in m), "itens": len(m)},
            "nao_marcados": {"acertam": sum(acerto[i] for i in nm), "itens": len(nm)}}


def contar() -> dict:
    sondas = ler(SONDAS_DEV)
    pb = sondas["por_benchmark"]
    fichas = ler("g2_fichas_dev.json")["fichas_da_solucao"]
    dev_ug = ler("g2_particao.json")["ugphysics"]["dev"]
    s2 = {b: set(sondas["listas"]["suspeitos"][b]["S2"]) for b in ("ugphysics", "olympiadbench")}

    amostra = amostra_ug(dev_ug, pb["ugphysics"]["S2"]["itens"])
    aplic_ug = [i for i in amostra if s2_aplica(fichas[i])]
    if len(aplic_ug) != pb["ugphysics"]["S2"]["aplicaveis"] or not s2["ugphysics"] <= set(aplic_ug):
        raise SystemExit("a amostra do UG-dev não bate com o agregado das sondas: não conto")
    if pb["olympiadbench"]["S2"]["aplicaveis"] != pb["olympiadbench"]["S2"]["itens"]:
        raise SystemExit("no OlympiadBench-zh, a S2 deveria se aplicar a todos os itens")

    itens_ug = {i.id: i for i in g2_itens.carregar("ugphysics", "dev")}
    tipos = {"rotulo": {i: itens_ug[i].tipos[0] for i in aplic_ug},
             "efetivo": {i: g2_itens.tipo_efetivo(itens_ug[i], 0) for i in aplic_ug}}

    rodadas = {}
    for nome, rotulo in RODADAS:
        v = ler(nome)["vereditos_por_amostra"]
        ac_ug, ac_ob = acerto_k1(v, "ugphysics"), acerto_k1(v, "olympiadbench")
        ob = sorted(ac_ob)
        if len(ob) != pb["olympiadbench"]["S2"]["itens"]:
            raise SystemExit(f"{nome}: a rodada não tem os {pb['olympiadbench']['S2']['itens']} itens do OlympiadBench-zh")
        rodadas[rotulo] = {"ugphysics": comparar(aplic_ug, s2["ugphysics"], ac_ug),
                           "olympiadbench": comparar(ob, s2["olympiadbench"], ac_ob)}
        if rotulo == "1.7B_it1":
            rodadas[rotulo]["ugphysics_com_todos"] = comparar(amostra, s2["ugphysics"], ac_ug)

    restos = {i: resto_da_solucao(fichas[i]) for i in aplic_ug}
    fontes = [SONDAS_DEV, "g2_fichas_dev.json", "g2_particao.json", *(n for n, _ in RODADAS)]
    return {
        "o_que_e": "G2, sondas S1/S2 no DEV da 1,7B-base: totais da S2 por tipo de resposta e por "
                   "tercil, e as comparações com o acerto das rodadas k=1 (DOC-12 §3.7.4 itens 28 e 37; "
                   "scripts/contar_sondas_dev.py). Só o dev, sem ids",
        "sha256_fontes": {n: hashlib.sha256((AVAL / n).read_bytes()).hexdigest() for n in fontes},
        "ugphysics": {"amostra": len(amostra), "s2": fracao(aplic_ug, s2["ugphysics"]),
                      "por_tipo": {k: por_tipo(t, s2["ugphysics"]) for k, t in tipos.items()},
                      "por_tercil": [fracao(g, s2["ugphysics"]) for g in tercis(restos)],
                      "tipos_no_rotulo": dict(sorted(Counter(tipos["rotulo"].values()).items()))},
        "acerto_k1": rodadas,
    }


def main() -> int:
    resultado = contar()
    SAIDA.write_text(json.dumps(resultado, ensure_ascii=False, indent=1) + "\n",
                     encoding="utf-8", newline="\n")
    print(json.dumps(resultado["ugphysics"], ensure_ascii=False))
    for rotulo, r in resultado["acerto_k1"].items():
        print(rotulo, json.dumps(r, ensure_ascii=False))
    print(f"gravado: {SAIDA.relative_to(RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
