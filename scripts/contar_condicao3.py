#!/usr/bin/env python3
"""O contador automático da condição 3 do G2.1 (DOC-12 §3.7.3 e §3.7.4 item 35). Abre as listas
lacradas das sondas de teste das duas bases, confere o SHA-256 de cada uma contra o agregado
versionado e grava SÓ totais, por benchmark, para as duas listas candidatas:

- a de 13 fichas, a do pré-registro: S1 ou S2 com um 13-grama em comum (`suspeitos`);
- a híbrida da emenda 4: S1 com 13 fichas, ou S2 com trecho comum de ≥32 (`trecho_longo`).

Para cada uma: os itens com sinal em cada base e o placebo, com a 8B no papel do ΦGen e a 1,7B
no da base. Os itens com sinal na 8B e sem sinal na 1,7B são os que a condição 3 tiraria como
memorização nova sem treino nenhum. O PHYBench é o nulo, supondo-o fora dos dados das bases.
O placebo mede os alarmes falsos, não a sensibilidade. O arquivo diz também qual das duas é a
regra em vigor, pelo que `g2.sinal_da_condicao_3` devolve.

Nenhum id sai daqui, nem na tela nem no arquivo.

    .venv\\Scripts\\python.exe scripts\\contar_condicao3.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from phifm.eval import g2  # noqa: E402

AVAL = RAIZ / "data/processed/avaliacao"
SAIDA = AVAL / "g2_condicao3_contagens.json"
BASES = ("1.7B", "8B")


def lista_13(listas: dict) -> dict[str, dict[str, list[str]]]:
    """S1 ou S2 com 13 fichas: o critério pré-registrado das duas sondas."""
    s = listas["suspeitos"]
    return {b: {"S1": list(s[b].get("S1", [])), "S2": list(s[b].get("S2", []))} for b in sorted(s)}


def lista_hibrida(listas: dict) -> dict[str, dict[str, list[str]]]:
    """A S1 com 13 fichas e a S2 só com trecho comum de ≥32 (a lista da emenda 4)."""
    s, longos = listas["suspeitos"], listas["trecho_longo"]
    return {b: {"S1": list(s.get(b, {}).get("S1", [])), "S2": list(longos.get(b, {}).get("S2", []))}
            for b in sorted(set(s) | set(longos))}


LISTAS = {"13_fichas": lista_13, "hibrida": lista_hibrida}


def abrir(modelo: str) -> tuple[dict, dict[str, int], str, str]:
    agregado = json.loads((AVAL / f"g2_sondas_teste_{modelo}_base.json").read_text(encoding="utf-8"))
    listas = g2.ler_listas_lacradas(AVAL / "g2_saidas" / f"sondas_teste_{modelo}_base_listas.json",
                                    agregado["sha256_listas"])
    itens = {b: agregado["por_benchmark"][b]["uniao"]["itens"] for b in g2.BENCH_G2_1}
    sinais = {nome: g2.sinal_por_item(f(listas)) for nome, f in LISTAS.items()}
    em_vigor = g2.sinal_por_item(g2.sinal_da_condicao_3(listas))
    regra = [nome for nome, s in sinais.items()
             if {b: v for b, v in s.items() if v} == {b: v for b, v in em_vigor.items() if v}]
    return sinais, itens, agregado["sha256_listas"], (regra[0] if len(regra) == 1 else "nenhuma")


def contar() -> dict:
    sinais, itens, sha, regra = {}, {}, {}, set()
    for m in BASES:
        sinais[m], itens[m], sha[m], r = abrir(m)
        regra.add(r)
    if itens["1.7B"] != itens["8B"]:
        raise SystemExit("as duas bases não têm os mesmos itens por benchmark: não conto")
    if len(regra) != 1:
        raise SystemExit(f"a regra em vigor não é a mesma nas duas bases: {sorted(regra)}")
    n = itens["1.7B"]

    def total(ids: set[str], b: str) -> dict:
        return {"itens": len(ids), "fracao": round(len(ids) / n[b], 4)}

    return {
        "o_que_e": "G2.1, condição 3: totais das listas lacradas das sondas de teste, sem ids "
                   "(DOC-12 §3.7.3 e §3.7.4 item 35; scripts/contar_condicao3.py)",
        "sha256_listas": sha,
        "itens_por_benchmark": n,
        "regra_em_vigor": regra.pop(),
        "com_sinal": {r: {m: {b: total(sinais[m][r].get(b, set()), b) for b in g2.BENCH_G2_1}
                          for m in BASES} for r in LISTAS},
        "placebo_8B_sobre_1.7B": {r: {b: total(sinais["8B"][r].get(b, set())
                                               - sinais["1.7B"][r].get(b, set()), b)
                                      for b in g2.BENCH_G2_1} for r in LISTAS},
    }


def main() -> int:
    resultado = contar()
    SAIDA.write_text(json.dumps(resultado, ensure_ascii=False, indent=1) + "\n",
                     encoding="utf-8", newline="\n")
    print("regra em vigor:", resultado["regra_em_vigor"])
    for chave in ("com_sinal", "placebo_8B_sobre_1.7B"):
        print(chave, json.dumps(resultado[chave], ensure_ascii=False))
    print(f"gravado: {SAIDA.relative_to(RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
