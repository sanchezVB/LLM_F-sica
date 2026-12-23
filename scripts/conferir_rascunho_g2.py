"""Confere os números do rascunho do artigo do portão G2 contra os agregados versionados.

Cada conferência procura no rascunho um trecho com os números escritos, recalculados a partir
dos agregados de `data/processed/avaliacao/` (nunca de `g2_saidas/`, que é lacrado até o
veredito). Falha se algum trecho não estiver no texto. Num empate exato de arredondamento
(12,5 → 12 ou 13), aceita as duas formas. Quando um mesmo número vale para as duas bases
(~+14), as duas têm de dar a mesma forma escrita.

Fora da conferência, porque não estão nos agregados: a literatura (§7 e §11, conferida na
fonte), a reprodutibilidade do §5 (scripts de rascunho não versionados; DOC-12 item 28), a
leitura dos 40 exemplos do §4.2 (DOC-12 item 37) e o corpus (ESTADO). As contagens do dev por
tipo de resposta, por tercil e por acerto (§4.2) vêm de `g2_sondas_dev_contagens.json`, do
`scripts/contar_sondas_dev.py`. A tabela de Fisher do §4.2 é conferida contra elas e também
por dentro: os percentuais e os p-valores têm de sair das contagens escritas.

Uso: python scripts/conferir_rascunho_g2.py [--rascunho CAMINHO]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from fractions import Fraction
from math import comb
from pathlib import Path
from statistics import NormalDist

RAIZ = Path(__file__).resolve().parents[1]
AVAL = RAIZ / "data" / "processed" / "avaliacao"
RASCUNHO = RAIZ / "docs" / "papers" / "rascunho-portao-g2-cpt-fisica.md"
BENCH = ("ugphysics", "olympiadbench", "phybench", "scibench")
BASES = ("1.7B", "8B")
CENARIOS_DA_REGRA = ("regra_ganho_uniforme", "regra_ganho_concentrado_30",
                     "regra_com_marcas_do_placebo")
COM_MARCAS = ("regra_com_marcas_do_placebo", "regra_com_marcas_do_placebo_13",
              "regra_hibrida_marcas_3x", "regra_13_marcas_3x")


# ───────────────────────── formas escritas ─────────────────────────

def _decimal(x) -> Decimal:
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    return Decimal(str(x))


def dec(x, casas: int = 1) -> set[str]:
    """As formas escritas de x com `casas` decimais e vírgula: arredondando para cima no
    empate e para o par (as duas só diferem num empate exato)."""
    q = Decimal(1).scaleb(-casas)
    d = _decimal(x)
    return {format(d.quantize(q, rounding=r), "f").replace(".", ",")
            for r in (ROUND_HALF_UP, ROUND_HALF_EVEN)}


def pct(fracao, casas: int = 1) -> set[str]:
    return dec(_decimal(fracao) * 100, casas)


def pct_curto(fracao) -> set[str]:
    """0 vira "0"; o resto, uma casa."""
    return {"0"} if _decimal(fracao) == 0 else pct(fracao, 1)


def truncado(x, casas: int = 1) -> set[str]:
    """Para "mais de X": X é x truncado em `casas` decimais."""
    q = Decimal(1).scaleb(-casas)
    return {format(_decimal(x).quantize(q, rounding="ROUND_FLOOR"), "f").replace(".", ",")}


def milhar(n: int) -> set[str]:
    return {f"{n:,}".replace(",", ".")}


def inteiro(n: int) -> set[str]:
    return {str(n)}


def igual(*formas: set[str]) -> set[str]:
    """Um número escrito uma vez que vale para vários valores: a forma tem de ser comum."""
    comum = set.intersection(*formas)
    return comum


# ───────────────────────── a conferência ─────────────────────────

@dataclass
class Conferencia:
    secao: str
    molde: str              # o trecho do rascunho, com {} no lugar de cada número
    formas: list[set[str]]  # as formas aceitas de cada número, na ordem

    def regex(self) -> re.Pattern | None:
        partes = self.molde.split("{}")
        if len(partes) - 1 != len(self.formas) or any(not f for f in self.formas):
            return None
        rx = re.escape(normalizar(partes[0]))
        for forma, parte in zip(self.formas, partes[1:], strict=True):
            rx += "(?:" + "|".join(re.escape(f) for f in sorted(forma, key=len, reverse=True)) + ")"
            rx += re.escape(normalizar(parte))
        return re.compile(rx)

    def esperado(self) -> str:
        texto = self.molde
        for forma in self.formas:
            texto = texto.replace("{}", "/".join(sorted(forma)) if forma else "<divergente>", 1)
        return texto


def normalizar(texto: str) -> str:
    return re.sub(r"\s+", " ", texto)


def fisher_bilateral(a: int, b: int, c: int, d: int) -> float:
    """O p bilateral do teste exato de Fisher na tabela [[a, b], [c, d]]: a soma das
    probabilidades hipergeométricas que não passam da observada."""
    n1, n2, k = a + b, c + d, a + c
    n = n1 + n2

    def prob(x: int) -> Fraction:
        return Fraction(comb(n1, x) * comb(n2, k - x), comb(n, k))

    p_obs = prob(a)
    total = sum((prob(x) for x in range(max(0, k - n2), min(k, n1) + 1) if prob(x) <= p_obs),
                Fraction(0))
    return float(min(total, Fraction(1)))


def ler(nome: str):
    caminho = AVAL / nome
    if "g2_saidas" in caminho.parts:
        raise ValueError("g2_saidas é lacrado até o veredito")
    if nome.endswith(".jsonl"):
        return [json.loads(linha) for linha in caminho.read_text(encoding="utf-8").splitlines()
                if linha.strip()]
    return json.loads(caminho.read_text(encoding="utf-8"))


def ponto_probit(xs: list[float], ys: list[float], borda: float, alvo: float = 0.8):
    """O ponto de 80% interpolado no probit, com o poder 0 e 1 levados a `borda` da borda."""
    z = NormalDist().inv_cdf

    def f(y: float) -> float:
        return z(min(max(y, borda), 1 - borda))

    for a, b, ya, yb in zip(xs[:-1], xs[1:], ys[:-1], ys[1:], strict=True):
        if ya < alvo <= yb:
            return a + (f(alvo) - f(ya)) / (f(yb) - f(ya)) * (b - a)
    return None


def ponto_linear(xs: list[float], ys: list[float], alvo: float = 0.8):
    for a, b, ya, yb in zip(xs[:-1], xs[1:], ys[:-1], ys[1:], strict=True):
        if ya < alvo <= yb:
            return a + (alvo - ya) / (yb - ya) * (b - a)
    return None


def conferencias() -> list[Conferencia]:
    v = {m: ler(f"g2_teste_{m}_base_veredito.json")["por_benchmark"] for m in BASES}
    k = ler("g2_teste_1.7B_base_veredito.json")["k"]
    mmlu = {m: ler(f"g2_mmlu_teste_{m}_base.json") for m in BASES}
    ifeval = {m: ler(f"g2_ifeval_teste_{m}_base.json") for m in BASES}
    evalplus = {m: ler(f"g2_evalplus_teste_{m}_base.json") for m in BASES}
    kl = {"1.7B": ler("g2_kl_1.7B.json"), "8B": ler("g2_kl_8B.json")}
    auditoria = ler("g2_auditoria.json")
    particao = ler("g2_particao.json")["ugphysics"]
    sdev = ler("g2_sondas_dev_1.7B_base.json")["por_benchmark"]
    sondas = {m: ler(f"g2_sondas_teste_{m}_base.json") for m in BASES}
    s = {m: sondas[m]["por_benchmark"] for m in BASES}
    c3 = ler("g2_condicao3_contagens.json")
    poder = ler("g2_poder_g2_1.json")
    acessos = ler("g2_acessos.jsonl")
    dv = ler("g2_sondas_dev_contagens.json")

    C = []

    def add(secao, molde, *formas):
        C.append(Conferencia(secao, molde, list(formas)))

    # ── G2.1 nas bases ──
    for b in BENCH:
        assert v["1.7B"][b]["itens"] == v["8B"][b]["itens"], b
    macro = {m: sum(Decimal(str(v[m][b]["acerto"])) * 100 for b in BENCH) / 4 for m in BASES}
    nomes = {"ugphysics": "UGPhysics", "olympiadbench": "OlympiadBench", "phybench": "PHYBench",
             "scibench": "SciBench"}
    for b in BENCH:
        add("§3", f"| {nomes[b]} | {{}} | {{}}% | {{}}% | {{}}% | {{}}% |",
            milhar(v["1.7B"][b]["itens"]),
            pct(v["1.7B"][b]["acerto"]), pct(v["1.7B"][b]["fracoes"]["truncado"]),
            pct(v["8B"][b]["acerto"]), pct(v["8B"][b]["fracoes"]["truncado"]))
    add("§3", "| **Macro** | | **~{}** | | **~{}** | |", dec(macro["1.7B"]), dec(macro["8B"]))
    add("§2.3", "Por isso o G2.1 mede {}, {}, {} e {} itens.",
        *(milhar(v["1.7B"][b]["itens"]) for b in BENCH))

    # ── os benchmarks e a partição ──
    itens = c3["itens_por_benchmark"]
    add("§2.1", "| UGPhysics-en | resposta única de tipo limpo, sem duplicata exata | {} | {} |",
        milhar(itens["ugphysics"]), inteiro(k["ugphysics"]))
    add("§2.1", "| OlympiadBench | `OE_TO_physics_en_COMP`, em 113 agrupamentos | {} | {} |",
        milhar(itens["olympiadbench"]), inteiro(k["olympiadbench"]))
    add("§2.1", "| PHYBench | `fullques_v1`, os 100 com gabarito | {} | {} |",
        milhar(itens["phybench"]), inteiro(k["phybench"]))
    add("§2.1", "| SciBench-física | class, fund e thermo | {} | {} |",
        milhar(itens["scibench"]), inteiro(k["scibench"]))
    add("Resumo", "quatro benchmarks abertos ({} itens de teste)",
        milhar(sum(itens.values())))
    add("§4.1", "Duas sondas gulosas, sem exemplos, nos {} itens:",
        milhar(sondas["1.7B"]["itens"]))
    add("§2.2", "Ficaram {} itens de dev, {} de teste e {} numa **reserva lacrada**, em {} grupos.",
        milhar(len(particao["dev"])), milhar(len(particao["teste"])),
        milhar(len(particao["reserva"])), milhar(particao["grupos"]))

    # ── G2.3 ──
    ep = {m: evalplus[m]["resultado"] for m in BASES}
    add("§2.1", "o MMLU sem as matérias de Física ({} itens)", milhar(mmlu["1.7B"]["sem_fisica"]["itens"]))
    add("§2.1", "o EvalPlus (HumanEval+ e MBPP+, {} problemas)",
        milhar(ep["1.7B"]["amostras"]["humaneval"]["tarefas"] + ep["1.7B"]["amostras"]["mbpp"]["tarefas"]))
    add("§2.1", "o IFEval ({} prompts)", milhar(ifeval["1.7B"]["gulosa"]["n"]))
    add("§3", "| MMLU sem Física ({}) | {}% | {}% |", milhar(mmlu["1.7B"]["sem_fisica"]["itens"]),
        pct(mmlu["1.7B"]["sem_fisica"]["acerto"], 2), pct(mmlu["8B"]["sem_fisica"]["acerto"], 2))
    add("§3", "| IFEval, strict médio de {} amostras | {}% | {}% |",
        inteiro(ifeval["1.7B"]["amostras"]["n"] // ifeval["1.7B"]["gulosa"]["n"]),
        pct(ifeval["1.7B"]["amostras"]["strict_medio_das_amostras"], 2),
        pct(ifeval["8B"]["amostras"]["strict_medio_das_amostras"], 2))
    add("§3", "| EvalPlus, pass@1 plus nas {} | {}% | {}% |",
        milhar(ep["1.7B"]["amostras"]["humaneval"]["tarefas"] + ep["1.7B"]["amostras"]["mbpp"]["tarefas"]),
        dec(ep["1.7B"]["amostras"]["plus_542"], 2), dec(ep["8B"]["amostras"]["plus_542"], 2))
    g = {m: mmlu[m]["guarda_do_instrumento"] for m in BASES}
    add("§3", "**o MMLU de 57 matérias** dá {} e {}, contra {} e {} do relatório do Qwen3 (folga de ±{});",
        pct(mmlu["1.7B"]["mmlu_57"]["acerto"], 2), pct(mmlu["8B"]["mmlu_57"]["acerto"], 2),
        dec(g["1.7B"]["referencia"], 2), dec(g["8B"]["referencia"], 2),
        igual(dec(g["1.7B"]["folga"], 0), dec(g["8B"]["folga"], 0)))
    sg = {m: evalplus[m]["sanidade_gulosa"] for m in BASES}
    add("§3", "**a média dos 4 do EvalPlus na gulosa** dá {} e {}, contra {} e {} (folga de ±{}).",
        dec(ep["1.7B"]["gulosa"]["media_4"], 2), dec(ep["8B"]["gulosa"]["media_4"], 2),
        dec(sg["1.7B"]["referencia"], 2), dec(sg["8B"]["referencia"], 2),
        igual(dec(sg["1.7B"]["folga"], 0), dec(sg["8B"]["folga"], 0)))
    r540 = {m: evalplus[m]["referencia_540"]["amostras"]["plus_540"] for m in BASES}
    add("§3", "o pass@1 nas 540 é relatado ao lado: {}% e {}%.", dec(r540["1.7B"], 2), dec(r540["8B"], 2))

    # ── o corretor e o motor ──
    au = auditoria["auditoria"]
    n = auditoria["n"]
    add("§2.3", "A concordância foi de **{}%** ({} de {}), com **κ = {}**.",
        pct(au["concordancia_pass"]), inteiro(n - len(au["desacordos_pass"])), inteiro(n),
        dec(au["kappa_pass"], 3))
    add("§2.4", "Ela deu {} na 1,7B e {} na 8B", dec(kl["1.7B"]["kl_media_nats"], 5),
        dec(kl["8B"]["kl_media_nats"], 5))

    # ── as sondas ──
    def fr(m, b, sonda):
        """A fração exata, das contagens: sobre as sondas aplicáveis (S1, S2) ou os itens (união)."""
        x = s[m][b][sonda]
        return Fraction(x["suspeitos"], x["aplicaveis"] if "aplicaveis" in x else x["itens"])

    def fc3(bloco, b):
        """A fração exata de um bloco das contagens da condição 3."""
        return Fraction(bloco[b]["itens"], c3["itens_por_benchmark"][b])

    add("Resumo", "**{}% (1,7B) e {}% (8B)** do PHYBench", pct(fr("1.7B", "phybench", "S2"), 0),
        pct(fr("8B", "phybench", "S2"), 0))
    add("Resumo", "(1,7B: {}% e {}%; 8B: {}% e {}%)",
        pct(fr("1.7B", "ugphysics", "S2")), pct(fr("1.7B", "olympiadbench", "S2")),
        pct(fr("8B", "ugphysics", "S2")), pct(fr("8B", "olympiadbench", "S2")))
    pl = c3["placebo_8B_sobre_1.7B"]
    add("Resumo", "marcaria **{}%** do PHYBench com a lista de 13 fichas (S1 ou S2), e **{}%** com a híbrida "
        "(S1 com 13 fichas, S2 com trecho ≥32)",
        pct(fc3(pl["13_fichas"], "phybench"), 0), pct(fc3(pl["hibrida"], "phybench"), 0))
    add("Resumo", "A sonda do enunciado marca {}% no PHYBench, contra {}–{}% no OlympiadBench e {}–{}% no SciBench",
        igual(pct(fr("1.7B", "phybench", "S1"), 0), pct(fr("8B", "phybench", "S1"), 0)),
        pct(fr("1.7B", "olympiadbench", "S1"), 0), pct(fr("8B", "olympiadbench", "S1"), 0),
        pct(fr("1.7B", "scibench", "S1"), 0), pct(fr("8B", "scibench", "S1"), 0))

    for b, rot in (("ugphysics", "UGPhysics"), ("olympiadbench", "OlympiadBench-zh"),
                   ("scibench", "SciBench `_sol`")):
        add("§4.2", f"| {rot} ({{}}) | {{}} / {{}} | {{}} / {{}} |", inteiro(sdev[b]["S2"]["itens"]),
            inteiro(sdev[b]["S1"]["suspeitos"]), inteiro(sdev[b]["S1"]["aplicaveis"]),
            inteiro(sdev[b]["S2"]["suspeitos"]), inteiro(sdev[b]["S2"]["aplicaveis"]))
    add("§4.2", "explica pouco ({} dos {} suspeitos do UG)",
        inteiro(sdev["ugphysics"]["S2"]["so_copia_do_prompt"]), inteiro(sdev["ugphysics"]["S2"]["suspeitos"]))

    # ── o dev, pelo contador versionado ──
    ug = dv["ugphysics"]
    assert (ug["s2"]["suspeitos"], ug["s2"]["aplicaveis"]) == (
        sdev["ugphysics"]["S2"]["suspeitos"], sdev["ugphysics"]["S2"]["aplicaveis"])

    def taxa(x):
        return pct(Fraction(x["suspeitos"], x["aplicaveis"]), 0)

    rot, efe = ug["por_tipo"]["rotulo"], ug["por_tipo"]["efetivo"]
    add("§4.2", "No UG, a S2 marca {}% dos itens de resposta EX, {}% dos NV e {}% dos outros, pelo rótulo "
        "de tipo do UGPhysics (pelo tipo efetivo do corretor, {}%, {}% e {}%), e {}%, {}% e {}% por "
        "tercil do tamanho do resto da solução.",
        *(taxa(rot[t]) for t in ("EX", "NV", "outros")), *(taxa(efe[t]) for t in ("EX", "NV", "outros")),
        *(taxa(t) for t in ug["por_tercil"]))

    def fisher(x):
        mk, nm = x["marcados"], x["nao_marcados"]
        return fisher_bilateral(mk["acertam"], mk["itens"] - mk["acertam"],
                                nm["acertam"], nm["itens"] - nm["acertam"])

    def contagem(x):
        return inteiro(x["acertam"]), inteiro(x["itens"]), pct(Fraction(x["acertam"], x["itens"]), 0)

    rodadas = (("1.7B_it1", "1,7B, iteração 1"), ("1.7B_it2", "1,7B, iteração 2"), ("8B_it1", "8B, iteração 1"))
    for b, nome_b in (("ugphysics", "UGPhysics"), ("olympiadbench", "OlympiadBench-zh")):
        for chave, nome_r in rodadas:
            x = dv["acerto_k1"][chave][b]
            add("§4.2", f"| {nome_r} | {nome_b} | {{}}/{{}} ({{}}%) | {{}}/{{}} ({{}}%) | {{}} |",
                *contagem(x["marcados"]), *contagem(x["nao_marcados"]), dec(fisher(x), 2))
    todos = dv["acerto_k1"]["1.7B_it1"]["ugphysics_com_todos"]
    add("§4.2", "a primeira linha daria {}/{} contra {}/{}, p = {} sem correção.",
        *contagem(todos["marcados"])[:2], *contagem(todos["nao_marcados"])[:2], dec(fisher(todos), 2))

    cs = c3["com_sinal"]
    rotulos = {"ugphysics": "UGPhysics", "olympiadbench": "OlympiadBench",
               "phybench": "**PHYBench (nulo)**", "scibench": "SciBench"}
    for b in BENCH:
        for i, m in enumerate(BASES):
            nome = rotulos[b] if i == 0 else ""
            negr = "**" if b == "phybench" else ""
            s2 = (f"{negr}{{}}%{negr}", [pct(fr(m, b, "S2"))]) if b != "scibench" else ("sem solução", [])
            molde = (f"| {nome} | {m.replace('.', ',')} | {negr}{{}}%{negr} | {s2[0]} | {{}}% | "
                     f"{negr}{{}}%{negr} |")
            add("§4.4", molde, pct(fr(m, b, "S1")), *s2[1],
                igual(pct(fc3(cs["13_fichas"][m], b)), pct(fr(m, b, "uniao"))),
                pct(fc3(cs["hibrida"][m], b)))
    add("§4.4", "Ela marca {}% na 1,7B, o mesmo que no UG e no OlympiadBench, e sobe para {}% na 8B, "
        "mais do que no UG ({}%) e no OlympiadBench ({}%).",
        pct(fr("1.7B", "phybench", "S2"), 0), pct(fr("8B", "phybench", "S2"), 0),
        pct(fr("8B", "ugphysics", "S2")), pct(fr("8B", "olympiadbench", "S2")))
    def longo(m, b):
        """A S2 com trecho comum de ≥32 fichas, sobre as sondas S2 aplicáveis."""
        return Fraction(s[m][b]["S2"]["trecho_longo"], s[m][b]["S2"]["aplicaveis"])

    add("§4.4", "Ela marca {}% e {}% no PHYBench, contra {}% e {}% no UG e {}% e {}% no OlympiadBench "
        "(1,7B e 8B).",
        pct(longo("1.7B", "phybench"), 0), pct(longo("8B", "phybench"), 0),
        pct(longo("1.7B", "ugphysics")), pct(longo("8B", "ugphysics")),
        pct(longo("1.7B", "olympiadbench")), pct(longo("8B", "olympiadbench")))
    add("§4.4", "Ela fica em {}% no nulo nas duas bases", igual(pct(fr("1.7B", "phybench", "S1"), 0),
                                                         pct(fr("8B", "phybench", "S1"), 0)))
    add("§4.4", "{}–{}% no OlympiadBench. No SciBench, feito de problemas de livro-texto, vai de {}% para {}%, "
        "com {} casamentos de ≥32 fichas na 8B contra {} na 1,7B.",
        pct(fr("1.7B", "olympiadbench", "S1"), 0), pct(fr("8B", "olympiadbench", "S1"), 0),
        pct(fr("1.7B", "scibench", "S1"), 0), pct(fr("8B", "scibench", "S1"), 0),
        inteiro(s["8B"]["scibench"]["S1"]["trecho_longo"]),
        inteiro(s["1.7B"]["scibench"]["S1"]["trecho_longo"]))

    for b in BENCH:
        negr = "**" if b == "phybench" else ""
        add("§4.5", f"| {rotulos[b]} | {negr}{{}}%{negr} | {negr}{{}}%{negr} |",
            pct(fc3(pl["hibrida"], b)), pct(fc3(pl["13_fichas"], b)))
    add("§4.5", "a lista de 13 fichas marcaria memorização nova em {}% dos itens dele, e a híbrida em {}%.",
        pct(fc3(pl["13_fichas"], "phybench"), 0), pct(fc3(pl["hibrida"], "phybench"), 0))

    # ── as retomadas ──
    execucoes = list(sondas["1.7B"]["execucoes"].values())
    add("§5", "a medida caiu na sonda {} e foi retomada.", milhar(execucoes[0]))

    def retomadas(m, nota):
        return sum(1 for a in acessos if a["tamanho"] == m and a["nota"] == nota
                   and a["motivo"] == "retomada")

    add("§5", "na 1,7B, {} na G2.1, {} no IFEval, {} no EvalPlus e {} nas sondas; na 8B, {} na G2.1 e {} no IFEval.",
        inteiro(retomadas("1.7B", "")), inteiro(retomadas("1.7B", "ifeval")),
        inteiro(retomadas("1.7B", "evalplus")), inteiro(retomadas("1.7B", "sondas")),
        inteiro(retomadas("8B", "")), inteiro(retomadas("8B", "ifeval")))
    assert retomadas("8B", "evalplus") == retomadas("8B", "sondas") == 0

    # ── o poder ──
    cen = {m: poder["por_base"][m]["cenarios"] for m in BASES}

    def ef(m, nome):
        return cen[m][nome]["ganho_efetivo_para_poder_80"]

    def efetivo_no_fim(m, nome):
        pg = cen[m][nome]["por_ganho"]
        ultimo = max(pg, key=float)
        assert pg[ultimo]["poder"] < 0.8
        return pg[ultimo]["delta_macro_medio"]

    def ep_faixa(nome, ganhos=("10.0", "11.0", "12.0", "13.0")):
        valores = [cen[m][nome]["por_ganho"][g]["erro_padrao_macro"] for m in BASES for g in ganhos]
        return min(valores), max(valores)

    def curva(m, nome, campo="poder"):
        """(Δ_macro médio, campo) em cada ganho nominal, na ordem da grade."""
        pg = cen[m][nome]["por_ganho"]
        gs = sorted(pg, key=float)
        return [pg[x]["delta_macro_medio"] for x in gs], [pg[x][campo] for x in gs]

    # Os quatro cenários com marcas sorteiam as mesmas réplicas: o mesmo Δ_macro e as mesmas
    # condições 1 e 2. De +8 em diante a condição 2 passa em todas, e a regra sem a condição 3
    # é a condição 1: o custo da condição 3 se mede nas mesmas réplicas.
    for m in BASES:
        ref = cen[m][COM_MARCAS[0]]["por_ganho"]
        for nome in COM_MARCAS[1:]:
            for g, x in cen[m][nome]["por_ganho"].items():
                assert all(x[c] == ref[g][c] for c in ("delta_macro_medio", "condicao_1", "condicao_2")), (m, nome, g)
    com_ganho = sorted(float(g) for g in cen["1.7B"][COM_MARCAS[0]]["por_ganho"] if float(g) > 0)
    assert all(cen[m][nome]["por_ganho"][g]["condicao_2"] == 1.0
               for m in BASES for nome in COM_MARCAS for g in cen[m][nome]["por_ganho"] if float(g) > 0)

    def custo_pareado(m, nome):
        xs, passa = curva(m, nome)
        _, c1 = curva(m, nome, "condicao_1")
        a, b = ponto_linear(xs, passa), ponto_linear(xs, c1)
        assert abs(a - ef(m, nome)) < 0.006, (m, nome, a, ef(m, nome))  # o JSON grava 2 casas
        return a - b

    da_regra = [ef(m, nome) for m in BASES for nome in CENARIOS_DA_REGRA]
    lo, hi = dec(min(da_regra)), dec(max(da_regra))
    tres_h = igual(dec(ef("1.7B", "regra_hibrida_marcas_3x"), 0), dec(ef("8B", "regra_hibrida_marcas_3x"), 0))
    uni = [dec(ef(m, "regra_ganho_uniforme")) for m in BASES]
    marc = [dec(ef(m, "regra_com_marcas_do_placebo")) for m in BASES]
    conc = [dec(ef(m, "regra_ganho_concentrado_30")) for m in BASES]
    add("Resumo", "**A régua exige de +{} a +{} pontos, ou ~+{}.**", lo, hi, tres_h)
    add("Resumo", "a partir de **+{} a +{}** pontos de ganho efetivo", lo, hi)
    add("Resumo", "conforme o cenário: +{} e +{} com o ganho uniforme nos itens, simulado sem as marcas de "
        "memorização nova; +{} (1,7B) e +{} (8B) com o ganho concentrado em 30% dos itens e as marcas "
        "caindo ao acaso (+{} e +{} sem as marcas). Se as marcas caírem 3× mais nos itens que ganham, a "
        "partir de **~+{}**, com a lista híbrida.", *uni, *marc, *conc, tres_h)
    add("Resumo", "distância entre as duas bases (~{} pontos)", dec(macro["8B"] - macro["1.7B"]))

    def poder_em(m, nome, g):
        return cen[m][nome]["por_ganho"][g]["poder"]

    add("§4.2", "com +13 nominal e a lista de 13 fichas, passa em {}% (1,7B) e {}% (8B) das vezes com as "
        "marcas 3×, e em {}% e {}% com as marcas ao acaso.",
        *(pct(poder_em(m, "regra_13_marcas_3x", "13.0"), 0) for m in BASES),
        *(pct(poder_em(m, "regra_com_marcas_do_placebo_13", "13.0"), 0) for m in BASES))

    linhas = (("Ganho uniforme", "regra_ganho_uniforme"),
              ("Ganho concentrado (hipótese)", "regra_ganho_concentrado_30"),
              ("Concentrado, marcas ao acaso, lista híbrida (a da regra)", "regra_com_marcas_do_placebo"),
              ("Concentrado, marcas ao acaso, lista de 13 fichas", "regra_com_marcas_do_placebo_13"),
              ("Concentrado, marcas 3× nos itens que ganham, lista híbrida", "regra_hibrida_marcas_3x"),
              ("Uma amostra por item no ΦGen (k=1), concentrado; não é a regra", "gulosa_k1"))
    for rot, nome in linhas:
        add("§6", f"| {rot} | +{{}} | +{{}} |", dec(ef("1.7B", nome)), dec(ef("8B", nome)))
    assert ef("8B", "regra_13_marcas_3x") is None
    add("§6", "| Concentrado, marcas 3× nos itens que ganham, lista de 13 fichas | +{} | acima de +{} |",
        dec(ef("1.7B", "regra_13_marcas_3x")), dec(efetivo_no_fim("8B", "regra_13_marcas_3x")))
    add("§6", "em {} réplicas por ganho", inteiro(cen["1.7B"]["regra_ganho_uniforme"]["replicas"]))

    p10 = [poder_em(m, nome, "10.0") for m in BASES for nome in cen[m]]
    ef10 = [cen[m][nome]["por_ganho"]["10.0"]["delta_macro_medio"] for m in BASES for nome in cen[m]]
    add("§6", "Com a regra como está, ela passa com 80% de chance a partir de +{} a +{} de ganho efetivo, "
        "conforme o cenário: +{} e +{} com o ganho uniforme, que foi simulado sem as marcas, e +{} e +{} "
        "com o ganho concentrado e as marcas ao acaso. Como a condição 3 só tira poder, o uniforme com "
        "as marcas ficaria em +{} e +{} ou acima; isso não foi simulado. Com as marcas 3× nos itens que "
        "ganham e a lista híbrida, a partir de ~+{}. Com +10 nominal (de {} a {} de ganho efetivo, "
        "conforme o cenário), a regra passa em {} a {}% das vezes ({}% e {}% no concentrado;",
        lo, hi, *uni, *marc, *uni, tres_h, dec(min(ef10)), dec(max(ef10)),
        pct_curto(min(p10)), pct_curto(max(p10)),
        *(pct_curto(poder_em(m, "regra_ganho_concentrado_30", "10.0")) for m in BASES))

    def nominal(m, nome):
        return dec(cen[m][nome]["ganho_para_poder_80"])

    add("§6", "No nominal, que é o ganho verdadeiro do script, a 8B sai em +{} sem as marcas e em +{} com "
        "as marcas ao acaso e a híbrida; a 1,7B, em +{} e +{}.",
        nominal("8B", "regra_ganho_concentrado_30"), nominal("8B", "regra_com_marcas_do_placebo"),
        nominal("1.7B", "regra_ganho_concentrado_30"), nominal("1.7B", "regra_com_marcas_do_placebo"))
    u_lo, u_hi = ep_faixa("regra_ganho_uniforme")
    g_lo, g_hi = ep_faixa("gulosa_k1")
    add("§6", "O uniforme fica abaixo: +{} e +{}, com erro-padrão de {}–{},",
        dec(ef("1.7B", "regra_ganho_uniforme")), dec(ef("8B", "regra_ganho_uniforme")),
        dec(u_lo, 2), dec(u_hi, 2))
    add("§6", "com uma amostra por item no ΦGen, saiu {}–{},", dec(g_lo, 2), dec(g_hi, 2))

    replicas = cen["1.7B"]["regra_ganho_uniforme"]["replicas"]
    desvios = {}
    for m in BASES:
        for nome in cen[m]:
            xs, ys = curva(m, nome)
            lin, pro = ponto_linear(xs, ys), ponto_probit(xs, ys, 1 / replicas)
            if lin is not None and pro is not None:
                desvios[m, nome] = pro - lin
    # Todas as travessias de 80% descem no probit; a maior é a do uniforme da 1,7B, em que o
    # poder chega a 1,0 e o valor depende de onde se corta a borda.
    assert len(desvios) == 13 and all(d < 0 for d in desvios.values()), desvios
    assert min(desvios, key=desvios.get) == ("1.7B", "regra_ganho_uniforme")
    _, um = curva("1.7B", "regra_ganho_uniforme")
    pg_u = sorted(cen["1.7B"]["regra_ganho_uniforme"]["por_ganho"], key=float)
    teto = float(pg_u[um.index(1.0)])
    add("§6", "Interpolando no probit, ele desce em todos os cenários, de {} a {} (no uniforme da 1,7B, o "
        "valor depende de como se trata o poder 1,0 em +{}): a interpolação linear põe a barra um pouco acima.",
        dec(-max(desvios.values()), 3), dec(-min(desvios.values()), 2), dec(teto, 0))

    def custo(m, nome, base):
        return Decimal(str(ef(m, nome))) - Decimal(str(ef(m, base)))

    add("§6", "a regra sem a condição 3 é a condição 1 (a condição 2 passa em todas as réplicas de +{} a "
        "+{}). Com as marcas ao acaso, a condição 3 custa +{} (1,7B) e +{} (8B) com a lista híbrida, e +{} "
        "e +{} com a de 13 fichas.",
        dec(com_ganho[0], 0), dec(com_ganho[-1], 0),
        *(dec(custo_pareado(m, "regra_com_marcas_do_placebo"), 2) for m in BASES),
        *(dec(custo_pareado(m, "regra_com_marcas_do_placebo_13"), 2) for m in BASES))
    extra_8b = Decimal(str(efetivo_no_fim("8B", "regra_13_marcas_3x"))) - Decimal(str(ef("8B", "regra_hibrida_marcas_3x")))
    add("§6", "Com as marcas 3× nos itens que ganham, ela custa +{} e +{} com a híbrida, e a de 13 fichas, "
        "que marca mais, custa ainda +{} na 1,7B e mais de +{} na 8B.",
        *(dec(custo_pareado(m, "regra_hibrida_marcas_3x")) for m in BASES),
        dec(custo("1.7B", "regra_13_marcas_3x", "regra_hibrida_marcas_3x")), truncado(extra_8b))

    def ep12(m, nome):
        return cen[m][nome]["por_ganho"]["12.0"]["erro_padrao_macro"]

    razoes = [Decimal(str(ep12(m, "gulosa_k1"))) / Decimal(str(ep12(m, "regra_ganho_concentrado_30"))) - 1
              for m in BASES]
    add("§6", "aumenta o erro-padrão em ~{}% (de {} para {} na 1,7B e de {} para {} na 8B, com +12 de ganho).",
        igual(*({str(int((r * 10).quantize(Decimal(1), rounding=ROUND_HALF_UP)) * 10)} for r in razoes)),
        dec(ep12("1.7B", "regra_ganho_concentrado_30"), 2), dec(ep12("1.7B", "gulosa_k1"), 2),
        dec(ep12("8B", "regra_ganho_concentrado_30"), 2), dec(ep12("8B", "gulosa_k1"), 2))

    # ── o que isso pede ──
    add("§7", "precisa de +{} a +{} pontos de ganho efetivo sobre a própria base, conforme o cenário, ou "
        "de ~+{} se as marcas de memorização nova caírem 3× mais nos itens que ganham (com a lista híbrida);",
        lo, hi, tres_h)
    add("§7", "a 1,7B iria de ~{} a ~{}, e a 8B de ~{} a ~{}.", dec(macro["1.7B"]),
        dec(macro["1.7B"] + 12), dec(macro["8B"]), dec(macro["8B"] + 12, 0))
    assert macro["1.7B"] + 12 > macro["8B"]  # "O ΦGen-1,7B teria de superar a 8B-base."
    add("§7", "e ~{} e ~{} no macro de Física do G2.", dec(macro["1.7B"]), dec(macro["8B"]))
    return C


TABELA_FISHER = re.compile(
    r"\| [^|]+ \| [^|]+ \| (\d+)/(\d+) \((\d+)%\) \| (\d+)/(\d+) \((\d+)%\) \| (\d+,\d+) \|")


def conferir_fisher(texto: str) -> list[str]:
    """A tabela de Fisher do §4.2: os percentuais e os p-valores saem das contagens escritas."""
    erros = []
    linhas = TABELA_FISHER.findall(texto)
    if len(linhas) != 6:
        erros.append(f"§4.2: esperava 6 linhas na tabela de Fisher, achei {len(linhas)}")
    for a, n1, pa, c, n2, pc, p in linhas:
        a, n1, pa, c, n2, pc = map(int, (a, n1, pa, c, n2, pc))
        for x, n, escrito in ((a, n1, pa), (c, n2, pc)):
            if str(escrito) not in {s.split(",")[0] for s in pct(Fraction(x, n), 0)}:
                erros.append(f"§4.2: {x}/{n} escrito como {escrito}%")
        calculado = fisher_bilateral(a, n1 - a, c, n2 - c)
        if p not in dec(calculado, 2):
            erros.append(f"§4.2: {a}/{n1} contra {c}/{n2}: p escrito {p}, calculado {calculado:.4f}")
    m = re.search(r"a primeira linha daria (\d+)/(\d+) contra (\d+)/(\d+), p = (\d+,\d+)", texto)
    if not m:
        erros.append("§4.2: não achei a linha \"a primeira linha daria …\"")
    else:
        a, n1, c, n2 = map(int, m.groups()[:4])
        calculado = fisher_bilateral(a, n1 - a, c, n2 - c)
        if m.group(5) not in dec(calculado, 2):
            erros.append(f"§4.2: {a}/{n1} contra {c}/{n2}: p escrito {m.group(5)}, calculado {calculado:.4f}")
    return erros


def conferir(texto: str) -> tuple[int, list[str]]:
    plano = normalizar(texto)
    erros = []
    lista = conferencias()
    for c in lista:
        rx = c.regex()
        if rx is None:
            erros.append(f"{c.secao}: valores divergentes entre as bases ou moldes errados: {c.esperado()}")
        elif not rx.search(plano):
            erros.append(f"{c.secao}: não achei no rascunho: {c.esperado()}")
    erros += conferir_fisher(plano)
    return len(lista) + 1, erros


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rascunho", type=Path, default=RASCUNHO)
    args = ap.parse_args(argv)
    total, erros = conferir(args.rascunho.read_text(encoding="utf-8"))
    for e in erros:
        print("FALHA", e)
    print(f"{total - len(erros)} de {total} conferências batem" if not erros
          else f"{len(erros)} falha(s) em {total} conferências")
    return 1 if erros else 0


if __name__ == "__main__":
    sys.exit(main())
