"""Regressão da varredura de descontaminação do corpus do CPT (DOC-12 §3.7.9 B; DOC-04 §6).

Tudo aqui é SINTÉTICO: itens e documentos inventados neste arquivo. Nenhum carregador
real do G2 é chamado e nenhum item de benchmark é lido (o lacre do DOC-12 §3.7.4).

O que fica trancado:

1. **A normalização congelada.** A busca rápida de 13-gramas (vocabulário dos itens,
   hash de 64 bits em numpy, conferência exata das tuplas) acha EXATAMENTE o que
   `phifm.eval.g2.ngramas` acharia — teste de propriedade com acentos, grego, CJK,
   dígitos, sublinhado, LaTeX, quebras de linha e caixa especial (`İ`, `ß`, `ẞ`, sigma
   final). Um 13-grama nunca atravessa dois documentos.
2. **A regra.** 13-grama de enunciado e de solução tiram; 12-grama não; frase-feita por
   ≥3 problemas e por >limiar documentos não tiram; subitens de um mesmo problema não
   fazem frase-feita uns dos outros na leitura padrão, e fazem na literal (as duas
   leituras saem dos mesmos parciais); o limiar de itens aceita qualquer valor ≥1; o
   gabarito tira pela forma canônica mesmo escrito com outros espaços e delimitadores,
   só com ≥8 fichas e respeitando a fronteira numérica.
3. **A busca de gabaritos é exata**: o hash rolante em baldes acha as mesmas ocorrências
   que a busca ingênua com a fronteira numérica, inclusive sobrepostas; lotes, leituras
   e blocos pequenos não mudam nada.
4. **Os itens**: todo o G2 (MMLU dev, validation e test; IFEval teste, dev e envelope;
   MBPP fora do MBPP+; todas as soluções do OlympiadBench), um por (benchmark, id); os
   adaptadores do script, com parquet sintéticos.
5. **A passada**: contagem por benchmark, retomada, paralelo = serial, BLAKE3 e cadeia
   de manifestos conferidos, segmentos longos contados, a interface com o consumidor.
6. **O lacre**: nenhum arquivo de saída tem trecho (≥20 caracteres) de texto de item, e
   o relatório e os parciais declaram o lacre dos parciais e das linhas das remoções.

A vazão (MB/s por trabalhador nos dois vetores, corpus sintético de ~50 MB) é medida por
`test_vazao_corpus_sintetico`, que só roda com `PHIFM_MEDIR_VAZAO=1`.
"""
from __future__ import annotations

import ast
import importlib.util
import itertools
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from phifm.corpus.decontaminate import semantico as sem  # noqa: E402
from phifm.corpus.decontaminate import varredura as v  # noqa: E402
from phifm.eval import g2  # noqa: E402  (a referência congelada: só numpy)

# ── textos sintéticos ────────────────────────────────────────────────────────

E1 = ("a block of mass m slides down a frictionless incline of angle theta starting from "
      "rest at a height h above the floor of the laboratory")
S1 = ("by conservation of energy the potential energy m g h becomes kinetic energy one half "
      "m v squared at the bottom so the final speed is the square root of two g h")
E2 = ("two identical capacitors are connected in series to an ideal battery of voltage V "
      "and then one capacitor is filled with a dielectric slab of constant kappa")
E3 = ("a thin converging lens of focal length f forms a real image of a candle placed at a "
      "distance three f from the lens on the principal axis")
E4 = ("which of the following statements about the photoelectric effect is correct when "
      "the intensity of the incident monochromatic light is doubled")
FRASE = ("the answer should be given in standard international units with three "
         "significant figures")
GAB = r"\frac{1}{2} m v^{2} + m g h"
GAB2 = r"\kappa C_{0} V / (1+\kappa) \cdot 2"
GAB_NUM = r"1.5\times10^{-5}"
# um problema do OlympiadBench com três subquestões sobre o mesmo contexto
CTX = ("a uniform rod of length two l and mass m is hinged at one end to a vertical wall "
       "and is held horizontal by a light inextensible string attached to its free end "
       "the string makes an angle alpha with the rod and the system is in equilibrium")
Q1 = "find the tension in the string in terms of m g and alpha"
Q2 = "find the horizontal and vertical components of the force exerted by the hinge"
Q3 = "the string is suddenly cut find the initial angular acceleration of the rod"
SA = ("taking torques about the hinge the vertical component of the tension balances half "
      "the weight of the rod so the tension equals m g over two sine alpha")
SB = ("alternatively resolve the forces along the rod and perpendicular to it and use the "
      "balance of moments about the centre of mass of the uniform rod")
S2 = ("the horizontal hinge force balances the horizontal component of the tension and the "
      "vertical hinge force supplies the remaining half of the weight")
# o dev do IFEval, o envelope (cabeçalho + uma demonstração) e uma tarefa do MBPP-dev
E5 = ("write a short poem about the ocean at night using exactly four stanzas and do not "
      "use any commas anywhere in your entire response")
DEMO_Q = ("list three advantages of electric bicycles for commuting in a big city and "
          "answer in lowercase letters only")
DEMO_A = ("electric bicycles are cheaper to run than cars they let riders skip traffic jams "
          "and they produce no exhaust at the point of use")
ENVELOPE = ("you are a careful assistant that follows every formatting instruction exactly"
            f"\n\n# Query\n{DEMO_Q}\n\n# Answer\n{DEMO_A}\n\n")
MBPP_DEV_TEXTO = ("write a function to count the number of vowels in a given string while "
                  "ignoring the case of every letter")
CODIGO_DEV = "def contar(s):\n    return sum(c in 'aeiou' for c in s.lower())\n"
NOVOS = (CTX, Q1, Q2, Q3, SA, SB, S2, E5, DEMO_Q, DEMO_A, MBPP_DEV_TEXTO, CODIGO_DEV)


def item(bench: str, id_: str, enunciado: str = "", solucao: str = "",
         gabaritos: tuple[str, ...] = (), particoes: tuple[str, ...] = ("teste",),
         problema: str = "") -> v.ItemG2:
    return v.ItemG2(bench, id_, tuple(particoes), v._textos(enunciado), v._textos(solucao),
                    tuple(gabaritos), problema)


def por_caractere(textos):
    """Contador de fichas falso: uma ficha por caractere da forma canônica."""
    return [len(t) for t in textos]


def indice(itens, **kw) -> v.Indice:
    kw.setdefault("contar_fichas", por_caractere)
    return v.construir_indice(itens, **kw)


def palavras_de(texto: str, a: int, b: int) -> str:
    return " ".join(texto.split()[a:b])


def escrever_raiz(raiz: Path, etapas) -> str:
    """O MANIFESTO-RAIZ das etapas, selado como a cadeia do projeto o sela (o
    `hash_manifesto` é o BLAKE3 do arquivo de manifesto como está). Devolve o hash_raiz."""
    from phifm.core.schema.reprodutibilidade import EtapaRef, ManifestoRaiz, hash_arquivo

    refs = []
    for etapa in etapas:
        caminho = f"data/processed/{etapa}/_manifesto_etapa.json"
        refs.append(EtapaRef(tipo="processamento", caminho=caminho, etapa=etapa,
                             manifesto_id=f"m-{etapa}",
                             hash_manifesto=hash_arquivo(raiz / caminho)))
    mr = ManifestoRaiz(etapas=refs).selar()
    (raiz / "data/processed/MANIFESTO-RAIZ.json").write_text(mr.model_dump_json(indent=1),
                                                            encoding="utf-8")
    return mr.hash_raiz


def escrever_corpus(raiz: Path, etapas: dict[str, list[list[str | None]]],
                    blake3_errado: bool = False, linhas_por_grupo: int | None = None) -> str:
    """Parquet + manifestos de etapa + MANIFESTO-RAIZ, no formato do projeto, com a
    cadeia válida. Devolve o hash_raiz."""
    from phifm.core.schema.reprodutibilidade import hash_arquivo

    proc = raiz / "data" / "processed"
    for etapa, arquivos in etapas.items():
        pasta = proc / etapa
        pasta.mkdir(parents=True, exist_ok=True)
        idx = {}
        for k, docs in enumerate(arquivos):
            nome = f"part-{k:05d}.parquet"
            tab = pa.table({"arxiv_id": pa.array([f"{etapa}-{k}-{i}" for i in range(len(docs))],
                                                 pa.large_string()),
                            "texto": pa.array(docs, pa.large_string())})
            pq.write_table(tab, pasta / nome, row_group_size=linhas_por_grupo)
            idx[nome] = "0" * 64 if blake3_errado else hash_arquivo(pasta / nome)
        (pasta / "_progresso.json").write_text("{}", encoding="utf-8")
        idx["_progresso.json"] = hash_arquivo(pasta / "_progresso.json")
        (pasta / "_manifesto_etapa.json").write_text(
            json.dumps({"etapa": etapa, "raiz": f"data/processed/{etapa}",
                        "checksum_index": idx}), encoding="utf-8")
    return escrever_raiz(raiz, list(etapas))


def rodar(ind: v.Indice, raiz: Path, saida: Path, etapas, trabalhadores: int = 1,
          leitura: str = v.LEITURA_PADRAO):
    arquivos, h = v.listar_arquivos(etapas, raiz=raiz)
    passada = v.varrer(ind.busca, arquivos, saida, trabalhadores=trabalhadores)
    rel = v.finalizar(ind, arquivos, saida, raiz_da_cadeia=h, leitura=leitura)
    rem = pq.read_table(saida / "remocoes.parquet").to_pylist()
    return rel, rem, passada


def resumo(rem) -> list[tuple]:
    return [(x["etapa"], x["arquivo"], x["linha"], x["vetor"], x["benchmarks"]) for x in rem]


def parciais_sem_tempos(saida: Path) -> dict[str, dict]:
    saida_parcial = {}
    for p in sorted((saida / "parcial").rglob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        d.pop("segundos"), d.pop("gravado_em")
        saida_parcial[p.relative_to(saida).as_posix()] = d
    return saida_parcial


# ══════════════════════════════════════════════════════════════════════════════
# 1. A normalização congelada (teste de propriedade)
# ══════════════════════════════════════════════════════════════════════════════

FICHAS = [
    "energia", "Energia", "ENERGIA", "café", "cafe\u0301", "naïve", "ΣΟΦΙΑΣ", "σοφίας",
    "ΟΔΟΣ", "οδος", "Ωμέγα", "物理", "能量守恒", "量子", "x_1", "__init__", "a_b", "_", "42",
    "3.14", "10^{-3}", "²", "٣", "Ⅻ", "İstanbul", "istanbul", "İ", "straße", "STRASSE", "ẞ",
    "ǅemal", "ﬁnal", "\\frac{a}{b}", "$E=mc^2$", "\\alpha", "\\mathbf{F}", "µ", "Ω", "ø",
    "the", "of", "a", "and", "to", "in", "is", "mass", "Force", "VELOCITY", "x", "y", "z",
    "don't", "l'eau", "e-mail", "co-op", "αβγ", "ΑΒΓ", "Привет", "мир", "عربي", "हिन्दी",
]
SEPARADORES = [" ", " ", " ", "  ", "\n", "\t", ", ", ". ", " - ", "\n\n", "/", "(", ") ",
               "'", "’", ": ", "\u00a0", "—"]


def texto_aleatorio(rng: random.Random, k: int) -> str:
    return "".join(rng.choice(FICHAS) + rng.choice(SEPARADORES) for _ in range(k))


def transformar(rng: random.Random, t: str) -> str:
    return rng.choice([t, t.upper(), t.lower(), t.title(), t.casefold(),
                       t.replace(" ", "\n"), t.replace(" ", " , ")])


@pytest.mark.parametrize("semente", [1, 2, 3])
def test_ngramas_iguais_a_referencia_congelada(semente):
    """`palavras`/`ngramas_texto` são a normalização do `g2.ngramas`, caractere a caractere."""
    rng = random.Random(semente)
    for _ in range(200):
        t = texto_aleatorio(rng, rng.randint(0, 40))
        for n in (1, 2, 13):
            assert v.ngramas_texto(t, n) == g2.ngramas(t, n)


@pytest.mark.parametrize("semente", [11, 12, 13, 14])
def test_busca_rapida_acha_exatamente_o_que_g2_ngramas_acha(semente):
    """Propriedade: para itens e documentos aleatórios, os 13-gramas achados em cada
    documento são `g2.ngramas(doc) ∩ (13-gramas dos itens em <3 itens)`."""
    rng = random.Random(semente)
    itens, textos_itens = [], []
    for k in range(25):
        en = texto_aleatorio(rng, rng.randint(5, 45))
        so = texto_aleatorio(rng, rng.randint(0, 45)) if rng.random() < 0.6 else ""
        if k % 5 == 0 and itens:      # 13-grama compartilhado entre itens
            en += " " + textos_itens[-1][0]
        itens.append(item(rng.choice(["ugphysics", "mmlu", "ifeval"]), f"i/{k}", en, so))
        textos_itens.append([t for t in (en, so) if t])
    ind = indice(itens)

    por_item = [set().union(*(g2.ngramas(t, 13) for t in ts)) for ts in textos_itens]
    cont: dict[str, int] = {}
    for s in por_item:
        for g in s:
            cont[g] = cont.get(g, 0) + 1
    esperado_itens = {g for g, c in cont.items() if c < 3}

    inv = {i: w for w, i in ind.busca.vocab.items()}
    achado_itens = {" ".join(inv[int(x)] for x in linha) for linha in ind.busca.gramas}
    assert achado_itens == esperado_itens

    docs = []
    for _ in range(40):
        partes = [texto_aleatorio(rng, rng.randint(0, 15))]
        if rng.random() < 0.8:
            fonte = rng.choice(rng.choice(textos_itens))
            a = rng.randint(0, max(0, len(fonte) - 1))
            partes.append(transformar(rng, fonte[a:a + rng.randint(20, 400)]))
        partes.append(texto_aleatorio(rng, rng.randint(0, 15)))
        docs.append(rng.choice(SEPARADORES).join(partes))
    docs += ["", "\x00", textos_itens[0][0]]
    r = v.varrer_textos(docs, ind.busca, vetores=("13grama",))
    for d, t in enumerate(docs):
        achado = {" ".join(inv[int(x)] for x in ind.busca.gramas[g])
                  for g in r.gramas_id[r.gramas_doc == d].tolist()}
        assert achado == g2.ngramas(t, 13) & esperado_itens, f"documento {d}"


def test_13grama_nao_atravessa_documentos():
    ind = indice([item("ugphysics", "m/1", E1)])
    w = E1.split()
    r = v.varrer_textos([" ".join(w[:7]), " ".join(w[7:13]), " ".join(w[:13])], ind.busca,
                        vetores=("13grama",))
    assert set(r.gramas_doc.tolist()) == {2}


def test_conferencia_da_normalizacao_passa_com_a_referencia_e_pega_divergencia():
    v.conferir_normalizacao(g2.ngramas)

    def errada(texto, n=13):   # sem o .lower(): a conferência tem de recusar
        p = __import__("re").findall(r"\w+", texto)
        return {" ".join(p[i:i + n]) for i in range(len(p) - n + 1)}

    with pytest.raises(AssertionError):
        v.conferir_normalizacao(errada)


# ══════════════════════════════════════════════════════════════════════════════
# 2. A regra, de ponta a ponta (passada + finalização)
# ══════════════════════════════════════════════════════════════════════════════


def test_13grama_de_enunciado_tira_e_de_solucao_tira(tmp_path):
    ind = indice([item("ugphysics", "m/1", E1, S1)])
    docs = ["intro text " + palavras_de(E1, 3, 16) + " more words",
            "we note that " + palavras_de(S1, 10, 23) + " indeed",
            "nothing to see here at all in this physics paper"]
    escrever_corpus(tmp_path, {"et": [docs]})
    _, rem, _ = rodar(ind, tmp_path, tmp_path / "saida", ["et"])
    assert resumo(rem) == [("et", "part-00000.parquet", 0, "13grama", ["ugphysics"]),
                           ("et", "part-00000.parquet", 1, "13grama", ["ugphysics"])]


def test_12grama_nao_tira(tmp_path):
    ind = indice([item("ugphysics", "m/1", E1, S1)])
    docs = ["consider " + palavras_de(E1, 0, 12) + " unrelated words follow",
            palavras_de(S1, 0, 12) + ". " + palavras_de(S1, 12, 24)]  # o ponto não quebra...
    escrever_corpus(tmp_path, {"et": [docs]})
    _, rem, _ = rodar(ind, tmp_path, tmp_path / "saida", ["et"])
    # ...porque \w+ ignora pontuação: o segundo documento TEM 13 palavras seguidas de S1
    assert resumo(rem) == [("et", "part-00000.parquet", 1, "13grama", ["ugphysics"])]


def test_frase_feita_por_tres_itens_nao_tira_e_por_dois_tira(tmp_path):
    tres = [item("ugphysics", "m/1", E1 + " " + FRASE), item("scibench", "c/1", E2 + " " + FRASE),
            item("mmlu", "test/1", E4 + " " + FRASE)]
    ind = indice(tres)
    assert ind.estatisticas["gramas"]["frase_feita_por_itens"] >= 1
    assert ind.estatisticas["gramas"]["frase_feita_por_problemas"] >= 1
    escrever_corpus(tmp_path, {"et": [["see: " + FRASE + " ok"]]})
    _, rem, _ = rodar(ind, tmp_path, tmp_path / "s3", ["et"])
    assert rem == []
    _, rem, _ = rodar(indice(tres[:2]), tmp_path, tmp_path / "s2", ["et"])
    assert resumo(rem) == [("et", "part-00000.parquet", 0, "13grama",
                            ["scibench", "ugphysics"])]


def test_frase_feita_por_problemas_e_as_duas_leituras(tmp_path):
    """Três subitens do OlympiadBench com o mesmo contexto são UM problema: o contexto não
    é frase-feita dele mesmo na leitura padrão (sai o documento que copia o enunciado
    principal com os rótulos das partes) e é na literal. Trocar a leitura é só finalizar
    de novo, sobre os MESMOS parciais."""
    sub = [item("olympiadbench", f"o/{k}", CTX + "\n\n" + q, problema="teste/0")
           for k, q in enumerate((Q1, Q2, Q3), 1)]
    ind = indice([*sub, item("ugphysics", "m/1", E1)])
    g = ind.estatisticas["gramas"]
    do_contexto = len(g2.ngramas(CTX, 13))
    assert g["frase_feita_por_problemas"] == 0
    assert g["frase_feita_por_itens"] == g["diferem_entre_leituras"] == do_contexto
    assert ind.estatisticas["itens"]["por_benchmark"]["olympiadbench"]["problemas"] == 1
    assert ind.estatisticas["gramas"]["por_benchmark"]["olympiadbench"][
        "frase_feita_por_itens"] == do_contexto

    docs = ["problem three " + CTX + " part a asks for the tension and part b for the hinge",
            " ".join(CTX.split()[-6:] + Q1.split()[:7]),       # atravessa para a questão
            palavras_de(E1, 0, 13),
            "nada"]
    escrever_corpus(tmp_path, {"et": [docs]})
    arquivos, h = v.listar_arquivos(["et"], raiz=tmp_path)
    saida = tmp_path / "s"
    v.varrer(ind.busca, arquivos, saida, trabalhadores=1)
    parciais = {p: p.stat().st_mtime_ns for p in (saida / "parcial").rglob("*.json")}

    rel_p = v.finalizar(ind, arquivos, saida, raiz_da_cadeia=h)
    rem_p = pq.read_table(saida / "remocoes.parquet").to_pylist()
    atingidos_p = json.loads((saida / "itens_atingidos.json").read_text(encoding="utf-8"))
    assert resumo(rem_p) == [("et", "part-00000.parquet", 0, "13grama", ["olympiadbench"]),
                             ("et", "part-00000.parquet", 1, "13grama", ["olympiadbench"]),
                             ("et", "part-00000.parquet", 2, "13grama", ["ugphysics"])]
    assert atingidos_p["olympiadbench"] == ["o/1", "o/2", "o/3"]

    rel_i = v.finalizar(ind, arquivos, saida, raiz_da_cadeia=h, leitura="itens")
    rem_i = pq.read_table(saida / "remocoes.parquet").to_pylist()
    atingidos_i = json.loads((saida / "itens_atingidos.json").read_text(encoding="utf-8"))
    assert [x["linha"] for x in rem_i] == [1, 2]
    assert atingidos_i == {"olympiadbench": ["o/1"], "ugphysics": ["m/1"]}
    assert all(p.stat().st_mtime_ns == t for p, t in parciais.items())  # passada intacta

    assert (rel_p["leitura_da_frase_feita"], rel_i["leitura_da_frase_feita"]) == (
        "problemas", "itens")
    for rel in (rel_p, rel_i):
        le = rel["leituras"]
        assert le["problemas"]["documentos_removidos"] == 3
        assert le["itens"]["documentos_removidos"] == 2
        assert le["documentos_que_diferem"] == 1
        assert le["gramas_que_diferem"] == {**le["gramas_que_diferem"], "no_indice": do_contexto,
                                            "presentes_no_corpus": do_contexto,
                                            "eficazes": do_contexto}
        assert le["problemas"]["por_benchmark"]["olympiadbench"]["itens_atingidos"] == 3
        assert le["itens"]["por_benchmark"]["olympiadbench"]["itens_atingidos"] == 1
    assert {k: x for k, x in rel_p["leituras"].items() if k != "escolhida"} == {
        k: x for k, x in rel_i["leituras"].items() if k != "escolhida"}
    assert rel_p["total"]["documentos_removidos"] == 3
    assert rel_i["total"]["documentos_removidos"] == 2
    assert rel_i["por_benchmark"]["olympiadbench"]["itens_atingidos"] == 1
    with pytest.raises(ValueError, match="leitura"):
        v.finalizar(ind, arquivos, saida, raiz_da_cadeia=h, leitura="grupos")


def test_limiar_de_itens_acima_de_tres_guarda_todos_os_donos(tmp_path):
    """Sem a trava 1..3: com min_itens=5, o 13-grama em quatro itens é buscado e atinge
    os quatro; com min_itens=4 é frase-feita."""
    quatro = [item(b, f"x/{k}", e + " " + FRASE) for k, (b, e) in enumerate(
        [("ugphysics", E1), ("scibench", E2), ("mmlu", E4), ("phybench", E3)])]
    escrever_corpus(tmp_path, {"et": [["see: " + FRASE + " ok"]]})
    rel, rem, _ = rodar(indice(quatro, min_itens=5), tmp_path, tmp_path / "s5", ["et"])
    assert resumo(rem) == [("et", "part-00000.parquet", 0, "13grama",
                            ["mmlu", "phybench", "scibench", "ugphysics"])]
    assert rel["total"]["itens_atingidos"] == 4
    assert rel["parametros"]["min_itens_frase_feita"] == 5
    _, rem, _ = rodar(indice(quatro, min_itens=4), tmp_path, tmp_path / "s4", ["et"])
    assert rem == []
    with pytest.raises(ValueError, match="min_itens"):
        indice(quatro, min_itens=0)


def test_frase_feita_por_documentos_nao_tira(tmp_path):
    """Limiar pequeno no teste: com max_documentos=2, o 13-grama em 3 documentos é
    frase-feita (não tira nenhum); em 2, tira os dois. Conta documentos distintos do
    corpus inteiro, através de arquivos e etapas."""
    trecho = palavras_de(E3, 2, 15)
    ind = indice([item("olympiadbench", "o/1", E3), item("ugphysics", "m/1", E1)],
                 max_documentos=2)
    escrever_corpus(tmp_path, {"a": [["x " + trecho, "nada"], ["y " + trecho]],
                               "b": [[trecho + " z", palavras_de(E1, 0, 13)]]})
    rel, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["a", "b"])
    assert resumo(rem) == [("b", "part-00000.parquet", 1, "13grama", ["ugphysics"])]
    assert rel["gramas"]["frase_feita_por_documentos"] == 1
    escrever_corpus(tmp_path / "dois", {"a": [["x " + trecho, "nada"]],
                                        "b": [[trecho + " z"]]})
    _, rem, _ = rodar(ind, tmp_path / "dois", tmp_path / "s2", ["a", "b"])
    assert [x["linha"] for x in rem] == [0, 0]


def test_13grama_acima_do_teto_num_arquivo(tmp_path):
    """Com max_documentos=5 o teto é 6: o parcial guarda a contagem exata e só 6 linhas.
    Nove documentos num arquivo: frase-feita, nenhum sai. Cinco em dois arquivos (3 + 2):
    saem os cinco. Seis em dois arquivos (3 + 3): frase-feita."""
    trecho = palavras_de(E3, 0, 13)
    ind = indice([item("olympiadbench", "o/1", E3)], max_documentos=5)
    assert ind.busca.teto == 6
    escrever_corpus(tmp_path / "nove", {"et": [[f"doc {k} " + trecho for k in range(9)]]})
    rel, rem, _ = rodar(ind, tmp_path / "nove", tmp_path / "s9", ["et"])
    assert rem == [] and rel["gramas"]["frase_feita_por_documentos"] == 1
    (parcial,) = (tmp_path / "s9" / "parcial").rglob("*.json")
    gramas = json.loads(parcial.read_text(encoding="utf-8"))["gramas"]
    assert [(n, linhas) for _, n, linhas in gramas] == [(9, [0, 1, 2, 3, 4, 5])]
    escrever_corpus(tmp_path / "cinco", {"et": [[trecho] * 3, [trecho] * 2]})
    rel, rem, _ = rodar(ind, tmp_path / "cinco", tmp_path / "s5", ["et"])
    assert [(x["arquivo"], x["linha"]) for x in rem] == [
        ("part-00000.parquet", 0), ("part-00000.parquet", 1), ("part-00000.parquet", 2),
        ("part-00001.parquet", 0), ("part-00001.parquet", 1)]
    assert rel["gramas"]["frase_feita_por_documentos"] == 0
    escrever_corpus(tmp_path / "seis", {"et": [[trecho] * 3, [trecho] * 3]})
    rel, rem, _ = rodar(ind, tmp_path / "seis", tmp_path / "s6", ["et"])
    assert rem == [] and rel["gramas"]["frase_feita_por_documentos"] == 1


def test_gabarito_canonico_com_espacos_e_delimitadores_diferentes(tmp_path):
    ind = indice([item("ugphysics", "m/1", E1, gabaritos=(GAB,))])
    assert ind.busca.padroes == (v.canonicalizar(GAB).encode(),)
    docs = [r"the energy is $$E = \dfrac{1}{2}\,m v^2 + m g h$$ as expected",
            r"\begin{equation*} E_{tot}=\tfrac{1}{2} m\, v^{2}+ m\;g\;h \label{eq:e} \end{equation*}",
            r"inline \( K + U = \frac{1}{2}mv^2+mgh \) too",
            r"\begin{align} a &= \frac{1}{2} m v^{2} \\ b &= m g h \end{align}",   # partido: não
            r"plain text 1/2 m v^2 + m g h without math"]                          # sem $: não
    escrever_corpus(tmp_path, {"et": [docs]})
    _, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["et"])
    assert resumo(rem) == [("et", "part-00000.parquet", i, "gabarito", ["ugphysics"])
                           for i in (0, 1, 2)]


def test_gabarito_com_menos_de_8_fichas_e_ignorado(tmp_path):
    curto, limite = r"v_{0} t + x", r"v_{0} t + xy"
    canon = {v.canonicalizar(curto): 7, v.canonicalizar(limite): 8}
    ind = indice([item("ugphysics", "m/1", E1, gabaritos=(curto,)),
                  item("ugphysics", "m/2", E2, gabaritos=(limite,))],
                 contar_fichas=lambda ts: [canon[t] for t in ts])
    assert ind.busca.padroes == (v.canonicalizar(limite).encode(),)
    porb = ind.estatisticas["gabaritos"]["por_benchmark"]["ugphysics"]
    assert (porb["validos"], porb["abaixo_do_minimo"]) == (1, 1)
    escrever_corpus(tmp_path, {"et": [["$s = v_0 t + x$", "$s = v_0 t + xy$"]]})
    _, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["et"])
    assert [x["linha"] for x in rem] == [1]


def test_gabarito_frequente_tira_mas_e_relatado_a_parte(tmp_path):
    """O gabarito não tem frase-feita na regra: em 3 documentos com limiar 2, os três
    saem do mesmo jeito; o relatório só conta quantos saíram SÓ por gabarito frequente."""
    ind = indice([item("ugphysics", "m/1", E1, gabaritos=(GAB,)),
                  item("scibench", "c/2", E2, gabaritos=(GAB2,))], max_documentos=2)
    docs = [rf"$${GAB}$$", rf"$x = {GAB}$", rf"$${GAB}$$ and " + palavras_de(E1, 0, 13),
            rf"$${GAB2}$$ and $${GAB}$$"]
    escrever_corpus(tmp_path, {"et": [docs]})
    rel, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["et"])
    assert [x["linha"] for x in rem] == [0, 1, 2, 3]
    k = rel["gabaritos"]
    assert k["documentos_por_gabarito"] == {"1": 1, "2-10": 1, "11-100": 0, "101-1000": 0,
                                            ">1000": 0}
    f = k["so_relatado_frequentes"]
    assert (f["limiar_de_documentos"], f["gabaritos_acima_do_limiar"]) == (2, 1)
    # o doc 2 também tem 13-grama e o doc 3 também tem o gabarito raro: ficam de fora
    assert f["documentos_removidos_so_por_eles"] == 2
    assert f["por_benchmark"] == {"ugphysics": 2}


def test_fronteira_numerica_do_gabarito():
    """Forma que começa com dígito ou '.' não casa logo depois de dígito ou '.'; que
    termina em dígito não casa logo antes de dígito. O NUL entre segmentos e o começo
    dos dados não são dígito."""
    ind = indice([item("scibench", "c/1", E2, gabaritos=(GAB_NUM, "123456789", "v=12345678"))])
    assert {p.decode() for p in ind.busca.padroes} == {
        v.canonicalizar(GAB_NUM), "123456789", "v=12345678"}
    docs = [r"$21.5\times10^{-5}$",         # 0: precedido de dígito: não
            r"$1.5\times10^{-52}$",         # 1: outro número: não
            r"$k=1.5\times10^{-5}\,s$",     # 2: sim
            r"$x = 1234567890$",            # 3: seguido de dígito: não
            r"$x = 0.123456789$",           # 4: precedido de '.': não
            r"$-123456789\,m$",             # 5: sim (o sinal não é dígito)
            r"$2v=12345678$",               # 6: sim (começa com letra: a esquerda não conta)
            r"$v=123456789$",               # 7: 'v=12345678' não (seguido de 9); '123456789' sim
            r"$1.5\times10^{-5}$",          # 8: sim (o segmento inteiro)
            r"$x = 3.0$ and $1.5\times10^{-5}$"]   # 9: sim (o NUL separa os segmentos)
    r = v.varrer_textos(docs, ind.busca, vetores=("gabarito",))
    achados = {(d, ind.busca.padroes[g].decode())
               for d, g in zip(r.padroes_doc.tolist(), r.padroes_id.tolist(), strict=True)}
    num = v.canonicalizar(GAB_NUM)
    assert achados == {(2, num), (5, "123456789"), (6, "v=12345678"), (7, "123456789"),
                       (8, num), (9, num)}


def test_diagnostico_dos_gabaritos_numericos(tmp_path):
    for forma, numerica in [(GAB_NUM, True), ("-3.2e-7", True), ("123456789", True),
                            (r"3\times10^8", True), (r"6.02\times10^{23}", True), (".5", True),
                            (GAB, False), ("x=123456789", False), (r"1.5\times10^{-5}\,s", False)]:
        assert bool(v._NUMERICO.fullmatch(v.canonicalizar(forma))) is numerica, forma
    ind = indice([item("scibench", "c/1", E2, gabaritos=(GAB_NUM,)),
                  item("ugphysics", "m/1", E1, gabaritos=(GAB,))])
    assert ind.estatisticas["gabaritos"]["formas_validas_numericas"] == 1
    assert ind.estatisticas["gabaritos"]["por_benchmark"]["scibench"][
        "formas_validas_numericas"] == 1
    docs = [r"$k=1.5\times10^{-5}\,s$",                            # só pelo numérico
            rf"$${GAB}$$",                                          # só pelo outro
            rf"$1.5\times10^{{-5}}$ and $${GAB}$$",                  # pelos dois
            palavras_de(E1, 0, 13) + r" $1.5\times10^{-5}$"]        # também por 13-grama
    escrever_corpus(tmp_path, {"et": [docs]})
    rel, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["et"])
    assert [x["linha"] for x in rem] == [0, 1, 2, 3]
    n = rel["gabaritos"]["so_relatado_numericos"]
    assert (n["documentos_removidos_so_por_eles"], n["por_benchmark"]) == (1, {"scibench": 1})
    assert n["gabaritos_numericos_presentes"] == 1


def test_diagnostico_dos_documentos_que_so_a_fronteira_poupou(tmp_path):
    """A leitura literal (substring pura) removeria a mais SÓ quem tem o gabarito apenas
    dentro de outro número; quem sai por outro motivo, ou pelo mesmo gabarito noutra
    posição, não conta. As remoções não mudam: é só relatado."""
    ind = indice([item("scibench", "c/1", E2, gabaritos=(GAB_NUM,)),
                  item("ugphysics", "m/1", E1, gabaritos=(GAB,))])
    docs = [r"$21.5\times10^{-5}$",                                  # 0: só a fronteira
            r"$1.5\times10^{-52}$ e $x=21.5\times10^{-5}$",          # 1: só a fronteira
            r"$21.5\times10^{-5}$ e $k=1.5\times10^{-5}\,s$",        # 2: sai pelo mesmo
            rf"$21.5\times10^{{-5}}$ e $${GAB}$$",                   # 3: sai por outro
            "$x+y$",                                                 # 4: nada
            palavras_de(E1, 0, 13) + r" $21.5\times10^{-5}$"]        # 5: sai por 13-grama
    escrever_corpus(tmp_path, {"et": [docs]})
    rel, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["et"])
    assert [x["linha"] for x in rem] == [2, 3, 5]
    f = rel["gabaritos"]["so_relatado_fronteira"]
    assert f["documentos_que_so_a_fronteira_poupou"] == 2
    assert f["por_benchmark"] == {"scibench": 2}
    assert f["gabaritos_com_ocorrencia_poupada"] == 1
    # Sem nenhum caso de fronteira, o diagnóstico é zero, e não some do relatório.
    escrever_corpus(tmp_path / "b", {"et": [["$x+y$", rf"$${GAB}$$"]]})
    rel2, _, _ = rodar(ind, tmp_path / "b", tmp_path / "s2", ["et"])
    f2 = rel2["gabaritos"]["so_relatado_fronteira"]
    assert (f2["documentos_que_so_a_fronteira_poupou"], f2["por_benchmark"],
            f2["gabaritos_com_ocorrencia_poupada"]) == (0, {}, 0)


def _tem_contador_real() -> bool:
    if not v.TOKENIZER.exists():
        return False
    if importlib.util.find_spec("tokenizers") is not None:
        return True
    return v.PYTHON_TREINO.exists()


@pytest.mark.skipif(not _tem_contador_real(),
                    reason="sem tokenizer.json, ou sem `tokenizers` e sem a .venv-treino")
def test_tokenizer_real_do_qwen3(tmp_path):
    """No tokenizer do Qwen3 cada dígito é uma ficha: 7 dígitos ficam fora, 10 entram."""
    c = v.ContadorDeFichasQwen3()
    assert c([]) == []
    assert c(["1234567890", "1234567", r"\frac{1}{2}mv^2"]) == [10, 7, 10]
    ind = v.construir_indice([item("scibench", "c/1", E2, gabaritos=("1234567890", "1234567"))],
                             contar_fichas=c)
    assert ind.busca.padroes == (b"1234567890",)
    escrever_corpus(tmp_path, {"et": [["$x = 1234567890$", "$y = 1234567$"]]})
    _, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["et"])
    assert [x["linha"] for x in rem] == [0]
    assert len(c.sha256_tokenizer()) == 64


def test_contagem_por_benchmark_e_itens_atingidos(tmp_path):
    itens = [item("ugphysics", "m/1", E1, S1, gabaritos=(GAB,)),
             item("scibench", "c/2", E2, gabaritos=(GAB2,)),
             item("mmlu", "test/9", E4),
             item("ifeval", "77", E3)]
    ind = indice(itens)
    docs = [palavras_de(E1, 0, 13),                                    # ug, 13-grama
            r"$$\frac{1}{2}mv^2+mgh$$",                                # ug, gabarito
            palavras_de(S1, 2, 15) + r" and $" + GAB + "$",            # ug, ambos
            palavras_de(E4, 4, 17) + r" with $" + GAB2 + "$",          # mmlu + sci
            "nothing"]
    h = escrever_corpus(tmp_path, {"et": [docs]})
    rel, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["et"])
    assert resumo(rem) == [
        ("et", "part-00000.parquet", 0, "13grama", ["ugphysics"]),
        ("et", "part-00000.parquet", 1, "gabarito", ["ugphysics"]),
        ("et", "part-00000.parquet", 2, "ambos", ["ugphysics"]),
        ("et", "part-00000.parquet", 3, "ambos", ["mmlu", "scibench"]),
    ]
    pb = rel["por_benchmark"]
    assert pb["ugphysics"] == {"documentos_removidos": 3,
                               "por_vetor": {"13grama": 2, "gabarito": 2},
                               "itens_atingidos": 1, "itens": 1}
    assert pb["scibench"]["por_vetor"] == {"13grama": 0, "gabarito": 1}
    assert pb["mmlu"]["por_vetor"] == {"13grama": 1, "gabarito": 0}
    assert pb["ifeval"]["documentos_removidos"] == 0
    assert rel["total"]["documentos_removidos"] == 4
    assert rel["por_etapa"]["et"]["documentos_removidos"] == {"13grama": 1, "gabarito": 1,
                                                              "ambos": 2, "total": 4}
    lacrado = json.loads((tmp_path / "s" / "itens_atingidos.json").read_text(encoding="utf-8"))
    assert lacrado == {"ifeval": [], "mmlu": ["test/9"], "scibench": ["c/2"],
                       "ugphysics": ["m/1"]}
    assert rel["sha256_itens_atingidos"] == v.sha256_de(tmp_path / "s" / "itens_atingidos.json")
    assert rel["sha256_remocoes"] == v.sha256_de(tmp_path / "s" / "remocoes.parquet")
    assert rel["raiz_da_cadeia"] == h and len(h) == 64
    assert rel["vetor_semantico"] == "nao medido aqui; relatado a parte (DOC-12 §3.7.9 B)"
    # sem subitens, as duas leituras coincidem
    assert rel["leituras"]["problemas"] == rel["leituras"]["itens"]


def test_schema_de_remocoes_e_a_interface(tmp_path):
    ind = indice([item("ugphysics", "m/1", E1)])
    escrever_corpus(tmp_path, {"et": [["nada", palavras_de(E1, 1, 14)]]})
    rodar(ind, tmp_path, tmp_path / "s", ["et"])
    esquema = pq.read_schema(tmp_path / "s" / "remocoes.parquet")
    assert esquema.names == ["etapa", "arquivo", "linha", "vetor", "benchmarks"]
    assert [esquema.field(c).type for c in ("etapa", "arquivo", "linha", "vetor")] == [
        pa.string(), pa.string(), pa.int64(), pa.string()]
    lista = esquema.field("benchmarks").type   # o filho chama `element` no Parquet
    assert pa.types.is_list(lista) and lista.value_type == pa.string()


def test_documento_nulo_conta_como_vazio_e_arquivos_nao_parquet_ficam_fora(tmp_path):
    ind = indice([item("ugphysics", "m/1", E1)])
    escrever_corpus(tmp_path, {"et": [[None, palavras_de(E1, 0, 13), ""]]})
    rel, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["et"])
    assert [x["linha"] for x in rem] == [1]
    assert rel["por_etapa"]["et"]["arquivos"] == 1          # o _progresso.json não conta
    assert rel["por_etapa"]["et"]["documentos_lidos"] == 3


# ══════════════════════════════════════════════════════════════════════════════
# 3. Busca de gabaritos e segmentos
# ══════════════════════════════════════════════════════════════════════════════


def _busca_so_de_padroes(padroes: list[bytes]) -> v.IndiceBusca:
    padroes = sorted(set(padroes))
    return v.IndiceBusca(n=13, teto=1001, vocab={}, tabela=np.zeros(1, np.uint64),
                         coef=np.ones(13, np.uint64), hashes=np.zeros(0, np.uint64),
                         gramas=np.zeros((0, 13), np.int32), padroes=tuple(padroes),
                         baldes=v._baldes(padroes))


_DIG = set(b"0123456789")
_DIG_PONTO = _DIG | {ord(".")}


def _ingenua(dados: bytes, padroes) -> set[tuple[int, int]]:
    """Todas as ocorrências por `bytes.find`, com a fronteira numérica escrita à parte."""
    esperado = set()
    for j, p in enumerate(padroes):
        i = dados.find(p)
        while i >= 0:
            f = i + len(p)
            antes = i > 0 and p[0] in _DIG_PONTO and dados[i - 1] in _DIG_PONTO
            depois = f < len(dados) and p[-1] in _DIG and dados[f] in _DIG
            if not (antes or depois):
                esperado.add((i, j))
            i = dados.find(p, i + 1)
    return esperado


@pytest.mark.parametrize(("semente", "alfabeto"), [(5, "ab\\{}^_"), (6, "ab\\{}^_"),
                                                   (7, "ab\\{}^_"), (8, "0123456789.ab\\{}^"),
                                                   (9, "0123.5^{}")])
def test_busca_de_padroes_e_exata_contra_a_ingenua(semente, alfabeto):
    rng = random.Random(semente)
    padroes = [("".join(rng.choice(alfabeto) for _ in range(rng.randint(1, 90)))).encode()
               for _ in range(300)]
    padroes += ["αβ\\frac{μ}{2}".encode(), "物理=mc^2".encode(), b"1.5", b"25", b".5^{2}"]
    busca = _busca_so_de_padroes(padroes)
    assert {b.w for b in busca.baldes} >= {1, 2, 4, 8, 16, 32, 64}
    for _ in range(20):
        dados = "\x00".join("".join(rng.choice(alfabeto) for _ in range(rng.randint(0, 3000)))
                            for _ in range(rng.randint(1, 4))).encode()
        dados += "x αβ\\frac{μ}{2} 物理=mc^2 1.5 21.5 1.52 x1.5 0.25 251 .5^{2}".encode()
        pos, pid = v._buscar_padroes(dados, busca)
        achado = set(zip(pos.tolist(), pid.tolist(), strict=True))
        assert achado == _ingenua(dados, busca.padroes)


def test_varios_blocos_de_gabarito_no_mesmo_lote(monkeypatch):
    """`LIMITE_DOS_DADOS` só fatia a busca: com blocos de 24 bytes, o mesmo lote vira
    quatro buscas e os documentos atingidos são os mesmos, com os índices certos."""
    ind = indice([item("ugphysics", "m/1", E1, gabaritos=(GAB,))])
    docs = [rf"$${GAB}$$", "$x+y$", "nada", rf"\({GAB}\) e $z$", "$" + "w + " * 40 + "w$",
            rf"$${GAB}$$"]
    padrao = v.varrer_textos(docs, ind.busca, vetores=("gabarito",))
    blocos = []
    original = v._buscar_padroes

    def contar(dados, busca, *a, **k):
        blocos.append(len(dados))
        return original(dados, busca, *a, **k)

    monkeypatch.setattr(v, "_buscar_padroes", contar)
    monkeypatch.setattr(v, "LIMITE_DOS_DADOS", 24)
    pequeno = v.varrer_textos(docs, ind.busca, vetores=("gabarito",))
    assert len(blocos) == 4
    assert padrao.padroes_doc.tolist() == pequeno.padroes_doc.tolist() == [0, 3, 5]


def test_segmentos_matematicos():
    t = (r"cost \$5 and \$6; inline $a+b$ and \(c+d\) then $$e+f$$ and \[g+h\] "
         r"and \begin{equation*}i+j\label{x}\end{equation*} and \begin{align}k&=l\\[2pt]"
         r"m&=n\end{align} and \begin{math}o+p\end{math} % comentário $q+r$")
    segs = v.segmentos_matematicos(t)
    assert sorted(s.strip() for s in segs) == sorted(
        ["a+b", "c+d", "e+f", "g+h", r"i+j\label{x}", r"k&=l\\[2pt]m&=n", "o+p", "q+r"])
    assert v.segmentos_matematicos("texto sem matemática alguma") == []
    assert v.segmentos_matematicos(r"quebra \\[1em] sem display") == []


def test_segmentos_longos_sao_contados_e_cronometrados(tmp_path, monkeypatch):
    """Um segmento de ~120 mil caracteres é canonicalizado inteiro (o gabarito no fim
    conta) e entra na contagem de segmentos longos do parcial e do relatório."""
    ind = indice([item("ugphysics", "m/1", E1, gabaritos=(GAB,))])
    longo = "a + b " * 20_000 + GAB
    docs = ["$" + longo + "$", "$x$ and $$y + z$$", "nada"]
    escrever_corpus(tmp_path, {"et": [docs]})
    t0 = time.perf_counter()
    rel, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["et"])
    assert time.perf_counter() - t0 < 30
    assert [x["linha"] for x in rem] == [0]
    s = rel["segmentos_longos"]
    assert (s["limiar_de_caracteres"], s["quantos"]) == (100_000, 1)
    assert s["maior_segmento_caracteres"] == len(longo)
    assert s["por_etapa"]["et"]["quantos"] == 1 and s["segundos_canonizando"] >= 0
    assert rel["por_etapa"]["et"]["segmentos_longos"] == 1
    (parcial,) = (tmp_path / "s" / "parcial").rglob("*.json")
    d = json.loads(parcial.read_text(encoding="utf-8"))
    assert (d["segmentos_longos"], d["maior_segmento"]) == (1, len(longo))
    assert d["segundos"]["segmentos_longos"] >= 0
    monkeypatch.setattr(v, "SEGMENTO_LONGO", 3)      # o limiar é lido na hora da busca
    r = v.varrer_textos(docs, ind.busca, vetores=("gabarito",))
    assert (r.segmentos, r.segmentos_longos, r.maior_segmento) == (3, 2, len(longo))


# ══════════════════════════════════════════════════════════════════════════════
# 4. Itens: todo o G2, um por (benchmark, id)
# ══════════════════════════════════════════════════════════════════════════════


CODIGO = {"humaneval": ("write a python function that returns the sum of the squares of the "
                        "first n positive integers for a given integer n"),
          "mbpp": ("write a function to find the longest common prefix shared by every string "
                   "in a given list of lowercase strings")}


def _carregadores(exemplos_ids=("m/1",)) -> v.Carregadores:
    ug = {"m/1": (E1, S1, (GAB,)), "m/2": (E2, "", (GAB2,)), "m/3": (E3, "", ())}
    # m/2 em TRÊS partições (na partição real, teste e reserva são disjuntos; aqui não,
    # de propósito: o item tem de continuar sendo um só)
    particao = {"o_que_e": "sintética", "semente": 1,
                "ugphysics": {"itens": 3, "dev": ["m/1"], "teste": ["m/2", "m/3"],
                              "reserva": ["m/2"], "teste_g2_2": ["m/2"], "grupo": {"m/1": 0}},
                "olympiadbench": {"itens": 1, "grupo": {}}}
    # três subitens de um problema, como o adaptador do script os entrega
    olympiad = [SimpleNamespace(bench="olympiadbench", id=f"o/{k}", enunciado=CTX + "\n\n" + q,
                                solucao=s, solucoes=ss, gabaritos=(), extra={},
                                problema="teste/0")
                for k, (q, s, ss) in enumerate([(Q1, SA, (SA, SB)), (Q2, S2, (S2,)),
                                                (Q3, None, ())], 1)]

    def fisica(bench, conjunto):
        if bench == "ugphysics":
            return [SimpleNamespace(bench=bench, id=i, enunciado=ug[i][0], solucao=ug[i][1],
                                    gabaritos=ug[i][2], extra={})
                    for i in particao["ugphysics"][conjunto]]
        if bench == "scibench" and conjunto == "dev":
            return [SimpleNamespace(bench=bench, id="class/1", enunciado=E4, solucao=FRASE,
                                    gabaritos=("1.5e-05",),
                                    extra={"resposta_exibida": "1.5 \\times 10^{-5}"})]
        if bench == "olympiadbench" and conjunto == "teste":
            return olympiad
        return []

    return v.Carregadores(
        fisica=fisica, particao=lambda: particao,
        exemplos=lambda: {"exemplos": {"ugphysics": {"ids": list(exemplos_ids)},
                                       "scibench": {"ids": ["class/1"]}}},
        mmlu=lambda split: [{"id": f"{split}/0", "question": "Q?", "subject": "x",
                             "choices": ["um", "dois", "três", "quatro"], "answer": 1}],
        ifeval=lambda: [{"key": 1000, "prompt": E3}],
        evalplus=lambda c: [{"task_id": f"{c}/0", "prompt": CODIGO[c],
                             "canonical_solution": S1}],
        mbpp_dev=lambda: [{"task_id": "MbppDev/7",
                           "prompt": f'"""\n{MBPP_DEV_TEXTO}\nassert contar("Ola") == 2\n"""\n',
                           "canonical_solution": CODIGO_DEV}],
        ifeval_dev=lambda: [{"key": 1000, "prompt": E5}],
        envelope_ifeval=lambda: ENVELOPE)


def test_itens_repetidos_entre_particoes_contam_uma_vez(tmp_path):
    itens = v.montar_itens(_carregadores())
    chaves = [(it.bench, it.id) for it in itens]
    assert len(chaves) == len(set(chaves))
    por = {(it.bench, it.id): it for it in itens}
    assert por[("ugphysics", "m/2")].particoes == ("teste", "reserva", "teste_g2_2")
    assert por[("ugphysics", "m/1")].particoes == ("dev", "exemplos")
    assert por[("scibench", "class/1")].gabaritos == ("1.5e-05", "1.5 \\times 10^{-5}")
    assert por[("mmlu", "dev/0")].enunciados == ("Q?\nA. um\nB. dois\nC. três\nD. quatro\n",)
    assert por[("mmlu", "dev/0")].gabaritos == ()
    assert por[("humaneval_plus", "humaneval/0")].solucoes == (S1,)
    assert por[("ifeval", "1000")].enunciados == (E3,)
    # o mesmo item em três partições NÃO vira frase-feita de si mesmo
    ind = indice(itens)
    escrever_corpus(tmp_path, {"et": [[palavras_de(E2, 0, 13), palavras_de(CODIGO["mbpp"], 1, 14)]]})
    rel, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["et"])
    assert resumo(rem) == [("et", "part-00000.parquet", 0, "13grama", ["ugphysics"]),
                           ("et", "part-00000.parquet", 1, "13grama", ["mbpp_plus"])]
    ug = rel["itens"]["por_benchmark"]["ugphysics"]
    assert ug["itens"] == 3
    assert ug["por_particao"] == {"dev": 1, "exemplos": 1, "reserva": 1, "teste": 2,
                                  "teste_g2_2": 1}
    assert rel["por_benchmark"]["ugphysics"]["itens_atingidos"] == 1


def test_montar_itens_cobre_todo_o_g2(tmp_path):
    """MMLU dev, validation e test; IFEval teste, dev (chave prefixada) e o envelope
    inteiro; o MBPP fora do MBPP+ (dev); TODAS as soluções do OlympiadBench e o seu
    problema. Cada um deles tira documento."""
    itens = v.montar_itens(_carregadores())
    por = {(it.bench, it.id): it for it in itens}
    assert {i for (b, i) in por if b == "mmlu"} == {"dev/0", "validation/0", "test/0"}
    assert por[("mmlu", "validation/0")].particoes == ("validation",)
    assert por[("ifeval", "1000")].particoes == ("teste",)
    assert (por[("ifeval", "dev/1000")].particoes, por[("ifeval", "dev/1000")].enunciados) == (
        ("dev",), (E5,))
    envelope = por[("ifeval", "envelope")]
    assert (envelope.particoes, envelope.enunciados) == (("exemplos",), (ENVELOPE,))
    mbpp = por[("mbpp", "MbppDev/7")]
    assert (mbpp.particoes, mbpp.solucoes) == (("dev",), (CODIGO_DEV,))
    assert por[("olympiadbench", "o/1")].solucoes == (SA, SB)
    assert por[("olympiadbench", "o/2")].solucoes == (S2,)
    assert {por[("olympiadbench", f"o/{k}")].problema for k in (1, 2, 3)} == {"teste/0"}
    assert por[("ugphysics", "m/1")].problema == ""

    ind = indice(itens)
    pb = ind.estatisticas["itens"]["por_benchmark"]
    assert pb["mmlu"]["por_particao"] == {"dev": 1, "test": 1, "validation": 1}
    assert pb["ifeval"]["por_particao"] == {"dev": 1, "exemplos": 1, "teste": 1}
    assert pb["mbpp"] == {"itens": 1, "problemas": 1, "por_particao": {"dev": 1},
                          "solucoes": 1, "com_solucao": 1, "com_gabarito": 0}
    assert (pb["olympiadbench"]["itens"], pb["olympiadbench"]["problemas"],
            pb["olympiadbench"]["solucoes"]) == (3, 1, 3)

    docs = ["see " + palavras_de(DEMO_A, 2, 15),                 # a demonstração do envelope
            palavras_de(E5, 3, 16) + " ok",                       # o dev do IFEval
            palavras_de(MBPP_DEV_TEXTO, 0, 13),                   # o MBPP-dev
            "it is known that " + palavras_de(SB, 0, 13),         # a 2ª solução do Olympiad
            "problem three " + CTX + " part a",                   # o contexto: um problema
            "nada"]
    escrever_corpus(tmp_path, {"et": [docs]})
    _, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["et"])
    assert resumo(rem) == [("et", "part-00000.parquet", 0, "13grama", ["ifeval"]),
                           ("et", "part-00000.parquet", 1, "13grama", ["ifeval"]),
                           ("et", "part-00000.parquet", 2, "13grama", ["mbpp"]),
                           ("et", "part-00000.parquet", 3, "13grama", ["olympiadbench"]),
                           ("et", "part-00000.parquet", 4, "13grama", ["olympiadbench"])]


def test_rotulos_de_problema_divergentes_se_unem():
    """O mesmo item com dois rótulos (não deveria acontecer) une os dois problemas: o
    lado conservador — menos problemas, menos frase-feita, mais remoção."""
    def ob(id_, texto, problema):
        return SimpleNamespace(bench="olympiadbench", id=id_, enunciado=texto, solucao="",
                               gabaritos=(), extra={}, problema=problema)

    def fisica(bench, conjunto):
        if bench != "olympiadbench":
            return []
        if conjunto == "dev":
            return [ob("o/1", E1, "dev/0"), ob("o/3", E3, "dev/0")]
        return [ob("o/1", E1, "teste/5"), ob("o/2", E2, "teste/5"), ob("o/4", E4, "teste/9")]

    car = v.Carregadores(fisica=fisica, particao=lambda: {"ugphysics": {}}, exemplos=dict)
    por = {it.id: it.problema for it in v.montar_itens(car)}
    assert por["o/1"] == por["o/2"] == por["o/3"] != por["o/4"]


def test_exemplo_fora_dos_itens_e_recusado():
    with pytest.raises(ValueError, match="exemplo few-shot"):
        v.montar_itens(_carregadores(exemplos_ids=("m/99",)))


def test_conjuntos_do_ugphysics_pelo_tipo():
    assert v.conjuntos_do_ugphysics({"ugphysics": {"itens": 1, "dev": [], "teste": ["a"],
                                                   "grupo": {}, "teste_g2_2": []}}) == (
        "dev", "teste", "teste_g2_2")


# ══════════════════════════════════════════════════════════════════════════════
# 5. A passada: retomada, paralelo, lotes, cadeia, interface
# ══════════════════════════════════════════════════════════════════════════════


def _corpus_medio(raiz: Path, linhas_por_grupo: int | None = None) -> v.Indice:
    itens = [item("ugphysics", "m/1", E1, S1, gabaritos=(GAB,)),
             item("scibench", "c/2", E2, gabaritos=(GAB2,)), item("mmlu", "test/9", E4)]
    rng = random.Random(3)
    arquivos = []
    for _ in range(3):
        docs = []
        for _ in range(40):
            d = texto_aleatorio(rng, 30)
            if rng.random() < 0.3:
                d += " " + palavras_de(rng.choice([E1, S1, E2, E4]), 0, 14)
            if rng.random() < 0.2:
                d += rf" $${rng.choice([GAB, GAB2])}$$"
            docs.append(d)
        arquivos.append(docs)
    escrever_corpus(raiz, {"a": arquivos[:2], "b": arquivos[2:]},
                    linhas_por_grupo=linhas_por_grupo)
    return indice(itens)


def test_retomada_reaproveita_parciais(tmp_path):
    ind = _corpus_medio(tmp_path)
    saida = tmp_path / "s"
    arquivos, h = v.listar_arquivos(["a", "b"], raiz=tmp_path)
    p1 = v.varrer(ind.busca, arquivos, saida, trabalhadores=1, limite_arquivos=2)
    assert (p1["processados_agora"], p1["faltam"]) == (2, 1)
    with pytest.raises(v.ParciaisIncompletos):
        v.finalizar(ind, arquivos, saida, raiz_da_cadeia=h)
    parciais = sorted((saida / "parcial").rglob("*.json"))
    antes = {p: p.stat().st_mtime_ns for p in parciais}
    p2 = v.varrer(ind.busca, arquivos, saida, trabalhadores=1)
    assert (p2["ja_feitos"], p2["processados_agora"], p2["faltam"]) == (2, 1, 0)
    assert all(p.stat().st_mtime_ns == t for p, t in antes.items())
    assert v.varrer(ind.busca, arquivos, saida)["processados_agora"] == 0
    rel1 = v.finalizar(ind, arquivos, saida, raiz_da_cadeia=h)

    # o parquet mudou: só ele é refeito (o manifesto acompanha a mudança, e a raiz é
    # regerada — sem isso, a cadeia quebrada é recusada antes da passada)
    alvo = arquivos[0]
    tab = pq.read_table(alvo.caminho)
    pq.write_table(tab.slice(0, 10), alvo.caminho)
    escrito = json.loads((alvo.caminho.parent / "_manifesto_etapa.json").read_text())
    from phifm.core.schema.reprodutibilidade import hash_arquivo
    escrito["checksum_index"][alvo.arquivo] = hash_arquivo(alvo.caminho)
    (alvo.caminho.parent / "_manifesto_etapa.json").write_text(json.dumps(escrito))
    with pytest.raises(v.CadeiaQuebrada, match="mudou depois da raiz"):
        v.listar_arquivos(["a", "b"], raiz=tmp_path)
    h_novo = escrever_raiz(tmp_path, ["a", "b"])
    arquivos, h = v.listar_arquivos(["a", "b"], raiz=tmp_path)
    assert h == h_novo != rel1["raiz_da_cadeia"]
    p3 = v.varrer(ind.busca, arquivos, saida, trabalhadores=1)
    assert (p3["ja_feitos"], p3["processados_agora"]) == (2, 1)
    rel2 = v.finalizar(ind, arquivos, saida, raiz_da_cadeia=h)
    assert rel2["por_etapa"]["a"]["documentos_lidos"] == rel1["por_etapa"]["a"][
        "documentos_lidos"] - 30

    # outro índice (outros itens): nenhum parcial vale
    outro = indice([item("ugphysics", "m/1", E1)])
    assert v.varrer(outro.busca, arquivos, saida, trabalhadores=1)["processados_agora"] == 3


COMPARAVEIS = ("por_etapa", "por_benchmark", "gramas", "gabaritos", "total", "itens",
               "leituras", "leitura_da_frase_feita", "lacre", "parametros")


def test_paralelo_igual_a_serial(tmp_path):
    ind = _corpus_medio(tmp_path)
    r1, rem1, _ = rodar(ind, tmp_path, tmp_path / "serial", ["a", "b"], trabalhadores=1)
    r2, rem2, _ = rodar(ind, tmp_path, tmp_path / "paralelo", ["a", "b"], trabalhadores=2)
    assert rem1 == rem2 and rem1
    assert r1["sha256_remocoes"] == r2["sha256_remocoes"]
    assert r1["sha256_itens_atingidos"] == r2["sha256_itens_atingidos"]
    for chave in COMPARAVEIS:
        assert r1[chave] == r2[chave], chave
    assert parciais_sem_tempos(tmp_path / "serial") == parciais_sem_tempos(tmp_path / "paralelo")


def test_lotes_leituras_e_blocos_pequenos_dao_o_mesmo_resultado(tmp_path, monkeypatch):
    """`ALVO_DO_LOTE`, `LINHAS_POR_LEITURA` e `LIMITE_DOS_DADOS` só fatiam o trabalho: com
    grupos de 3 linhas no parquet, leituras de 2 linhas, lotes de ~2 mil caracteres e
    blocos de gabarito de 64 bytes, as remoções, o relatório e os parciais são os da
    rodada padrão."""
    ind = _corpus_medio(tmp_path, linhas_por_grupo=3)
    grupos = pq.ParquetFile(v.listar_arquivos(["a"], raiz=tmp_path)[0][0].caminho)
    assert grupos.metadata.num_row_groups == 14
    r1, rem1, _ = rodar(ind, tmp_path, tmp_path / "padrao", ["a", "b"])

    chamadas: Counter = Counter()
    lote_original, busca_original = v.varrer_textos, v._buscar_padroes

    def lote(*a, **k):
        chamadas["lotes"] += 1
        return lote_original(*a, **k)

    def busca(*a, **k):
        chamadas["blocos"] += 1
        return busca_original(*a, **k)

    monkeypatch.setattr(v, "varrer_textos", lote)
    monkeypatch.setattr(v, "_buscar_padroes", busca)
    monkeypatch.setattr(v, "ALVO_DO_LOTE", 2000)
    monkeypatch.setattr(v, "LINHAS_POR_LEITURA", 2)
    monkeypatch.setattr(v, "LIMITE_DOS_DADOS", 64)
    r2, rem2, _ = rodar(ind, tmp_path, tmp_path / "pequeno", ["a", "b"])
    assert chamadas["lotes"] > 3 * 3 and chamadas["blocos"] > chamadas["lotes"]
    assert rem1 == rem2 and rem1
    for chave in COMPARAVEIS:
        assert r1[chave] == r2[chave], chave
    assert parciais_sem_tempos(tmp_path / "padrao") == parciais_sem_tempos(tmp_path / "pequeno")


def test_blake3_diferente_do_manifesto_e_recusado(tmp_path):
    ind = indice([item("ugphysics", "m/1", E1)])
    escrever_corpus(tmp_path, {"et": [["algum texto"]]}, blake3_errado=True)
    arquivos, _ = v.listar_arquivos(["et"], raiz=tmp_path)
    with pytest.raises(v.CadeiaQuebrada):
        v.varrer(ind.busca, arquivos, tmp_path / "s", trabalhadores=1)


def test_etapa_fora_do_manifesto_e_recusada(tmp_path):
    escrever_corpus(tmp_path, {"et": [["x"]]})
    with pytest.raises(ValueError, match="MANIFESTO-RAIZ"):
        v.listar_arquivos(["outra"], raiz=tmp_path)


def test_cadeia_conferida_antes_da_passada(tmp_path):
    """Como o consumidor (`phifm.training.cpt.dados.ler_cadeia`) confere: o `hash_raiz` é
    derivável da lista de etapas, e o manifesto de cada etapa pedida tem o BLAKE3 que a
    raiz registra. Senão, `CadeiaQuebrada` antes de ler qualquer parquet."""
    from phifm.core.schema.manifest import canonical_hash

    h = escrever_corpus(tmp_path, {"a": [["x"]], "b": [["y"]]})
    arquivos, h2 = v.listar_arquivos(["a", "b"], raiz=tmp_path)
    assert h2 == h and [a.etapa for a in arquivos] == ["a", "b"]
    raiz_json = tmp_path / "data/processed/MANIFESTO-RAIZ.json"
    man = tmp_path / "data/processed/a/_manifesto_etapa.json"
    original = man.read_bytes()

    # 1. o manifesto da etapa reescrito depois da raiz (uma refiltragem sem regerar a raiz)
    d = json.loads(original)
    d["checksum_index"]["part-00000.parquet"] = "1" * 64
    man.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(v.CadeiaQuebrada, match="mudou depois da raiz"):
        v.listar_arquivos(["a", "b"], raiz=tmp_path)
    assert len(v.listar_arquivos(["b"], raiz=tmp_path)[0]) == 1   # só as pedidas
    man.write_bytes(original)
    v.listar_arquivos(["a", "b"], raiz=tmp_path)

    # 2. a raiz editada à mão: o hash_raiz não é derivável da lista
    r = json.loads(raiz_json.read_text(encoding="utf-8"))
    r["etapas"][0]["hash_manifesto"] = "0" * 64
    raiz_json.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(v.CadeiaQuebrada, match="editada"):
        v.listar_arquivos(["a", "b"], raiz=tmp_path)
    # 3. e com o hash_raiz recalculado, o manifesto não é o registrado
    r["hash_raiz"] = canonical_hash(r["etapas"])
    raiz_json.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(v.CadeiaQuebrada, match="mudou depois da raiz"):
        v.listar_arquivos(["a"], raiz=tmp_path)

    # 4. o manifesto da etapa sumiu; a raiz não é um MANIFESTO-RAIZ
    escrever_corpus(tmp_path / "c", {"a": [["x"]]})
    (tmp_path / "c/data/processed/a/_manifesto_etapa.json").unlink()
    with pytest.raises(v.CadeiaQuebrada, match="não existe"):
        v.listar_arquivos(["a"], raiz=tmp_path / "c")
    (tmp_path / "c/data/processed/MANIFESTO-RAIZ.json").write_text('{"etapas": 3}',
                                                                  encoding="utf-8")
    with pytest.raises(v.CadeiaQuebrada, match="não é um MANIFESTO-RAIZ"):
        v.listar_arquivos(["a"], raiz=tmp_path / "c")


def test_interface_com_o_consumidor_do_cpt(tmp_path):
    """`relatorio.json` tem `parametros.etapas`, `por_etapa[e].arquivos`,
    `sha256_remocoes` e `raiz_da_cadeia`; o consumidor do CPT aceita a saída e a cadeia."""
    dados = pytest.importorskip("phifm.training.cpt.dados")
    if not hasattr(dados, "carregar_remocoes") or not hasattr(dados, "ler_cadeia"):
        pytest.skip("o consumidor do CPT não tem carregar_remocoes/ler_cadeia")
    ind = _corpus_medio(tmp_path)
    rel, rem, _ = rodar(ind, tmp_path, tmp_path / "s", ["a", "b"])
    assert rel["parametros"]["etapas"] == ["a", "b"]
    assert {e: x["arquivos"] for e, x in rel["por_etapa"].items()} == {"a": 2, "b": 1}
    r = dados.carregar_remocoes(tmp_path / "s")
    assert r.arquivos_varridos == {"a": 2, "b": 1}
    assert (r.total, r.raiz_da_cadeia, r.sha256_remocoes) == (
        len(rem), rel["raiz_da_cadeia"], rel["sha256_remocoes"])
    hash_raiz, etapas = dados.ler_cadeia(tmp_path / "data/processed/MANIFESTO-RAIZ.json",
                                         ["a", "b"], tmp_path)
    assert hash_raiz == rel["raiz_da_cadeia"]
    assert [(e.etapa, x.arquivo) for e in etapas for x in e.arquivos] == [
        (a.etapa, a.arquivo) for a in v.listar_arquivos(["a", "b"], raiz=tmp_path)[0]]


# ══════════════════════════════════════════════════════════════════════════════
# 6. O lacre
# ══════════════════════════════════════════════════════════════════════════════


def _trechos(texto: str, k: int = 20) -> set[str]:
    return {texto[i:i + k] for i in range(len(texto) - k + 1)}


def test_nenhuma_saida_tem_trecho_de_texto_de_item(tmp_path, capsys):
    ind = _corpus_medio(tmp_path)
    rodar(ind, tmp_path, tmp_path / "s", ["a", "b"])
    trechos = set()
    for it in ind.itens:
        for t in (*it.enunciados, *it.solucoes, *it.gabaritos):
            assert len(t) >= 20
            trechos |= _trechos(t)
            trechos |= _trechos(v.canonicalizar(t)) if t in it.gabaritos else set()
    arquivos_de_saida = [p for p in (tmp_path / "s").rglob("*") if p.is_file()]
    assert {p.name for p in arquivos_de_saida} >= {"remocoes.parquet", "relatorio.json",
                                                   "itens_atingidos.json"}
    for p in arquivos_de_saida:
        conteudos = [p.read_bytes().decode("latin-1"), p.read_bytes().decode("utf-8", "ignore")]
        if p.suffix == ".parquet":
            conteudos.append(json.dumps(pq.read_table(p).to_pylist(), ensure_ascii=False))
        for c in conteudos:
            assert not any(t in c for t in trechos), p.name
    assert not any(t in capsys.readouterr().out for t in trechos)


def test_lacre_dos_parciais_e_das_remocoes_esta_declarado(tmp_path):
    """Os parciais e as LINHAS de remocoes.parquet são lacrados até o veredito: o
    relatório e cada parcial dizem isso por escrito (cruzar os documentos de um id de
    gabarito reconstrói o gabarito)."""
    ind = _corpus_medio(tmp_path)
    rel, _, _ = rodar(ind, tmp_path, tmp_path / "s", ["a", "b"])
    assert set(rel["lacre"]) == {"itens_atingidos.json", "parcial/", "remocoes.parquet", "ate"}
    assert "lacrado" in rel["lacre"]["parcial/"] and "lacradas" in rel["lacre"]["remocoes.parquet"]
    parciais = list((tmp_path / "s" / "parcial").rglob("*.json"))
    assert len(parciais) == 3
    for p in parciais:
        assert json.loads(p.read_text(encoding="utf-8"))["lacre"].startswith("LACRADO")
    assert "Os parciais (`<saida>/parcial/`) e as LINHAS de `remocoes.parquet`" in v.__doc__


def test_repr_nao_mostra_texto():
    ind = indice([item("ugphysics", "m/1", E1, S1, gabaritos=(GAB,), problema="p/1")])
    for objeto in (ind, ind.busca, ind.itens[0], *ind.busca.baldes):
        r = repr(objeto)
        assert not any(t in r for t in _trechos(E1) | _trechos(S1) | _trechos(GAB, 8)), r
        assert "p/1" not in r


def test_o_nucleo_nao_importa_phifm_eval():
    """O contrato "camadas em ordem" (pyproject.toml): `phifm.eval.g2_itens` importa
    `phifm.verify`, que fica acima de `phifm.corpus`. Os carregadores entram por injeção."""
    for nome in ("varredura.py", "semantico.py", "__init__.py"):
        arvore = ast.parse((RAIZ / "src/phifm/corpus/decontaminate" / nome)
                           .read_text(encoding="utf-8"))
        for no in ast.walk(arvore):
            if isinstance(no, ast.ImportFrom):
                assert not (no.module or "").startswith(("phifm.eval", "phifm.verify")), nome
            elif isinstance(no, ast.Import):
                assert not any(a.name.startswith(("phifm.eval", "phifm.verify"))
                               for a in no.names), nome


# ══════════════════════════════════════════════════════════════════════════════
# 7. O vetor semântico (só relato) com codificador falso
# ══════════════════════════════════════════════════════════════════════════════


def codificador_falso(textos: list[str]) -> np.ndarray:
    """Saco de palavras em 64 dimensões, normalizado: o mesmo texto dá cosseno 1."""
    m = np.zeros((len(textos), 64), dtype=np.float32)
    for i, t in enumerate(textos):
        for w in v.palavras(t):
            m[i, sum(map(ord, w)) % 64] += 1.0
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n > 0, n, 1)


def test_semantico_conta_por_benchmark_e_limiar():
    itens = [item("ugphysics", "m/1", E1), item("mmlu", "test/1", E4),
             item("ifeval", "1", "")]
    ped = [E1, E1.upper(), E4 + " " + E3, "zzz qqq"]
    r = sem.relatar_similaridade(ped, itens, codificador_falso, documentos=["d1", "d1", "d2", "d3"])
    assert r["pedacos"] == 4 and r["documentos"] == 3 and r["itens"] == 2
    assert set(r["por_benchmark"]) == {"mmlu", "ugphysics"}
    ug = r["por_benchmark"]["ugphysics"]
    assert ug["acima"]["0.95"] == 2 and ug["documentos_acima"]["0.95"] == 1
    assert r["por_benchmark"]["mmlu"]["acima"]["0.95"] == 0
    assert r["qualquer_benchmark"]["acima"]["0.80"] >= 2
    texto = json.dumps(r)
    assert not any(t in texto for t in _trechos(E1) | _trechos(E4))


def test_semantico_pedacos_cobrem_o_texto():
    t = " ".join(f"w{i}" for i in range(1000))
    ps = sem.pedacos(t, palavras=256, passo=192)
    assert ps[0].split()[0] == "w0" and ps[-1].split()[-1] == "w999"
    assert all(len(p.split()) == 256 for p in ps)
    assert sem.pedacos("curto demais") == ["curto demais"] and sem.pedacos("  ") == []


# ══════════════════════════════════════════════════════════════════════════════
# 8. O script, com carregadores falsos e adaptadores sobre parquet sintéticos
# ══════════════════════════════════════════════════════════════════════════════


def _script():
    spec = importlib.util.spec_from_file_location("varrer_contaminacao",
                                                  RAIZ / "scripts" / "varrer_contaminacao.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _todos_os_trechos() -> set[str]:
    trechos = set()
    for t in (E1, S1, E2, E3, E4, FRASE, GAB, GAB2, *CODIGO.values(), *NOVOS):
        trechos |= _trechos(t)
    return trechos


def test_script_ponta_a_ponta_com_carregadores_falsos(tmp_path, capsys):
    s = _script()
    escrever_corpus(tmp_path, {"redpajama_fisica": [[palavras_de(E1, 0, 13), "nada"]],
                               "pes2o_fisica": [[r"$$\frac{1}{2}mv^2+mgh$$"]]})
    kw = {"raiz": tmp_path, "carregadores": _carregadores(), "contar_fichas": por_caractere}
    base = ["--etapas", "redpajama_fisica,pes2o_fisica", "--saida", str(tmp_path / "s"),
            "--trabalhadores", "1"]
    assert s.main(["--so-indice", *base], **kw) == 0
    assert s.main([*base, "--finalizar"], **kw) == 2           # sem passada, recusa
    with pytest.raises(SystemExit):
        s.main([*base, "--leitura", "itens"], **kw)             # --leitura só na finalização
    assert s.main(base, **kw) == 0
    assert s.main([*base, "--finalizar"], **kw) == 0
    rel = json.loads((tmp_path / "s" / "relatorio.json").read_text(encoding="utf-8"))
    assert rel["total"]["documentos_removidos"] == 2
    assert rel["leitura_da_frase_feita"] == "problemas"
    assert rel["parametros"]["contador_de_fichas"] == "injetado"
    assert rel["parametros"]["cobertura"] == "carregadores injetados"
    assert rel["git_sha"]
    assert s.main([*base, "--finalizar", "--leitura", "itens"], **kw) == 0
    rel = json.loads((tmp_path / "s" / "relatorio.json").read_text(encoding="utf-8"))
    assert rel["leitura_da_frase_feita"] == "itens"
    saida = capsys.readouterr().out
    assert "mmlu" in saida and "validation 1" in saida        # contagens por partição
    trechos = _todos_os_trechos()
    assert not any(t in saida for t in trechos)
    for p in (tmp_path / "s").rglob("*"):
        if p.is_file():
            c = p.read_bytes().decode("utf-8", "ignore")
            assert not any(t in c for t in trechos), p.name


def test_script_recusa_cadeia_quebrada(tmp_path, capsys):
    s = _script()
    escrever_corpus(tmp_path, {"redpajama_fisica": [["nada"]]})
    man = tmp_path / "data/processed/redpajama_fisica/_manifesto_etapa.json"
    man.write_text(man.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    kw = {"raiz": tmp_path, "carregadores": _carregadores(), "contar_fichas": por_caractere}
    assert s.main(["--etapas", "redpajama_fisica", "--saida", str(tmp_path / "s"),
                   "--trabalhadores", "1"], **kw) == 2
    assert "cadeia quebrada" in capsys.readouterr().out
    assert not (tmp_path / "s").exists()


def _olympiad_sintetico(pasta: Path, s) -> dict[str, list[dict]]:
    linhas = {"teste": [{"id": 7001, "context": CTX, "question": Q1, "solution": [SA, SB],
                         "final_answer": ["x"]},
                        {"id": 7002, "context": CTX, "question": Q2, "solution": [S2],
                         "final_answer": ["y"]},
                        {"id": 7003, "context": None, "question": E3, "solution": [S1, SB, SA],
                         "final_answer": ["z"]}],
              "dev": [{"id": 8001, "context": "", "question": E4, "solution": [S1],
                       "final_answer": ["w"]}]}
    for conjunto, ls in linhas.items():
        sub = s.SUBCONJUNTOS_OLYMPIAD[conjunto]
        (pasta / sub).mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(ls), pasta / sub / f"{sub}.parquet")
    return linhas


def test_adaptador_do_olympiadbench_da_todas_as_solucoes_e_o_problema(tmp_path):
    """Lê o MESMO parquet que o carregador congelado lê, casa pelo MESMO id, e entrega
    todas as soluções e o problema (`g2.agrupar_por_contexto` em memória)."""
    s = _script()
    linhas = _olympiad_sintetico(tmp_path / "OlympiadBench", s)

    def carregar(bench, conjunto):          # o g2_itens.carregar, só com a 1ª solução
        if bench == "ugphysics":
            return [SimpleNamespace(bench=bench, id="m/1", enunciado=E1, solucao=S1,
                                    gabaritos=(), extra={})]
        if bench != "olympiadbench":
            return []
        return [SimpleNamespace(bench=bench, id=str(x["id"]),
                                enunciado=f"{x['context'] or ''}\n\n{x['question']}",
                                solucao=x["solution"][0], gabaritos=tuple(x["final_answer"]),
                                extra={}) for x in linhas[conjunto]]

    fisica = s.fisica_com_todas_as_solucoes(carregar, tmp_path / "OlympiadBench",
                                            g2.agrupar_por_contexto)
    (ug,) = fisica("ugphysics", "teste")
    assert not hasattr(ug, "solucoes")                     # os outros passam intactos
    ob = {it.id: it for it in fisica("olympiadbench", "teste")}
    assert ob["7001"].solucoes == (SA, SB) and ob["7002"].solucoes == (S2,)
    assert ob["7003"].solucoes == (S1, SB, SA)
    assert ob["7001"].problema == ob["7002"].problema == "teste/0" != ob["7003"].problema
    assert ob["7001"].gabaritos == ("x",) and ob["7001"].enunciado.startswith(CTX)

    car = v.Carregadores(fisica=fisica, particao=lambda: {"ugphysics": {"teste": ["m/1"]}},
                         exemplos=dict)
    por = {(it.bench, it.id): it for it in v.montar_itens(car)}
    assert por[("olympiadbench", "7003")].solucoes == (S1, SB, SA)
    assert por[("olympiadbench", "8001")].particoes == ("dev",)
    assert por[("olympiadbench", "8001")].problema == "dev/0"

    def faltando(bench, conjunto):
        return carregar(bench, conjunto)[:-1]

    def trocado(bench, conjunto):           # mesma contagem, um id diferente
        itens = carregar(bench, conjunto)
        itens[0] = SimpleNamespace(**{**vars(itens[0]), "id": "9999"})
        return itens

    for carregador, contagens in ((faltando, ("3 linhas", "2 itens")),
                                  (trocado, ("3 linhas", "3 itens", "2 são comuns"))):
        with pytest.raises(RuntimeError, match="não batem") as e:
            s.fisica_com_todas_as_solucoes(carregador, tmp_path / "OlympiadBench",
                                           g2.agrupar_por_contexto)("olympiadbench", "teste")
        assert all(c in str(e.value) for c in contagens), str(e.value)
        assert not any(i in str(e.value) for i in ("9999", "7001", "7002", "7003", "8001"))


def test_tarefas_do_mbpp_fora_do_mbpp_plus(tmp_path):
    """A regra de `medir_g2_evalplus.sobreposicao`, com TODAS as tarefas (sem o sorteio):
    entra a tarefa cujo task_id não está no MBPP+; prompt no formato de `tarefas_dev`."""
    s = _script()
    pasta = tmp_path / "mbpp" / "full"
    pasta.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([
        {"task_id": 2, "text": "t2", "code": "c2", "test_list": ["assert f(2)"]},
        {"task_id": 3, "text": MBPP_DEV_TEXTO, "code": CODIGO_DEV,
         "test_list": ["assert contar('Ola') == 2", "assert contar('') == 0"]}]),
        pasta / "test-00000-of-00001.parquet")
    pq.write_table(pa.Table.from_pylist([
        {"task_id": 601, "text": "t601", "code": "c601", "test_list": ["assert g()"]}]),
        pasta / "train-00000-of-00001.parquet")
    tarefas = s.tarefas_mbpp_dev(pasta, lambda: {2})
    assert [t["task_id"] for t in tarefas] == ["MbppDev/3", "MbppDev/601"]
    assert tarefas[0]["prompt"] == f'"""\n{MBPP_DEV_TEXTO}\nassert contar(\'Ola\') == 2\n"""\n'
    assert tarefas[0]["canonical_solution"] == CODIGO_DEV
    assert tarefas[1]["prompt"] == '"""\nt601\nassert g()\n"""\n'


# ══════════════════════════════════════════════════════════════════════════════
# 9. A vazão (opt-in: PHIFM_MEDIR_VAZAO=1)
# ══════════════════════════════════════════════════════════════════════════════

_LATEX = [r"x^{2}", r"\alpha_{i}", r"\frac{a}{b}", r"E = mc^2", r"\int_0^\infty e^{-x}\,dx",
          r"\sum_{n=1}^{N} n^2", r"\vec{F} = m\vec{a}", r"\hbar\omega", r"T_{\mu\nu}",
          r"\nabla \cdot \mathbf{E} = \rho/\epsilon_0", r"p", r"n", r"\psi(x,t)",
          r"\langle \hat{H} \rangle", r"k_B T \ln Z", r"v_0 t + \tfrac{1}{2} a t^2"]


def corpus_sintetico(mb: float, semente: int = 9):
    """(itens, documentos): ~`mb` MB de texto com prosa de vocabulário zipfiano e LaTeX
    no ritmo de um artigo do arXiv (um $…$ a cada ~150 caracteres, um display a cada
    ~2 KB), e 3.000 itens do mesmo vocabulário."""
    rng = random.Random(semente)
    letras = "abcdefghijklmnopqrstuvwxyz"
    vocab = list(dict.fromkeys("".join(rng.choice(letras) for _ in range(rng.randint(2, 10)))
                               for _ in range(40_000)))
    # pesos acumulados uma vez só: `choices(vocab, pesos)` refaria a soma a cada chamada
    acumulados = list(itertools.accumulate(1.0 / (k + 1) for k in range(len(vocab))))

    def prosa(k):
        return " ".join(rng.choices(vocab, cum_weights=acumulados, k=k))

    itens = [item(rng.choice(["ugphysics", "mmlu", "olympiadbench", "scibench"]), f"s/{k}",
                  prosa(rng.randint(30, 90)), prosa(rng.randint(0, 250)),
                  gabaritos=(" + ".join(rng.sample(_LATEX, 3)),))
             for k in range(3000)]
    docs, total = [], 0
    while total < mb * 1e6:
        partes = []
        for _ in range(rng.randint(100, 400)):
            partes.append(prosa(rng.randint(15, 35)))
            partes.append(f"${rng.choice(_LATEX)}$")
            if rng.random() < 0.07:
                partes.append("\\begin{equation}" + " + ".join(rng.sample(_LATEX, 4))
                              + "\\end{equation}")
        if rng.random() < 0.05:
            partes.append(rng.choice(itens).enunciados[0])
        d = " ".join(partes)
        docs.append(d)
        total += len(d.encode())
    return itens, docs


@pytest.mark.skipif(os.environ.get("PHIFM_MEDIR_VAZAO") != "1",
                    reason="medida de vazão: rode com PHIFM_MEDIR_VAZAO=1")
def test_vazao_corpus_sintetico(tmp_path):
    mb = float(os.environ.get("PHIFM_VAZAO_MB", "50"))
    itens, docs = corpus_sintetico(mb)
    total_mb = sum(len(d.encode()) for d in docs) / 1e6
    ind = indice(itens)
    medidas = {}
    for vetor in ("13grama", "gabarito"):
        v._CACHE_CANONICA.clear()
        t0, lote, tam = time.perf_counter(), [], 0
        for d in docs:
            lote.append(d)
            tam += len(d)
            if tam >= v.ALVO_DO_LOTE:
                v.varrer_textos(lote, ind.busca, vetores=(vetor,))
                lote, tam = [], 0
        if lote:
            v.varrer_textos(lote, ind.busca, vetores=(vetor,))
        medidas[vetor] = total_mb / (time.perf_counter() - t0)
    print(f"\nvazão em {total_mb:.1f} MB sintéticos, 1 processo: "
          f"13-grama {medidas['13grama']:.1f} MB/s · gabarito {medidas['gabarito']:.1f} MB/s")
    assert all(x > 0 for x in medidas.values())
