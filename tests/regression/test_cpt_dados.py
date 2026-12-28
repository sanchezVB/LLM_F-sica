"""O corpus do CPT: a preparação (remoções, cadeia, retomada) e o fluxo sem estado.

Duas metades. O FLUXO é numpy puro e roda nas duas venvs. A PREPARAÇÃO precisa do
`tokenizers` e roda só na `.venv-treino` (os testes dela pulam na outra).

Tudo sintético: documentos, parquets, manifestos de etapa, raiz e remoções são
fabricados aqui. A única coisa real é o `tokenizer.json` da Qwen3-1.7B-Base, num
teste que pula se a base não estiver no disco. Nada de benchmark.
"""
from __future__ import annotations

import doctest
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from phifm.training.cpt import dados as modulo_dados  # noqa: E402
from phifm.training.cpt.dados import (  # noqa: E402
    NOME_DOCS,
    NOME_MANIFESTO,
    NOME_RELATORIO,
    NOME_REMOCOES,
    NOME_TOKENS,
    ConfigMistura,
    ErroDeCadeia,
    Fonte,
    Mistura,
    ParametrosPreparacao,
    RecusaDeDescontaminacao,
    escrever_fonte,
    repartir,
    separar_validacao,
)

MODELO_REAL = RAIZ / "models" / "base" / "Qwen3-1.7B-Base"
SHA_QWEN3 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
EOS = 1
SHA_SINTETICO = "a" * 64


# ══ o fluxo ═════════════════════════════════════════════════════════════════


def _docs(n_docs: int, semente: int, vocab: int = 64) -> list[list[int]]:
    rng = np.random.default_rng(semente)
    return [rng.integers(2, vocab, size=int(rng.integers(5, 40))).tolist()
            for _ in range(n_docs)]


def _fonte(pasta: Path, nome: str, n_docs: int = 200, semente: int = 0,
           sha: str = SHA_SINTETICO, eos: int = EOS) -> Path:
    escrever_fonte(pasta / nome, nome, _docs(n_docs, semente), eos=eos,
                   tokenizer_sha256=sha)
    return pasta / nome


def _cfg(pastas, pesos, **kw) -> ConfigMistura:
    base = {"contexto": 8, "micro_lote": 2, "acumulacao": 4, "semente": 5,
            "semente_validacao": 0, "frac_validacao": 0.05, "bloco_validacao": 4,
            "amostras_por_rodada": 20}
    base.update(kw)
    return ConfigMistura(fontes=tuple(str(p) for p in pastas), pesos=tuple(pesos), **base)


@pytest.fixture(scope="module")
def tres_fontes(tmp_path_factory) -> list[Path]:
    d = tmp_path_factory.mktemp("fontes")
    return [_fonte(d, "fisica", 240, 1), _fonte(d, "matematica", 200, 2),
            _fonte(d, "web", 160, 3)]


def test_doctests_dos_dados():
    falhas, testados = doctest.testmod(modulo_dados)
    assert testados > 0 and falhas == 0


def test_a_janela_tem_L_mais_1_fichas_e_anda_L(tres_fontes):
    f = Fonte(tres_fontes[0], contexto=8, frac_validacao=0.0)
    fichas = np.fromfile(tres_fontes[0] / NOME_TOKENS, dtype="<u4")
    assert f.n_janelas == (fichas.size - 1) // 8
    j = f.janela(3)
    assert j.dtype == np.int64 and j.shape == (9,)
    np.testing.assert_array_equal(j, fichas[24:33])
    assert f.janela(3)[-1] == f.janela(4)[0]  # o alvo da última posição abre a próxima
    with pytest.raises(IndexError):
        f.janela(f.n_janelas)
    # Cada documento termina com o EOS, e os offsets apontam para o início de cada um.
    offs = np.fromfile(tres_fontes[0] / NOME_DOCS, dtype="<u8")
    assert offs[0] == 0 and (fichas[offs[1:] - 1] == EOS).all() and fichas[-1] == EOS


def test_o_lote_e_funcao_pura_do_indice(tres_fontes):
    """DOC-08 §7.2: o lote não depende de quantos vieram antes nem da ordem."""
    m1 = Mistura(_cfg(tres_fontes, (0.5, 0.3, 0.2)))
    m2 = Mistura(_cfg(tres_fontes, (0.5, 0.3, 0.2)))
    ordem = [0, 7, 3, 100, 41, 2, 999]
    lotes = {m: m1.lote_do_micro(m) for m in ordem}
    for m in reversed(ordem):
        f2, o2 = m2.lote_do_micro(m)
        np.testing.assert_array_equal(lotes[m][0], f2)
        np.testing.assert_array_equal(lotes[m][1], o2)
    fichas, origens = lotes[7]
    assert fichas.shape == (2, 9) and fichas.dtype == np.int64 and origens.shape == (2,)


def test_ranks_disjuntos_e_o_lote_do_passo_nao_depende_dos_processos(tres_fontes):
    m = Mistura(_cfg(tres_fontes, (0.5, 0.3, 0.2)))
    for passo in range(6):
        um = [m.micro_global(passo, j, 0, 1) for j in range(4)]
        r0 = [m.micro_global(passo, j, 0, 2) for j in range(2)]
        r1 = [m.micro_global(passo, j, 1, 2) for j in range(2)]
        assert not set(r0) & set(r1)
        assert sorted(r0 + r1) == um
        a0 = {x for mm in r0 for x in m.indices_do_micro(mm)}
        a1 = {x for mm in r1 for x in m.indices_do_micro(mm)}
        assert not a0 & a1, "dois processos receberam a mesma janela no mesmo passo"
        junto = np.concatenate([m.lote(passo, j, 0, 1)[0] for j in range(4)])
        separado = np.concatenate([m.lote(passo, j, r, 2)[0]
                                   for r in range(2) for j in range(2)])
        np.testing.assert_array_equal(junto, separado)
    with pytest.raises(ValueError, match="não se divide"):
        m.micro_global(0, 0, 0, 3)
    with pytest.raises(ValueError):
        m.micro_global(0, 2, 0, 2)


def test_as_proporcoes_da_mistura(tres_fontes):
    m = Mistura(_cfg(tres_fontes, (0.5, 0.3, 0.2), amostras_por_rodada=100))
    cont = np.zeros(3, dtype=np.int64)
    for g in range(1000):
        cont[m.amostra(g)[0]] += 1
    assert cont.tolist() == [500, 300, 200]  # exatas a cada rodada inteira
    np.testing.assert_array_equal(m.amostras_por_fonte_ate(1000), cont)
    parcial = m.amostras_por_fonte_ate(1234)
    assert parcial.sum() == 1234
    assert np.abs(parcial - 1234 * np.array([0.5, 0.3, 0.2])).max() <= 50
    # A contagem por passo bate com a origem de cada linha dos lotes.
    for passo in (0, 3, 17):
        origens = np.concatenate([m.lote(passo, j)[1] for j in range(4)])
        np.testing.assert_array_equal(np.bincount(origens, minlength=3),
                                      m.contagem_do_passo(passo))
    # Pesos que não somam 1 e qualquer número de fontes.
    m2 = Mistura(_cfg(tres_fontes, (2, 1, 1), amostras_por_rodada=100))
    assert m2.amostras_por_fonte_ate(1000).tolist() == [500, 250, 250]
    m1 = Mistura(_cfg(tres_fontes[:1], (1.0,)))
    assert {m1.amostra(g)[0] for g in range(200)} == {0}


def test_as_janelas_de_validacao_nunca_entram_no_treino(tres_fontes):
    m = Mistura(_cfg(tres_fontes, (0.5, 0.3, 0.2)))
    for fonte in m.fontes:
        tr, va = set(fonte.treino.tolist()), set(fonte.validacao.tolist())
        assert va and not tr & va and tr | va == set(range(fonte.n_janelas))
        for b in {j // 4 for j in va}:  # blocos inteiros
            assert all(j in va for j in range(b * 4, min(b * 4 + 4, fonte.n_janelas)))
    # Três épocas da fonte menor (peso 0,2) sem tocar a validação.
    n = int(3 * m.fontes[2].treino.size / 0.2) + 100
    for g in range(n):
        f, j = m.amostra(g)
        assert j not in m.fontes[f].validacao
    assert m.epocas_ate(n // 8)["web"] > 2.9
    sub = m.janelas_de_validacao(0, 5)
    assert sub.size == 5 and set(sub.tolist()) <= set(m.fontes[0].validacao.tolist())
    np.testing.assert_array_equal(
        sub, Mistura(_cfg(tres_fontes, (0.5, 0.3, 0.2))).janelas_de_validacao(0, 5))


def test_uma_epoca_e_exatamente_uma_passagem(tres_fontes):
    m = Mistura(_cfg(tres_fontes[:1], (1.0,)))
    treino = sorted(m.fontes[0].treino.tolist())
    n = len(treino)
    ep0 = [m.amostra(g)[1] for g in range(n)]
    ep1 = [m.amostra(g)[1] for g in range(n, 2 * n)]
    assert sorted(ep0) == treino == sorted(ep1)
    assert ep0 != ep1, "a segunda época repetiu a ordem da primeira"
    passos = n // 8
    assert m.epocas_ate(passos)["fisica"] == pytest.approx(passos * 8 / n)


def test_a_reserva_de_validacao_nao_depende_da_semente_do_treino(tres_fontes):
    m1 = Mistura(_cfg(tres_fontes, (0.5, 0.3, 0.2), semente=1))
    m2 = Mistura(_cfg(tres_fontes, (0.5, 0.3, 0.2), semente=2))
    m3 = Mistura(_cfg(tres_fontes, (0.5, 0.3, 0.2), semente=1, semente_validacao=9))
    for a, b in zip(m1.fontes, m2.fontes, strict=True):
        np.testing.assert_array_equal(a.validacao, b.validacao)
    assert any(not np.array_equal(a.validacao, c.validacao)
               for a, c in zip(m1.fontes, m3.fontes, strict=True))
    assert not np.array_equal(m1.lote_do_micro(0)[0], m2.lote_do_micro(0)[0])


def test_o_hash_e_do_conteudo_e_nao_do_caminho(tres_fontes, tmp_path):
    copias = []
    for p in tres_fontes:
        shutil.copytree(p, tmp_path / "copia" / p.name)
        copias.append(tmp_path / "copia" / p.name)
    h = Mistura(_cfg(tres_fontes, (0.5, 0.3, 0.2))).hash()
    assert Mistura(_cfg(copias, (0.5, 0.3, 0.2))).hash() == h
    assert Mistura(_cfg(tres_fontes, (0.4, 0.4, 0.2))).hash() != h
    assert Mistura(_cfg(tres_fontes, (0.5, 0.3, 0.2), contexto=4)).hash() != h
    assert Mistura(_cfg(tres_fontes, (0.5, 0.3, 0.2), acumulacao=2)).hash() != h
    outra = _fonte(tmp_path / "outra", "fisica", 240, 77)  # mesmo nome, outro conteúdo
    assert Mistura(_cfg([outra, *tres_fontes[1:]], (0.5, 0.3, 0.2))).hash() != h


def test_fonte_incompleta_ou_misturada_e_recusada(tres_fontes, tmp_path):
    p = tmp_path / "trunc"
    shutil.copytree(tres_fontes[0], p)
    with open(p / NOME_TOKENS, "r+b") as f:
        f.truncate((p / NOME_TOKENS).stat().st_size - 4)
    with pytest.raises(ValueError, match="bytes"):
        Fonte(p, contexto=8)
    (p / NOME_MANIFESTO).unlink()
    with pytest.raises(FileNotFoundError):
        Fonte(p, contexto=8)
    outro_tok = _fonte(tmp_path, "outro_tok", 100, 5, sha="b" * 64)
    with pytest.raises(ValueError, match="tokenizers diferentes"):
        Mistura(_cfg([tres_fontes[0], outro_tok], (0.5, 0.5)))
    outro_eos = _fonte(tmp_path, "outro_eos", 100, 6, eos=0)
    with pytest.raises(ValueError, match="EOS"):
        Mistura(_cfg([tres_fontes[0], outro_eos], (0.5, 0.5)))


def test_configuracoes_invalidas_sao_recusadas(tres_fontes):
    with pytest.raises(ValueError):
        _cfg(tres_fontes, (0.5, 0.5, 0.0))
    with pytest.raises(ValueError):
        _cfg(tres_fontes, (0.5, 0.5))
    with pytest.raises(ValueError):
        _cfg(tres_fontes, (0.5, 0.3, 0.2), frac_validacao=0.6)
    with pytest.raises(ValueError):
        _cfg(tres_fontes, (0.5, 0.3, 0.2), contexto=0)
    with pytest.raises(ValueError, match="não seria amostrada"):
        Mistura(_cfg(tres_fontes, (0.98, 0.01, 0.01), amostras_por_rodada=20))
    with pytest.raises(ValueError, match="não deixaria treino"):
        separar_validacao(3, 4, 0.5, 0, 1)
    assert repartir(7, [1, 1]).tolist() == [4, 3]


# ══ a preparação ════════════════════════════════════════════════════════════

PALAVRAS = ["energia", "massa", "campo", "onda", "spin", "carga", "fóton", "elétron",
            "tensor", "métrica", "entropia", "força"]


@pytest.fixture
def tk():
    return pytest.importorskip("tokenizers", reason="requer a venv de treino")


def _frase(i: int, n: int = 6) -> str:
    rng = np.random.default_rng(i)
    return " ".join(PALAVRAS[int(k)] for k in rng.integers(0, len(PALAVRAS), size=n))


def _tokenizer_sintetico(pasta: Path, eos_no_config: int | None = None) -> Path:
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

    vocab = {"[UNK]": 0, **{p: i + 1 for i, p in enumerate(PALAVRAS)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens([AddedToken("<|endoftext|>", special=True),
                            AddedToken("<|im_start|>", special=True)])
    # Uma adicionada NÃO especial, como as de ferramenta e de FIM da Qwen3.
    tok.add_tokens([AddedToken("<tool_call>", special=False)])
    pasta.mkdir(parents=True, exist_ok=True)
    tok.save(str(pasta / "tokenizer.json"))
    eos = tok.token_to_id("<|endoftext|>")
    (pasta / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|endoftext|>"}), encoding="utf-8")
    (pasta / "config.json").write_text(
        json.dumps({"eos_token_id": eos if eos_no_config is None else eos_no_config}),
        encoding="utf-8")
    return pasta


def _corpus(base: Path, etapas: dict[str, list[list[str | None]]]) -> Path:
    """Etapas sintéticas com manifestos e raiz no formato do G1.5. Devolve a raiz."""
    import polars as pl

    from phifm.core.schema.reprodutibilidade import (
        EtapaRef,
        ManifestoEtapa,
        ManifestoRaiz,
        hash_arquivo,
        indexar,
    )

    refs = []
    for nome, arquivos in etapas.items():
        pasta = base / "data" / "processed" / nome
        pasta.mkdir(parents=True)
        for i, textos in enumerate(arquivos):
            pl.DataFrame({"texto": textos, "url": [f"u{j}" for j in range(len(textos))]},
                         schema={"texto": pl.String, "url": pl.String}
                         ).write_parquet(pasta / f"part-{i:05d}.parquet")
        (pasta / "_relatorio_da_coleta.json").write_text("{}", encoding="utf-8")
        m = ManifestoEtapa(etapa=nome, descricao="etapa sintética de teste",
                           raiz=f"data/processed/{nome}", checksum_index=indexar(pasta),
                           registros=sum(len(a) for a in arquivos)).selar()
        caminho = pasta / "_manifesto_etapa.json"
        caminho.write_text(m.model_dump_json(indent=2), encoding="utf-8")
        refs.append(EtapaRef(tipo="processamento",
                             caminho=f"data/processed/{nome}/_manifesto_etapa.json",
                             etapa=nome, manifesto_id=m.manifesto_id,
                             hash_manifesto=hash_arquivo(caminho)))
    raiz = ManifestoRaiz(etapas=refs).selar()
    rj = base / "data" / "processed" / "MANIFESTO-RAIZ.json"
    rj.write_text(raiz.model_dump_json(indent=2), encoding="utf-8")
    return rj


def _remocoes(pasta: Path, linhas: list[tuple[str, str, int, str]], raiz: str,
              cobertura: dict[str, int] | None = None) -> Path:
    """A saída de uma varredura sintética, no formato da interface.

    `cobertura`: `{etapa: parquet varridos}`, que vai a `parametros.etapas` e a
    `por_etapa[e].arquivos` do relatório. O padrão é a etapa `fis` do `cenario`
    inteira (2 parquet) e 1 parquet de cada outra etapa citada nas linhas.
    """
    import polars as pl

    if cobertura is None:
        cobertura = {"fis": 2, **{x[0]: 1 for x in linhas if x[0] != "fis"}}
    pasta.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"etapa": [x[0] for x in linhas], "arquivo": [x[1] for x in linhas],
                  "linha": [x[2] for x in linhas], "vetor": [x[3] for x in linhas],
                  "benchmarks": [["sintetico"] for _ in linhas]},
                 schema={"etapa": pl.String, "arquivo": pl.String, "linha": pl.Int64,
                         "vetor": pl.String, "benchmarks": pl.List(pl.String)}
                 ).sort(["etapa", "arquivo", "linha"]).write_parquet(pasta / NOME_REMOCOES)
    sha = hashlib.sha256((pasta / NOME_REMOCOES).read_bytes()).hexdigest()
    (pasta / NOME_RELATORIO).write_text(json.dumps({
        "sha256_remocoes": sha, "raiz_da_cadeia": raiz,
        "parametros": {"etapas": sorted(cobertura)},
        "por_etapa": {e: {"arquivos": n} for e, n in cobertura.items()}}),
        encoding="utf-8")
    return pasta


def _ler_docs(pasta: Path, tok) -> list[str]:
    inverso = {i: p for p, i in tok.tok.get_vocab(with_added_tokens=True).items()}
    fichas = np.fromfile(pasta / NOME_TOKENS, dtype="<u4")
    offs = np.fromfile(pasta / NOME_DOCS, dtype="<u8")
    fins = [*offs[1:].tolist(), fichas.size]
    docs = []
    for a, b in zip(offs.tolist(), fins, strict=True):
        d = fichas[a:b]
        assert d[-1] == tok.eos and (d[:-1] != tok.eos).all()
        docs.append(" ".join(inverso[int(i)] for i in d[:-1]))
    return docs


@pytest.fixture
def cenario(tk, tmp_path, monkeypatch):
    """Uma etapa `fis` com dois parquets (6 e 5 linhas), o tokenizer e a cadeia."""
    from phifm.training.cpt.dados import TokenizadorCPT, ler_cadeia

    monkeypatch.setenv("PHIFM_GIT_SHA", "teste")
    textos = [[_frase(i) for i in range(6)], [_frase(10 + i) for i in range(5)]]
    base = tmp_path / "repo"
    rj = _corpus(base, {"fis": textos})
    raiz, etapas = ler_cadeia(rj, ["fis"], base)
    tok = TokenizadorCPT(_tokenizer_sintetico(tmp_path / "modelo"))
    return {"textos": textos, "base": base, "rj": rj, "raiz": raiz, "etapa": etapas[0],
            "tok": tok, "tmp": tmp_path}


def test_a_preparacao_pula_as_remocoes_e_o_manifesto_registra_tudo(cenario):
    from phifm.training.cpt.dados import carregar_remocoes, preparar_fonte

    c = cenario
    var = _remocoes(c["tmp"] / "varredura",
                    [("fis", "part-00000.parquet", 1, "13grama"),
                     ("fis", "part-00001.parquet", 3, "gabarito"),
                     ("outra", "part-00000.parquet", 0, "ambos")], c["raiz"])
    rem = carregar_remocoes(var)
    assert rem.total == 3 and rem.por_vetor == {"13grama": 1, "gabarito": 1, "ambos": 1}
    man = preparar_fonte(c["etapa"], c["tmp"] / "saida", c["tok"],
                         raiz_da_cadeia=c["raiz"], remocoes=rem)
    esperado = ([t for i, t in enumerate(c["textos"][0]) if i != 1]
                + [t for i, t in enumerate(c["textos"][1]) if i != 3])
    assert _ler_docs(c["tmp"] / "saida" / "fis", c["tok"]) == esperado
    assert man["n_docs"] == 9
    fichas = np.fromfile(c["tmp"] / "saida" / "fis" / NOME_TOKENS, dtype="<u4")
    assert man["n_tokens"] == fichas.size and man["id_maximo"] == int(fichas.max())
    # A descontaminação, conferível.
    d = man["descontaminacao"]
    assert d["aplicada"] is True and man["mensuravel_no_g2"] is True
    assert d["linhas_removidas_nesta_fonte"] == 2
    assert d["etapas_cobertas_pela_varredura"] == ["fis", "outra"]
    assert d["arquivos_varridos_nesta_etapa"] == d["arquivos_no_manifesto_da_etapa"] == 2
    assert d["sha256_remocoes"] == hashlib.sha256(
        (var / NOME_REMOCOES).read_bytes()).hexdigest()
    assert d["sha256_relatorio"] == hashlib.sha256(
        (var / NOME_RELATORIO).read_bytes()).hexdigest()
    # O tokenizer, a cadeia e as entradas.
    assert man["tokenizer"]["sha256"] == hashlib.sha256(
        (c["tmp"] / "modelo" / "tokenizer.json").read_bytes()).hexdigest()
    assert man["tokenizer"]["eos"] == c["tok"].eos
    assert man["tokenizer"]["adicionadas_como_texto"] == ["<tool_call>"]
    assert man["raiz_da_cadeia"] == c["raiz"]
    indice = json.loads((c["base"] / "data/processed/fis/_manifesto_etapa.json")
                        .read_text(encoding="utf-8"))["checksum_index"]
    entradas = man["arquivos_de_entrada"]
    assert [e["arquivo"] for e in entradas] == ["part-00000.parquet", "part-00001.parquet"]
    assert all(e["blake3"] == indice[e["arquivo"]] and e["blake3_conferido"]
               for e in entradas)
    assert [e["linhas_removidas"] for e in entradas] == [1, 1]
    assert man["etapa"]["hash_manifesto_blake3"] == c["etapa"].hash_manifesto
    assert man["completo"] is True and man["teto_atingido"] is False
    assert man["parametros"]["ordem"] == ["part-00000.parquet", "part-00001.parquet"]
    assert man["git_sha"] == "teste" and len(man["hash_conteudo"]) == 64
    # E a fonte abre no fluxo.
    f = Fonte(c["tmp"] / "saida" / "fis", contexto=4, frac_validacao=0.0)
    assert f.mensuravel_no_g2 and f.tokenizer_sha256 == man["tokenizer"]["sha256"]


def test_sem_remocoes_recusa_e_sem_descontaminacao_marca_nao_mensuravel(cenario):
    from phifm.training.cpt.dados import preparar_fonte

    c = cenario
    with pytest.raises(RecusaDeDescontaminacao, match="recusa"):
        preparar_fonte(c["etapa"], c["tmp"] / "saida", c["tok"], raiz_da_cadeia=c["raiz"])
    man = preparar_fonte(c["etapa"], c["tmp"] / "saida", c["tok"],
                         raiz_da_cadeia=c["raiz"], sem_descontaminacao=True)
    assert man["mensuravel_no_g2"] is False
    assert man["descontaminacao"]["aplicada"] is False
    assert man["n_docs"] == 11
    f = Fonte(c["tmp"] / "saida" / "fis", contexto=4, frac_validacao=0.0)
    assert Mistura(_cfg([f.pasta], (1.0,), contexto=4, frac_validacao=0.0),
                   ).mensuravel_no_g2 is False


def _script_preparar():
    import importlib.util

    spec = importlib.util.spec_from_file_location("preparar_cpt",
                                                  RAIZ / "scripts" / "preparar_cpt.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_o_script_recusa_sem_remocoes(capsys):
    mod = _script_preparar()
    assert mod.main(["--saida", "nao_usada"]) == 2
    assert "sem-descontaminacao" in capsys.readouterr().err
    assert mod.main(["--sem-descontaminacao", "--max-fichas-por-fonte", "10"]) == 2


def test_o_sha256_das_remocoes_e_conferido(cenario):
    import polars as pl

    from phifm.training.cpt.dados import carregar_remocoes

    c = cenario
    var = _remocoes(c["tmp"] / "v1", [("fis", "part-00000.parquet", 1, "13grama")],
                    c["raiz"])
    rel = json.loads((var / NOME_RELATORIO).read_text(encoding="utf-8"))
    rel["sha256_remocoes"] = "0" * 64
    (var / NOME_RELATORIO).write_text(json.dumps(rel), encoding="utf-8")
    with pytest.raises(RecusaDeDescontaminacao, match="SHA-256"):
        carregar_remocoes(var)
    # O parquet mudou depois do relatório.
    var2 = _remocoes(c["tmp"] / "v2", [("fis", "part-00000.parquet", 1, "13grama")],
                     c["raiz"])
    pl.read_parquet(var2 / NOME_REMOCOES).head(0).write_parquet(var2 / NOME_REMOCOES)
    with pytest.raises(RecusaDeDescontaminacao, match="SHA-256"):
        carregar_remocoes(var2)
    # Sem o relatório ao lado.
    (var2 / NOME_RELATORIO).unlink()
    with pytest.raises(RecusaDeDescontaminacao, match="não existe"):
        carregar_remocoes(var2 / NOME_REMOCOES)


def test_remocoes_de_outra_raiz_ou_fora_do_arquivo_recusam(cenario):
    from phifm.training.cpt.dados import carregar_remocoes, preparar_fonte

    c = cenario

    def preparar(linhas, raiz=c["raiz"], nome="v"):
        rem = carregar_remocoes(_remocoes(c["tmp"] / nome, linhas, raiz))
        return preparar_fonte(c["etapa"], c["tmp"] / f"saida_{nome}", c["tok"],
                              raiz_da_cadeia=c["raiz"], remocoes=rem)

    with pytest.raises(RecusaDeDescontaminacao, match="raiz"):
        preparar([("fis", "part-00000.parquet", 1, "13grama")], raiz="f" * 64, nome="a")
    with pytest.raises(RecusaDeDescontaminacao, match="linhas"):
        preparar([("fis", "part-00000.parquet", 99, "13grama")], nome="b")
    with pytest.raises(RecusaDeDescontaminacao, match="não tem"):
        preparar([("fis", "part-00099.parquet", 0, "13grama")], nome="c")
    with pytest.raises(RecusaDeDescontaminacao, match="vetores desconhecidos"):
        preparar([("fis", "part-00000.parquet", 0, "palpite")], nome="d")


def test_o_relatorio_tem_de_dizer_o_que_a_varredura_cobriu(tmp_path):
    """Item 3 da docstring do módulo: sem a cobertura, uma etapa não lida passaria."""
    from phifm.training.cpt.dados import carregar_remocoes

    raiz = "r" * 64
    linhas = [("fis", "part-00000.parquet", 1, "13grama")]

    def com_relatorio(nome, mudar):
        var = _remocoes(tmp_path / nome, linhas, raiz)
        rel = json.loads((var / NOME_RELATORIO).read_text(encoding="utf-8"))
        mudar(rel)
        (var / NOME_RELATORIO).write_text(json.dumps(rel), encoding="utf-8")
        return var

    rem = carregar_remocoes(_remocoes(tmp_path / "ok", linhas, raiz))
    assert rem.arquivos_varridos == {"fis": 2} and rem.etapas_cobertas == ("fis",)
    # Um relatório que não diz o que cobriu é recusado, e não presumido completo.
    sem = com_relatorio("sem", lambda r: (r.pop("parametros"), r.pop("por_etapa")))
    with pytest.raises(RecusaDeDescontaminacao, match="não diz que etapas"):
        carregar_remocoes(sem)
    disc = com_relatorio("disc", lambda r: r["parametros"].update(etapas=["fis", "web"]))
    with pytest.raises(RecusaDeDescontaminacao, match="discordam"):
        carregar_remocoes(disc)
    zero = com_relatorio("zero", lambda r: r["por_etapa"]["fis"].update(arquivos=0))
    with pytest.raises(RecusaDeDescontaminacao, match="arquivos"):
        carregar_remocoes(zero)
    # O parquet cita uma etapa que o relatório não diz ter varrido.
    fora = _remocoes(tmp_path / "fora", [*linhas, ("web", "part-00000.parquet", 0, "ambos")],
                     raiz, cobertura={"fis": 2})
    with pytest.raises(RecusaDeDescontaminacao, match="não diz ter varrido"):
        carregar_remocoes(fora)


def test_conferir_remocoes_recusa_etapa_fora_ou_pela_metade(tmp_path):
    from phifm.training.cpt.dados import (
        ArquivoDeEntrada,
        EtapaDoCorpus,
        carregar_remocoes,
        conferir_remocoes,
    )

    raiz = "r" * 64

    def etapa(nome, n):
        return EtapaDoCorpus(etapa=nome, pasta=tmp_path, manifesto_rel="m", manifesto_id="i",
                             hash_manifesto="h", arquivos=tuple(
                                 ArquivoDeEntrada(arquivo=f"part-{i:05d}.parquet",
                                                  caminho=tmp_path, blake3="b")
                                 for i in range(n)))

    rem = carregar_remocoes(_remocoes(tmp_path / "v", [], raiz, cobertura={"fis": 2, "web": 3}))
    conferir_remocoes(rem, etapa("fis", 2), raiz)
    with pytest.raises(RecusaDeDescontaminacao, match="não cobriu a etapa 'math'"):
        conferir_remocoes(rem, etapa("math", 1), raiz)
    with pytest.raises(RecusaDeDescontaminacao, match="pela metade"):
        conferir_remocoes(rem, etapa("web", 4), raiz)
    with pytest.raises(RecusaDeDescontaminacao, match="raiz"):
        conferir_remocoes(rem, etapa("fis", 2), "s" * 64)


def test_varredura_parcial_recusa_a_etapa_que_nao_cobriu(tk, tmp_path, monkeypatch):
    """`varrer_contaminacao.py --etapas fis` não pode certificar a etapa `web`."""
    from phifm.training.cpt.dados import (
        TokenizadorCPT,
        carregar_remocoes,
        ler_cadeia,
        preparar_fonte,
    )

    monkeypatch.setenv("PHIFM_GIT_SHA", "teste")
    base = tmp_path / "repo"
    rj = _corpus(base, {"fis": [[_frase(i) for i in range(6)],
                                [_frase(10 + i) for i in range(5)]],
                        "web": [[_frase(20 + i) for i in range(4)]]})
    raiz, (fis, web) = ler_cadeia(rj, ["fis", "web"], base)
    modelo = _tokenizer_sintetico(tmp_path / "modelo")
    tok = TokenizadorCPT(modelo)
    v_fis = _remocoes(tmp_path / "v_fis", [("fis", "part-00000.parquet", 1, "13grama")],
                      raiz, cobertura={"fis": 2})
    rem = carregar_remocoes(v_fis)
    saida = tmp_path / "saida"
    with pytest.raises(RecusaDeDescontaminacao, match="não cobriu a etapa 'web'"):
        preparar_fonte(web, saida, tok, raiz_da_cadeia=raiz, remocoes=rem)
    assert not (saida / "web").exists()  # recusou antes de tokenizar qualquer coisa
    man = preparar_fonte(fis, saida, tok, raiz_da_cadeia=raiz, remocoes=rem)
    assert man["mensuravel_no_g2"] is True and man["n_docs"] == 10
    assert man["descontaminacao"]["etapas_cobertas_pela_varredura"] == ["fis"]
    # Coberta pela metade: a varredura leu 1 dos 2 parquet de `fis`.
    meia = carregar_remocoes(_remocoes(tmp_path / "v_meia", [], raiz,
                                       cobertura={"fis": 1, "web": 1}))
    with pytest.raises(RecusaDeDescontaminacao, match="pela metade"):
        preparar_fonte(fis, tmp_path / "s_meia", tok, raiz_da_cadeia=raiz, remocoes=meia)
    assert preparar_fonte(web, tmp_path / "s_meia", tok, raiz_da_cadeia=raiz,
                          remocoes=meia)["mensuravel_no_g2"] is True
    # O script confere TODAS as etapas pedidas antes de tokenizar a primeira.
    mod = _script_preparar()
    args = ["--modelo", str(modelo), "--raiz-json", str(rj), "--base", str(base),
            "--remocoes", str(v_fis)]
    s3 = tmp_path / "s3"
    assert mod.main([*args, "--saida", str(s3), "--etapas", "fis", "web"]) == 2
    assert not s3.exists()
    assert mod.main([*args, "--saida", str(s3), "--etapas", "fis"]) == 0
    assert json.loads((s3 / "fis" / NOME_MANIFESTO).read_text(encoding="utf-8")
                      )["mensuravel_no_g2"] is True


def test_a_retomada_continua_do_ultimo_arquivo_e_corta_o_resto(cenario):
    from phifm.training.cpt.dados import preparar_fonte

    c = cenario

    class Parada(Exception):
        pass

    def parar(_info):
        raise Parada

    saida = c["tmp"] / "interrompida"
    with pytest.raises(Parada):
        preparar_fonte(c["etapa"], saida, c["tok"], raiz_da_cadeia=c["raiz"],
                       sem_descontaminacao=True, ao_terminar_arquivo=parar)
    assert not (saida / "fis" / NOME_MANIFESTO).exists()
    # Uma queda no meio do segundo arquivo deixaria bytes depois do progresso.
    with open(saida / "fis" / NOME_TOKENS, "ab") as f:
        f.write(b"\x07" * 12)
    with open(saida / "fis" / NOME_DOCS, "ab") as f:
        f.write(b"\x01" * 8)
    man = preparar_fonte(c["etapa"], saida, c["tok"], raiz_da_cadeia=c["raiz"],
                         sem_descontaminacao=True)
    limpa = preparar_fonte(c["etapa"], c["tmp"] / "limpa", c["tok"],
                           raiz_da_cadeia=c["raiz"], sem_descontaminacao=True)
    for nome in (NOME_TOKENS, NOME_DOCS):
        assert (saida / "fis" / nome).read_bytes() == (c["tmp"] / "limpa" / "fis" /
                                                       nome).read_bytes()
    assert man["hash_conteudo"] == limpa["hash_conteudo"]
    assert man["n_tokens"] == limpa["n_tokens"]


def test_progresso_de_outra_preparacao_nao_e_emendado(cenario):
    from phifm.training.cpt.dados import carregar_remocoes, preparar_fonte

    c = cenario

    class Parada(Exception):
        pass

    def parar(_info):
        raise Parada

    saida = c["tmp"] / "s"
    with pytest.raises(Parada):
        preparar_fonte(c["etapa"], saida, c["tok"], raiz_da_cadeia=c["raiz"],
                       sem_descontaminacao=True, ao_terminar_arquivo=parar)
    rem = carregar_remocoes(_remocoes(c["tmp"] / "v",
                                      [("fis", "part-00000.parquet", 0, "13grama")],
                                      c["raiz"]))
    with pytest.raises(ValueError, match="outra preparação"):
        preparar_fonte(c["etapa"], saida, c["tok"], raiz_da_cadeia=c["raiz"], remocoes=rem)
    man = preparar_fonte(c["etapa"], saida, c["tok"], raiz_da_cadeia=c["raiz"],
                         remocoes=rem, recomecar=True)
    assert man["n_docs"] == 10 and man["mensuravel_no_g2"] is True


def test_a_cadeia_adulterada_e_recusada(cenario):
    from phifm.training.cpt.dados import ler_cadeia, preparar_fonte

    c = cenario
    with pytest.raises(ErroDeCadeia, match="não está"):
        ler_cadeia(c["rj"], ["inexistente"], c["base"])
    # O parquet mudou depois do manifesto da etapa.
    pq = c["base"] / "data/processed/fis/part-00001.parquet"
    original = pq.read_bytes()
    pq.write_bytes(original + b"\0")
    with pytest.raises(ErroDeCadeia, match="BLAKE3"):
        preparar_fonte(c["etapa"], c["tmp"] / "x", c["tok"], raiz_da_cadeia=c["raiz"],
                       sem_descontaminacao=True)
    pq.write_bytes(original)
    # O manifesto da etapa mudou depois da raiz.
    me = c["base"] / "data/processed/fis/_manifesto_etapa.json"
    me.write_text(me.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ErroDeCadeia, match="mudou depois da raiz"):
        ler_cadeia(c["rj"], ["fis"], c["base"])
    # A raiz foi editada à mão.
    r = json.loads(c["rj"].read_text(encoding="utf-8"))
    r["etapas"][0]["manifesto_id"] = "x" * 64
    c["rj"].write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(ErroDeCadeia, match="editada"):
        ler_cadeia(c["rj"], ["fis"], c["base"])


def test_o_teto_sorteia_os_arquivos_e_para_entre_arquivos(tk, tmp_path, monkeypatch):
    from phifm.training.cpt.dados import (
        TokenizadorCPT,
        ler_cadeia,
        ordem_dos_arquivos,
        preparar_fonte,
    )

    monkeypatch.setenv("PHIFM_GIT_SHA", "teste")
    base = tmp_path / "repo"
    arquivos = [[_frase(100 * a + i) for i in range(4)] for a in range(5)]
    raiz, (etapa,) = ler_cadeia(_corpus(base, {"fis": arquivos}), ["fis"], base)
    tok = TokenizadorCPT(_tokenizer_sintetico(tmp_path / "modelo"))
    with pytest.raises(ValueError, match="semente"):
        ParametrosPreparacao(max_fichas=40)
    params = ParametrosPreparacao(max_fichas=40, semente_arquivos=3)
    man = preparar_fonte(etapa, tmp_path / "saida", tok, raiz_da_cadeia=raiz,
                         sem_descontaminacao=True, params=params)
    ordem = man["parametros"]["ordem"]
    assert sorted(ordem) == [f"part-{i:05d}.parquet" for i in range(5)]
    assert ordem == [a.arquivo for a in ordem_dos_arquivos(etapa, params)]
    assert any([a.arquivo for a in ordem_dos_arquivos(
        etapa, ParametrosPreparacao(max_fichas=1, semente_arquivos=s))] != sorted(ordem)
        for s in range(5))
    lidos = [e["arquivo"] for e in man["arquivos_de_entrada"]]
    assert lidos == ordem[:2], "cada arquivo tem 28 fichas: o teto de 40 para no segundo"
    assert man["teto_atingido"] is True and man["completo"] is False
    assert man["arquivos_nao_lidos"] == ordem[2:]
    assert man["n_tokens"] == 56


def test_fichas_adicionadas_escritas_no_texto_viram_texto(tk, tmp_path):
    from phifm.training.cpt.dados import TokenizadorCPT

    tok = TokenizadorCPT(_tokenizer_sintetico(tmp_path / "modelo"))
    assert tok.como_texto == ["<tool_call>"]
    ferramenta = tok.tok.token_to_id("<tool_call>")
    assert ferramenta in tok.adicionados and ferramenta not in tok.especiais
    texto = "energia <|endoftext|> massa <|im_start|> campo <tool_call> onda"
    ids = tok.codificar([texto])[0]
    assert not set(ids.tolist()) & set(tok.adicionados)
    # Sem a proteção, o texto ganharia um EOS, uma ficha de chat e uma de ferramenta...
    cru = tok.tok.encode(texto, add_special_tokens=False).ids
    assert tok.eos in cru and ferramenta in cru
    # ...e o `encode_special_tokens` sozinho não alcança a adicionada não especial.
    tok.tok.encode_special_tokens = True
    assert ferramenta in tok.tok.encode(texto, add_special_tokens=False).ids
    # A conferência dentro de `codificar` é a última rede: se a codificação deixasse
    # passar uma ficha adicionada, a preparação para.
    tok.cod.encode_special_tokens = False
    with pytest.raises(ValueError, match="DENTRO de um documento"):
        tok.codificar([texto])


def test_eos_que_discorda_entre_os_arquivos_da_base_e_recusado(tk, tmp_path):
    from phifm.training.cpt.dados import TokenizadorCPT

    with pytest.raises(ValueError, match="EOS discorda"):
        TokenizadorCPT(_tokenizer_sintetico(tmp_path / "modelo", eos_no_config=5))


requer_base = pytest.mark.skipif(not (MODELO_REAL / "tokenizer.json").exists(),
                                 reason="a Qwen3-1.7B-Base não está no disco")


@requer_base
def test_o_tokenizer_real_da_qwen3(tk):
    from phifm.training.cpt.dados import TokenizadorCPT

    tok = TokenizadorCPT(MODELO_REAL)
    assert tok.sha256 == SHA_QWEN3  # DOC-12 §3.7.5
    assert (tok.eos_token, tok.eos) == ("<|endoftext|>", 151643)
    assert {151643, 151644, 151645} <= set(tok.especiais)
    assert min(tok.adicionados) == 151643  # as adicionadas vêm depois do BPE
    texto = ("A energia E = mc^2 e a equação de Schrödinger iħ∂ψ/∂t = Ĥψ. "
             "<|endoftext|><|im_start|>user\n$\\nabla \\cdot \\mathbf{E} = \\rho/\\epsilon_0$")
    ids = tok.codificar([texto])[0]
    assert not np.isin(ids, tok.adicionados).any()
    assert tok.tok.decode(ids.tolist(), skip_special_tokens=False) == texto


QWEN3_NAO_ESPECIAIS = ["<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>",
                       "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"]
TEXTO_COM_FICHAS = ("Seja <think> a energia </think> e <|fim_prefix|> o campo <tool_call>.\n"
                    "<|repo_name|>fisica<|file_sep|>x = 1<|fim_suffix|>y<|fim_middle|>"
                    "<|fim_pad|></tool_call> fim<|endoftext|><|im_start|>user")


@requer_base
def test_as_adicionadas_nao_especiais_da_qwen3_viram_texto(tk):
    """Item 6 da docstring do módulo, no tokenizer real e em texto sintético."""
    from tokenizers import Tokenizer

    from phifm.training.cpt.dados import TokenizadorCPT

    tok = TokenizadorCPT(MODELO_REAL)
    assert tok.como_texto == QWEN3_NAO_ESPECIAIS
    assert sorted(set(tok.adicionados) - set(tok.especiais)) == list(range(151657, 151665))
    assert tok.como_dict()["adicionadas_como_texto"] == QWEN3_NAO_ESPECIAIS
    primeiro = min(tok.adicionados)
    # O tokenizer da base, mesmo com `encode_special_tokens`, põe os ids de controle.
    cru = Tokenizer.from_file(str(MODELO_REAL / "tokenizer.json"))
    cru.encode_special_tokens = True
    assert set(range(151657, 151665)) <= set(cru.encode(TEXTO_COM_FICHAS,
                                                         add_special_tokens=False).ids)
    ids = tok.codificar([TEXTO_COM_FICHAS])[0]
    assert int(ids.max()) < primeiro, "um id de ficha adicionada entrou no documento"
    assert cru.decode(ids.tolist(), skip_special_tokens=False) == TEXTO_COM_FICHAS
    # Texto comum dá os mesmos ids nos dois: o vocabulário base não mudou.
    comuns = ["A energia E = mc^2 e a equação de Schrödinger iħ∂ψ/∂t = Ĥψ.",
              "def campo(x):\n    return -grad(phi)(x)  # E = -∇φ\n",
              "$$\\oint \\mathbf{B}\\cdot d\\mathbf{l} = \\mu_0 I$$\n\n\tTabela: 1 | 2 | 3",
              "Ångström, naïve, 物理学, ∑ᵢ pᵢ = 1, <b>negrito</b> e <|nao_e_ficha|>"]
    for t in comuns:
        assert tok.codificar([t])[0].tolist() == cru.encode(
            t, add_special_tokens=False).ids, t


@requer_base
def test_a_preparacao_com_o_tokenizer_real(tk, tmp_path, monkeypatch):
    from phifm.training.cpt.dados import TokenizadorCPT, ler_cadeia, preparar_fonte

    monkeypatch.setenv("PHIFM_GIT_SHA", "teste")
    textos = ["O tensor de Riemann $R^\\rho{}_{\\sigma\\mu\\nu}$ mede a curvatura.",
              "Momento angular: $L = r \\times p$, e o spin é intrínseco. <|endoftext|>",
              "", None, "A entropia de Bekenstein–Hawking é $S = A/4$ em unidades naturais.",
              TEXTO_COM_FICHAS]
    base = tmp_path / "repo"
    raiz, (etapa,) = ler_cadeia(_corpus(base, {"fis": [textos]}), ["fis"], base)
    tok = TokenizadorCPT(MODELO_REAL)
    man = preparar_fonte(etapa, tmp_path / "saida", tok, raiz_da_cadeia=raiz,
                         sem_descontaminacao=True)
    assert man["n_docs"] == 4 and man["arquivos_de_entrada"][0]["linhas_vazias"] == 2
    assert man["tokenizer"]["sha256"] == SHA_QWEN3 and man["id_maximo"] < 151936
    assert man["tokenizer"]["adicionadas_como_texto"] == QWEN3_NAO_ESPECIAIS
    fichas = np.fromfile(tmp_path / "saida" / "fis" / NOME_TOKENS, dtype="<u4")
    offs = np.fromfile(tmp_path / "saida" / "fis" / NOME_DOCS, dtype="<u8")
    fins = [*offs[1:].tolist(), fichas.size]
    lidos = [tok.tok.decode(fichas[a:b - 1].tolist(), skip_special_tokens=False)
             for a, b in zip(offs.tolist(), fins, strict=True)]
    assert lidos == [t for t in textos if t]
    assert (fichas[np.asarray(fins) - 1] == 151643).all()
    # Nenhum id de ficha adicionada (>= 151.643) no fluxo, exceto o EOS entre documentos.
    assert (fichas[fichas >= min(tok.adicionados)] == 151643).all()
    assert int((fichas == 151643).sum()) == man["n_docs"]
