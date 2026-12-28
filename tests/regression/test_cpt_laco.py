"""O laço do CPT: perda em blocos, prazo de sessão, retomada idêntica, picos e checkpoints.

Uma Qwen3 MINÚSCULA (2 camadas, oculto 32, vocabulário 48), construída do
`Qwen3Config` do `transformers`, sobre fontes sintéticas no formato do
`cpt/dados.py`. Nada de pesos reais, nada de benchmark.

O teste que justifica o módulo é `test_parar_no_prazo_e_retomar_da_os_mesmos_pesos_
bit_a_bit`: N passos seguidos e (k passos, parada pelo prazo, retomada até N) têm de
terminar com os MESMOS bytes nos pesos e no otimizador e a mesma sequência de
perdas. Sem isso, o treino em sessões do Kaggle seria outro treino a cada sessão.

O FSDP em dois processos (gloo, CPU) é opcional por ser lento: `PHIFM_TESTE_FSDP=1`.
"""
from __future__ import annotations

import doctest
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

torch = pytest.importorskip("torch", reason="requer a venv de treino (.venv-treino)")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(4)

from phifm.training.cpt import laco  # noqa: E402
from phifm.training.cpt.dados import ConfigMistura, Mistura, escrever_fonte  # noqa: E402
from phifm.training.cpt.laco import (  # noqa: E402
    ConfigCPT,
    ConfigSessao,
    Distribuicao,
    ModeloComPerda,
    Treinador,
    checkpoints_retidos,
    construir_otimizador,
    escolher_precisao,
    grupos_de_parametros,
    listar_checkpoints,
    nome_limpo,
    nomes_sem_decaimento,
    perda_em_blocos,
    ultimo_checkpoint,
)
from phifm.training.pretrain.spike import ConfigSpike  # noqa: E402

VOCAB = 48
EOS = 1
L = 16
FSDP_LIGADO = os.environ.get("PHIFM_TESTE_FSDP") == "1"


# ── o ambiente ──────────────────────────────────────────────────────────────


def _modelo(semente: int = 0, vocab: int = VOCAB, eos: int = EOS):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(semente)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, max_position_embeddings=64, tie_word_embeddings=True,
                      eos_token_id=eos, bos_token_id=eos, pad_token_id=eos)
    return Qwen3ForCausalLM(cfg)


def _docs_repetitivos(n: int, semente: int) -> list[list[int]]:
    """Progressões aritméticas módulo o vocabulário: previsíveis, a perda tem de cair."""
    rng = np.random.default_rng(semente)
    docs = []
    for _ in range(n):
        passo, ini = int(rng.integers(1, 4)), int(rng.integers(0, VOCAB - 2))
        docs.append([2 + (ini + passo * i) % (VOCAB - 2)
                     for i in range(int(rng.integers(20, 60)))])
    return docs


@pytest.fixture(scope="module")
def ambiente(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("cpt")
    base = raiz / "base"
    _modelo().save_pretrained(str(base))
    (base / "tokenizer.json").write_text('{"tokenizer": "sintético de teste"}',
                                         encoding="utf-8")
    sha = hashlib.sha256((base / "tokenizer.json").read_bytes()).hexdigest()
    fontes = []
    for nome, n, s in (("a", 300, 1), ("b", 200, 2)):
        escrever_fonte(raiz / "fontes" / nome, nome, _docs_repetitivos(n, s), eos=EOS,
                       tokenizer_sha256=sha)
        fontes.append(raiz / "fontes" / nome)
    return {"raiz": raiz, "base": base, "fontes": fontes}


@pytest.fixture(autouse=True)
def _git_sha_fixo(monkeypatch):
    monkeypatch.setenv("PHIFM_GIT_SHA", "teste")


def _mistura(amb, **kw) -> Mistura:
    c = {"contexto": L, "micro_lote": 2, "acumulacao": 2, "semente": 3,
         "frac_validacao": 0.05, "bloco_validacao": 2, "amostras_por_rodada": 10}
    c.update(kw)
    return Mistura(ConfigMistura(fontes=tuple(str(p) for p in amb["fontes"]),
                                 pesos=(0.6, 0.4), **c))


def _cfg(**kw) -> ConfigCPT:
    c = {"total_passos": 12, "lr_pico": 5e-3, "frac_aquecimento": 0.1, "decaimento": 0.1,
         "bloco_perda": 7, "passos_validacao": 0, "max_janelas_validacao": 3,
         "semente": 11}
    c.update(kw)
    return ConfigCPT(**c)


def _sessao(**kw) -> ConfigSessao:
    c = {"intervalo_checkpoint_s": 1e9, "margem_s": 0.0, "estimativa_gravacao_s": 0.0,
         "retencao_ultimos": 2, "retencao_marcos_frac": None,
         "exportar_ao_concluir": False}
    c.update(kw)
    return ConfigSessao(**c)


def _treinador(amb, saida: Path, *, cfg=None, sessao=None, mistura=None, lm=None,
               **kw) -> Treinador:
    return Treinador(lm if lm is not None else _modelo(), mistura or _mistura(amb),
                     cfg or _cfg(), saida=saida, sessao=sessao or _sessao(),
                     dir_base=amb["base"], **kw)


class Relogio:
    """Um relógio que só anda quando o teste manda: o prazo vira determinístico."""

    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _com_relogio(t: Treinador, relogio: Relogio, dt: float) -> Treinador:
    """Cada passo de otimizador "leva" `dt` segundos; o resto do laço, zero."""
    original = t._passo

    def passo(n):
        r = original(n)
        relogio.t += dt
        return r

    t._passo = passo
    return t


def _relogio_completo(t: Treinador, relogio: Relogio, passo: float,
                      gravacao: float | list[float], validacao: float) -> Treinador:
    """Como `_com_relogio`, e o relógio anda também DENTRO da gravação e da validação.

    `gravacao`: os segundos de cada gravação de checkpoint, em ordem (a última se
    repete), ou um valor fixo. O treinador mede os dois tempos com o próprio relógio.
    """
    _com_relogio(t, relogio, passo)
    fila = list(gravacao) if isinstance(gravacao, list) else [gravacao]
    salvar = t._salvar_pesos_completos

    def salvar_pesos(caminho):
        salvar(caminho)
        relogio.t += fila.pop(0) if len(fila) > 1 else fila[0]

    avaliar = t.modelo.eval

    def eval_():
        relogio.t += validacao
        return avaliar()

    t._salvar_pesos_completos = salvar_pesos
    t.modelo.eval = eval_
    return t


def _injetar(t: Treinador, fatores: dict[int, float]) -> None:
    """Multiplica a perda (e com ela o gradiente) nos passos dados."""
    original = t.modelo.forward

    def forward(entrada, alvos):
        s, n = original(entrada, alvos)
        f = fatores.get(t.passo)
        return (s * f if f is not None else s), n

    t.modelo.forward = forward


def _log(saida: Path, tipo: str | None = None) -> list[dict]:
    linhas = [json.loads(x) for x in
              (saida / laco.NOME_LOG).read_text(encoding="utf-8").splitlines()]
    return [x for x in linhas if tipo is None or x["tipo"] == tipo]


def _estado(saida: Path) -> dict:
    return json.loads((saida / laco.NOME_ESTADO).read_text(encoding="utf-8"))


def _pesos(pasta: Path) -> dict:
    from safetensors.torch import load_file

    return load_file(str(pasta / laco.NOME_PESOS))


def _hashes(pasta: Path) -> dict[str, str]:
    return {p.relative_to(pasta).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(pasta.rglob("*")) if p.is_file()}


# ── peças puras ─────────────────────────────────────────────────────────────


def test_doctests_do_laco():
    falhas, testados = doctest.testmod(laco)
    assert testados > 0 and falhas == 0


@pytest.mark.parametrize("projecao_fp32", [False, True])
@pytest.mark.parametrize("com_vies", [False, True])
def test_a_perda_em_blocos_e_a_ingenua_tem_o_mesmo_valor_e_gradiente(projecao_fp32,
                                                                       com_vies):
    g = torch.Generator().manual_seed(0)
    h = torch.randn(2, 37, 16, generator=g).requires_grad_()
    w = (torch.randn(50, 16, generator=g) * 0.5).requires_grad_()
    vies = torch.randn(50, generator=g).requires_grad_() if com_vies else None
    alvos = torch.randint(0, 50, (2, 37), generator=g)
    alvos[0, :5] = -100
    alvos[1, -3:] = -100
    folhas = [h, w] + ([vies] if com_vies else [])

    s, n = perda_em_blocos(h, w, alvos, bloco=8, projecao_fp32=projecao_fp32, vies=vies)
    assert s.dtype == torch.float32 and int(n) == int((alvos != -100).sum())
    s.backward()
    grads = [x.grad.clone() for x in folhas]
    for x in folhas:
        x.grad = None
    ingenua = F.cross_entropy(F.linear(h, w, vies).float().reshape(-1, 50),
                              alvos.reshape(-1), reduction="sum", ignore_index=-100)
    ingenua.backward()
    torch.testing.assert_close(s, ingenua, rtol=1e-5, atol=1e-5)
    for gb, x in zip(grads, folhas, strict=True):
        torch.testing.assert_close(gb, x.grad, rtol=1e-5, atol=1e-5)


def test_o_modelo_com_perda_bate_com_os_logits_do_transformers():
    lm = _modelo().eval()
    x = torch.randint(2, VOCAB, (2, L + 1), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        s, n = ModeloComPerda(lm, bloco_perda=5)(x[:, :-1], x[:, 1:])
        logits = lm(input_ids=x[:, :-1]).logits.float()
    ref = F.cross_entropy(logits.reshape(-1, VOCAB), x[:, 1:].reshape(-1), reduction="sum")
    torch.testing.assert_close(s, ref, rtol=1e-5, atol=1e-5)
    assert int(n) == 2 * L


def test_o_checkpoint_de_ativacoes_nao_muda_o_gradiente():
    a, b = _modelo(), _modelo()
    b.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    x = torch.randint(2, VOCAB, (2, L + 1), generator=torch.Generator().manual_seed(2))
    for m in (a, b):
        m.train()
        s, _ = ModeloComPerda(m, bloco_perda=5)(x[:, :-1], x[:, 1:])
        s.backward()
    for (na, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        torch.testing.assert_close(pa.grad, pb.grad, rtol=1e-6, atol=1e-7, msg=na)


def test_normas_e_vieses_ficam_sem_decaimento():
    nucleo = ModeloComPerda(_modelo())
    sem = nomes_sem_decaimento(nucleo)
    assert {"lm.model.norm.weight", "lm.model.layers.0.input_layernorm.weight",
            "lm.model.layers.1.self_attn.q_norm.weight"} <= sem
    assert "lm.model.embed_tokens.weight" not in sem
    com, sem_g = grupos_de_parametros(nucleo, sem, 0.1)
    assert com["weight_decay"] == 0.1 and sem_g["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in com["params"]) and all(p.ndim == 1 for p in sem_g["params"])
    # O embedding amarrado à cabeça entra UMA vez.
    assert len(com["params"]) + len(sem_g["params"]) == len(list(nucleo.parameters()))
    assert nome_limpo("_fsdp_wrapped_module.lm.model.layers.0._fsdp_wrapped_module."
                      "mlp.up_proj.weight") == "lm.model.layers.0.mlp.up_proj.weight"


def test_precisao_e_otimizador():
    assert escolher_precisao("cpu", False) == escolher_precisao("cpu", True) == "fp32"
    assert escolher_precisao("cuda", True) == "bf16"
    assert escolher_precisao("cuda", False) == "fp16"
    with pytest.raises(ValueError):
        _cfg(otimizador="sgd")
    with pytest.raises(ValueError):
        _cfg(agenda="linear")
    nucleo = ModeloComPerda(_modelo())
    grupos = grupos_de_parametros(nucleo, nomes_sem_decaimento(nucleo), 0.1)
    opt = construir_otimizador(grupos, _cfg())
    assert opt.defaults["betas"] == (0.9, 0.95) and opt.defaults["eps"] == 1e-8
    if importlib.util.find_spec("bitsandbytes") is None:
        with pytest.raises(laco.SemBitsandbytes, match="bitsandbytes") as e:
            construir_otimizador(grupos, _cfg(otimizador="adamw8bit"))
        assert "6,9 GB" in str(e.value) and isinstance(e.value, RuntimeError)


def test_a_retencao_mantem_os_ultimos_e_um_por_marco():
    assert checkpoints_retidos(range(21), 20, 2, 0.25) == {5, 10, 15, 19, 20}
    assert checkpoints_retidos([3, 7], 20, 1, None) == {7}
    assert checkpoints_retidos([], 20, 2, 0.1) == set()
    assert checkpoints_retidos([0, 4, 8, 12], 1000, 3, 0.1) == {4, 8, 12}
    # O padrão é o do DOC-08 §7.1: os 3 últimos + 1 a cada 10% do treino.
    padrao = ConfigSessao()
    assert (padrao.retencao_ultimos, padrao.retencao_marcos_frac) == (3, 0.10)
    assert checkpoints_retidos(range(0, 101, 5), 100, padrao.retencao_ultimos,
                               padrao.retencao_marcos_frac) == {
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 95}


def test_checkpoint_incompleto_nao_conta(tmp_path):
    d = tmp_path / "checkpoints"
    for nome, completo in (("passo-00000002", True), ("passo-00000004", False),
                           (".tmp-passo-00000006", True), (".old-passo-00000005", True),
                           (".old-passo-00000002", True)):
        (d / nome).mkdir(parents=True)
        if completo:
            (d / nome / laco.NOME_ESTADO).write_text("{}", encoding="utf-8")
    achados = [(p, x.name) for p, x in listar_checkpoints(d)]
    # O `.old-` só vale quando o novo não existe: é o que sobra de uma queda na troca.
    assert achados == [(2, "passo-00000002"), (5, ".old-passo-00000005")]
    assert ultimo_checkpoint(d).name == ".old-passo-00000005"
    assert listar_checkpoints(tmp_path / "nao_existe") == []


# ── o laço ──────────────────────────────────────────────────────────────────


def test_a_perda_cai_e_o_treino_conclui_com_o_modelo_exportado(ambiente, tmp_path):
    from transformers import Qwen3ForCausalLM

    saida = tmp_path / "run"
    t = _treinador(ambiente, saida, cfg=_cfg(total_passos=40, lr_pico=2e-2,
                                             passos_validacao=20),
                   sessao=_sessao(exportar_ao_concluir=True))
    r = t.treinar()
    assert (r.situacao, r.codigo_de_saida, r.passo) == ("concluido", 0, 40)
    perdas = [x["perda"] for x in _log(saida, "passo")]
    assert len(perdas) == 40
    assert np.mean(perdas[-5:]) < np.mean(perdas[:5]) - 0.5, perdas
    val = _log(saida, "validacao")
    assert [v["passo"] for v in val] == [0, 20, 40]
    assert set(val[0]["perda_por_fonte"]) == {"a", "b"}
    assert val[-1]["perda_por_fonte"]["a"] < val[0]["perda_por_fonte"]["a"]
    passo = _log(saida, "passo")[-1]
    assert passo["norma_pesos"] > 0 and passo["tempo_passo_s"] > 0
    assert passo["fichas_por_s"] == pytest.approx(4 * L / passo["tempo_passo_s"])
    assert set(passo["epocas_por_fonte"]) == {"a", "b"}
    est = _estado(saida)
    assert est["situacao"] == "concluido" and est["passo"] == 40
    assert est["fichas"] == 40 * 4 * L == sum(est["fichas_por_fonte"].values())
    # O modelo final carrega no `transformers` e é o que foi treinado.
    final = Qwen3ForCausalLM.from_pretrained(str(saida / laco.DIR_MODELO_FINAL),
                                             local_files_only=True, dtype=torch.float32)
    sd = t.lm.state_dict()
    for k, v in final.state_dict().items():
        assert torch.equal(v, sd[k]), k
    pasta = saida / laco.DIR_MODELO_FINAL
    assert (pasta / "tokenizer.json").read_bytes() == (ambiente["base"] /
                                                       "tokenizer.json").read_bytes()
    assert json.loads((pasta / "config.json").read_text(encoding="utf-8"))["dtype"] == "float32"
    origem = json.loads((pasta / "origem.json").read_text(encoding="utf-8"))
    assert origem["passo"] == 40 and origem["mensuravel_no_g2"] is False


@pytest.mark.parametrize("ativacoes", [False, True], ids=["sem_ckpt_ativ", "com_ckpt_ativ"])
def test_parar_no_prazo_e_retomar_da_os_mesmos_pesos_bit_a_bit(ambiente, tmp_path,
                                                              ativacoes):
    """O teste obrigatório: N seguidos == (k, parada no prazo, retomada até N)."""
    N = 12
    cfg = _cfg(total_passos=N, passos_validacao=4, checkpoint_ativacoes=ativacoes)
    corrido = tmp_path / "corrido"
    assert _treinador(ambiente, corrido, cfg=cfg).treinar().situacao == "concluido"

    partido = tmp_path / "partido"
    rel = Relogio()
    t = _com_relogio(_treinador(ambiente, partido, cfg=cfg, sessao=_sessao(prazo_s=55.0),
                                relogio=rel), rel, 10.0)
    r = t.treinar()
    # Passos de 10 s, fator 1,5, prazo 55 s: o quinto passo começa em 40 s e o sexto
    # já não caberia (50 + 15 > 55).
    assert (r.situacao, r.codigo_de_saida, r.passo) == ("parou_no_prazo", 0, 5)
    assert rel.t <= t.limite
    est = _estado(partido)
    assert est["situacao"] == "parou_no_prazo" and est["passo"] == 5
    assert est["ultimo_checkpoint"].endswith("passo-00000005")
    assert _log(partido)[-1]["tipo"] == "fim_da_sessao"

    r2 = _treinador(ambiente, partido, cfg=cfg, retomar_de=partido).treinar()
    assert (r2.situacao, r2.passo) == ("concluido", N)

    p1 = _pesos(ultimo_checkpoint(corrido / laco.DIR_CHECKPOINTS))
    p2 = _pesos(ultimo_checkpoint(partido / laco.DIR_CHECKPOINTS))
    assert p1.keys() == p2.keys()
    for k in p1:
        assert torch.equal(p1[k], p2[k]), f"{k} difere depois da retomada"
    o1 = torch.load(ultimo_checkpoint(corrido / laco.DIR_CHECKPOINTS) / "otimizador.pt",
                    weights_only=False)
    o2 = torch.load(ultimo_checkpoint(partido / laco.DIR_CHECKPOINTS) / "otimizador.pt",
                    weights_only=False)
    assert o1["state"].keys() == o2["state"].keys()
    for i in o1["state"]:
        for k, v in o1["state"][i].items():
            assert torch.equal(v, o2["state"][i][k]), (i, k)
    chave = ("passo", "perda", "norma_grad", "norma_pesos", "lr")
    seq1 = [tuple(x[c] for c in chave) for x in _log(corrido, "passo")]
    seq2 = [tuple(x[c] for c in chave) for x in _log(partido, "passo")]
    assert seq1 == seq2 and len(seq1) == N
    v1 = [(v["passo"], v["perda_por_fonte"]) for v in _log(corrido, "validacao")]
    v2 = [(v["passo"], v["perda_por_fonte"]) for v in _log(partido, "validacao")]
    assert v1 == v2 and [p for p, _ in v1] == [0, 4, 8, 12]
    assert _estado(corrido)["fichas_por_fonte"] == _estado(partido)["fichas_por_fonte"]

    # O manifesto da execução guarda a cadeia de sessões e os hashes.
    ex = json.loads((partido / laco.NOME_EXECUCAO).read_text(encoding="utf-8"))
    assert [s["situacao"] for s in ex["sessoes"]] == ["parou_no_prazo", "concluido"]
    assert ex["sessoes"][1]["retomado_de"]["passo"] == 5
    assert ex["sessoes"][1]["passo_inicial"] == 5 and ex["sessoes"][1]["passo_final"] == N
    assert ex["hash_configuracao"] == cfg.hash()
    assert ex["hash_dados"] == _mistura(ambiente).hash() == ex["dados"]["hash"]
    assert ex["base"]["sha256_config"] == hashlib.sha256(
        (ambiente["base"] / "config.json").read_bytes()).hexdigest()
    assert ex["agenda"]["total_passos"] == N and ex["mensuravel_no_g2"] is False
    assert ex["sessoes"][0]["git_sha"] == "teste"


def test_retomar_de_uma_pasta_so_de_leitura_grava_noutra(ambiente, tmp_path):
    """O caso do Kaggle: a saída da sessão anterior volta como entrada só de leitura."""
    N = 8
    cfg = _cfg(total_passos=N)
    corrido = tmp_path / "corrido"
    _treinador(ambiente, corrido, cfg=cfg).treinar()
    s1 = tmp_path / "sessao1"
    rel = Relogio()
    _com_relogio(_treinador(ambiente, s1, cfg=cfg, sessao=_sessao(prazo_s=35.0),
                            relogio=rel), rel, 10.0).treinar()
    antes = _hashes(s1)
    arquivos = [p for p in s1.rglob("*") if p.is_file()]
    for p in arquivos:
        os.chmod(p, stat.S_IREAD)
    try:
        s2 = tmp_path / "sessao2"
        r = _treinador(ambiente, s2, cfg=cfg, retomar_de=s1).treinar()
    finally:
        for p in arquivos:
            os.chmod(p, stat.S_IREAD | stat.S_IWRITE)
    assert r.situacao == "concluido" and _hashes(s1) == antes
    p1 = _pesos(ultimo_checkpoint(corrido / laco.DIR_CHECKPOINTS))
    p2 = _pesos(ultimo_checkpoint(s2 / laco.DIR_CHECKPOINTS))
    assert all(torch.equal(p1[k], p2[k]) for k in p1)
    ex = json.loads((s2 / laco.NOME_EXECUCAO).read_text(encoding="utf-8"))
    assert [s["situacao"] for s in ex["sessoes"]] == ["parou_no_prazo", "concluido"]
    assert ex["sessoes"][1]["retomado_de"]["mesma_pasta"] is False
    # Gravar por cima de uma pasta que já tem checkpoints próprios é recusado.
    with pytest.raises(SystemExit, match="já tem checkpoints"):
        _treinador(ambiente, s2, cfg=cfg, retomar_de=s1)


def test_o_prazo_absoluto_tambem_para(ambiente, tmp_path):
    rel, parede = Relogio(1000.0), Relogio(1.7e9)
    t = _com_relogio(_treinador(ambiente, tmp_path / "abs", sessao=_sessao(
        prazo_ate=1.7e9 + 55.0), relogio=rel, relogio_parede=parede), rel, 10.0)
    r = t.treinar()
    assert (r.situacao, r.passo) == ("parou_no_prazo", 5)
    # Os dois prazos juntos: vale o mais cedo.
    rel2 = Relogio(1000.0)
    t2 = _com_relogio(_treinador(ambiente, tmp_path / "dois", sessao=_sessao(
        prazo_s=35.0, prazo_ate=1.7e9 + 55.0), relogio=rel2, relogio_parede=parede),
        rel2, 10.0)
    assert t2.treinar().passo == 3


def test_um_pico_volta_ao_checkpoint_pula_a_janela_e_reduz_a_lr(ambiente, tmp_path):
    saida = tmp_path / "pico"
    rel = Relogio()
    t = _treinador(ambiente, saida, cfg=_cfg(total_passos=24, lr_pico=1e-3,
                                             frac_aquecimento=0.05),
                   cfg_spike=ConfigSpike(janela=10, minimo_para_julgar=5,
                                         passos_lr_reduzida=4),
                   sessao=_sessao(intervalo_checkpoint_s=3.5, retencao_ultimos=10),
                   relogio=rel)
    _com_relogio(t, rel, 1.0)  # um checkpoint a cada 4 passos: 4, 8, ...
    _injetar(t, {10: 1000.0})
    voltou = {}
    original = t._voltar

    def voltar(p):
        ok = original(p)
        voltou["pesos"] = {k: v.clone() for k, v in t.lm.state_dict().items()}
        return ok

    t._voltar = voltar
    r = t.treinar()
    assert r.situacao == "concluido"
    assert [p["passo"] for p in _log(saida, "pico")] == [10]
    volta = _log(saida, "volta")[0]
    assert (volta["passo_do_pico"], volta["passo_do_checkpoint"], volta["proximo_passo"]) \
        == (10, 8, 11)
    # Os pesos voltaram EXATAMENTE aos do checkpoint do passo 8.
    ck = _pesos(saida / laco.DIR_CHECKPOINTS / "passo-00000008")
    assert all(torch.equal(voltou["pesos"][k], ck[k]) for k in ck)
    # LR × 0,5 por 4 passos depois do pico (passos 11 a 14), e de volta no 15.
    por_passo = {x["passo"]: x for x in _log(saida, "passo")}
    for p in range(11, 15):
        assert por_passo[p]["fator_lr"] == 0.5
        assert por_passo[p]["lr"] == pytest.approx(t.agenda.lr(p) * 0.5, rel=1e-12)
    assert por_passo[15]["fator_lr"] == 1.0
    assert t.janelas_puladas == [[8, 10]] and t.voltas == 1
    # As fichas dos passos 8 a 10 foram descartadas com a volta.
    m = t.mistura
    contas = sum(m.contagem_do_passo(p) for p in [*range(8), *range(11, 24)]) * L
    assert _estado(saida)["fichas_por_fonte"] == {"a": int(contas[0]), "b": int(contas[1])}
    assert _estado(saida)["voltas"] == 1 and _estado(saida)["picos"] == 1


def test_tres_picos_param_o_treino(ambiente, tmp_path):
    saida = tmp_path / "picos"
    rel = Relogio()
    t = _treinador(ambiente, saida, cfg=_cfg(total_passos=24, lr_pico=1e-3,
                                             frac_aquecimento=0.05),
                   cfg_spike=ConfigSpike(janela=10, minimo_para_julgar=5,
                                         passos_lr_reduzida=4),
                   sessao=_sessao(intervalo_checkpoint_s=3.5, retencao_ultimos=10),
                   relogio=rel)
    _com_relogio(t, rel, 1.0)
    _injetar(t, {10: 1000.0, 12: 1000.0, 14: 1000.0})
    r = t.treinar()
    assert (r.situacao, r.codigo_de_saida) == ("parado_por_picos", 3)
    picos = _log(saida, "pico")
    assert [p["passo"] for p in picos] == [10, 12, 14] and picos[-1]["exigir_humano"]
    est = _estado(saida)
    assert est["situacao"] == "parado_por_picos" and est["codigo_de_saida"] == 3
    assert est["ultimo_checkpoint"] is not None


def test_perda_nao_finita_pula_o_passo_e_k_seguidas_param(ambiente, tmp_path):
    t = _treinador(ambiente, tmp_path / "um", cfg=_cfg(total_passos=8))
    _injetar(t, {3: float("nan")})
    fotos = {}
    original = t._passo

    def passo(n):
        antes = {k: v.clone() for k, v in t.lm.state_dict().items()}
        r = original(n)
        if n == 3:
            fotos["antes"] = antes
            fotos["depois"] = {k: v.clone() for k, v in t.lm.state_dict().items()}
        return r

    t._passo = passo
    r = t.treinar()
    assert r.situacao == "concluido"
    assert all(torch.equal(fotos["antes"][k], fotos["depois"][k]) for k in fotos["antes"])
    assert [x["passo"] for x in _log(tmp_path / "um", "nao_finita")] == [3]
    assert 3 not in {x["passo"] for x in _log(tmp_path / "um", "passo")}
    assert _estado(tmp_path / "um")["nao_finitas"] == 1

    t2 = _treinador(ambiente, tmp_path / "k", cfg=_cfg(total_passos=10,
                                                       max_nao_finitas_seguidas=3))
    _injetar(t2, {p: float("inf") for p in range(4, 10)})
    r2 = t2.treinar()
    assert (r2.situacao, r2.codigo_de_saida, r2.passo) == (
        "parado_por_perda_nao_finita", 4, 6)
    assert _estado(tmp_path / "k")["situacao"] == "parado_por_perda_nao_finita"


def test_a_retencao_no_disco(ambiente, tmp_path):
    a = tmp_path / "marcos"
    _treinador(ambiente, a, cfg=_cfg(total_passos=20), sessao=_sessao(
        intervalo_checkpoint_s=0.0, retencao_ultimos=2, retencao_marcos_frac=0.25)).treinar()
    assert [p for p, _ in listar_checkpoints(a / laco.DIR_CHECKPOINTS)] == [5, 10, 15, 19, 20]
    b = tmp_path / "kaggle"
    _treinador(ambiente, b, cfg=_cfg(total_passos=6), sessao=_sessao(
        intervalo_checkpoint_s=0.0, retencao_ultimos=1, liberar_antes_de_gravar=True)
    ).treinar()
    assert [p for p, _ in listar_checkpoints(b / laco.DIR_CHECKPOINTS)] == [6]
    assert sorted(x.name for x in (b / laco.DIR_CHECKPOINTS).iterdir()) == ["passo-00000006"]


def test_uma_queda_no_meio_da_gravacao_nao_estraga_o_ultimo_checkpoint(ambiente, tmp_path,
                                                                       monkeypatch):
    saida = tmp_path / "queda"
    cfg = _cfg(total_passos=6)
    sessao = _sessao(intervalo_checkpoint_s=0.0, retencao_ultimos=10)
    t = _treinador(ambiente, saida, cfg=cfg, sessao=sessao)
    salvar = torch.save

    def salvar_com_falha(obj, f, *a, **k):
        if "otimizador" in str(f) and t.passo == 3:
            raise OSError("disco cheio (simulado)")
        return salvar(obj, f, *a, **k)

    monkeypatch.setattr(torch, "save", salvar_com_falha)
    with pytest.raises(OSError, match="simulado"):
        t.treinar()
    monkeypatch.setattr(torch, "save", salvar)
    cks = saida / laco.DIR_CHECKPOINTS
    assert [p for p, _ in listar_checkpoints(cks)] == [0, 1, 2]
    assert (cks / ".tmp-passo-00000003").exists()
    r = _treinador(ambiente, saida, cfg=cfg, sessao=sessao, retomar_de=saida).treinar()
    assert r.situacao == "concluido"
    assert not [x for x in cks.iterdir() if x.name.startswith(".")]


@pytest.mark.parametrize("intervalo_da_terceira", [0.0, 1e9])
def test_no_modo_do_piloto_a_retomada_na_mesma_pasta_nao_apaga_a_origem(
        ambiente, tmp_path, monkeypatch, caplog, intervalo_da_terceira):
    """Retenção 1, liberar ligado, `--retomar` na mesma pasta, queda na 1ª gravação.

    Antes, a sessão retomada apagava o checkpoint de onde partiu para abrir espaço, e
    a queda deixava a pasta sem checkpoint nenhum: o treino inteiro perdido.

    Com `intervalo_da_terceira` = 1e9, a 3ª sessão só grava no fim (passo 8), e não de
    novo no passo 4 da queda: o `.tmp-passo-00000004` que sobrou tem de sair assim mesmo.
    """
    N = 8
    cfg = _cfg(total_passos=N)
    corrido = tmp_path / "corrido"
    _treinador(ambiente, corrido, cfg=cfg).treinar()
    piloto = {"retencao_ultimos": 1, "retencao_marcos_frac": None,
              "liberar_antes_de_gravar": True}
    saida = tmp_path / "piloto"
    cks = saida / laco.DIR_CHECKPOINTS
    rel = Relogio()
    r1 = _com_relogio(_treinador(ambiente, saida, cfg=cfg, relogio=rel, sessao=_sessao(
        prazo_s=35.0, **piloto)), rel, 10.0).treinar()
    assert (r1.situacao, r1.passo) == ("parou_no_prazo", 3)
    assert [p for p, _ in listar_checkpoints(cks)] == [3]

    with caplog.at_level(logging.WARNING):
        t2 = _treinador(ambiente, saida, cfg=cfg, retomar_de=saida,
                        sessao=_sessao(intervalo_checkpoint_s=0.0, **piloto))
    assert "primeiro checkpoint completo" in caplog.text
    salvar = torch.save

    def salvar_com_falha(obj, f, *a, **k):
        if "otimizador" in str(f) and t2.passo == 4:
            raise OSError("sessão morta no meio da gravação (simulado)")
        return salvar(obj, f, *a, **k)

    monkeypatch.setattr(torch, "save", salvar_com_falha)
    with pytest.raises(OSError, match="simulado"):
        t2.treinar()
    monkeypatch.setattr(torch, "save", salvar)
    # A origem continua; o checkpoint pela metade não conta.
    assert [p for p, _ in listar_checkpoints(cks)] == [3]
    assert (cks / ".tmp-passo-00000004").exists()

    r3 = _treinador(ambiente, saida, cfg=cfg, retomar_de=saida,
                    sessao=_sessao(intervalo_checkpoint_s=intervalo_da_terceira,
                                   **piloto)).treinar()
    assert (r3.situacao, r3.passo) == ("concluido", N)
    # Depois do primeiro checkpoint completo da sessão, a retenção volta a valer.
    assert sorted(x.name for x in cks.iterdir()) == ["passo-00000008"]
    p1 = _pesos(corrido / laco.DIR_CHECKPOINTS / "passo-00000008")
    p2 = _pesos(cks / "passo-00000008")
    assert all(torch.equal(p1[k], p2[k]) for k in p1)


def test_passo_nao_finito_e_volta_de_pico_passam_pelas_checagens(ambiente, tmp_path):
    """Os três cenários do revisor: validação e checkpoint não dependem do desfecho."""
    # (a) A volta de um pico no passo 10 pula para o 11, que é passo de validação.
    a = tmp_path / "a"
    rel = Relogio()
    t = _treinador(ambiente, a, cfg=_cfg(total_passos=24, lr_pico=1e-3,
                                         frac_aquecimento=0.05, passos_validacao=11),
                   cfg_spike=ConfigSpike(janela=10, minimo_para_julgar=5,
                                         passos_lr_reduzida=4),
                   sessao=_sessao(intervalo_checkpoint_s=3.5, retencao_ultimos=10),
                   relogio=rel)
    _com_relogio(t, rel, 1.0)
    _injetar(t, {10: 1000.0})
    assert t.treinar().situacao == "concluido"
    assert [v["proximo_passo"] for v in _log(a, "volta")] == [11]
    assert [v["passo"] for v in _log(a, "validacao")] == [0, 11, 22, 24]

    # (b) Um passo não finito no 3: a validação e o checkpoint do passo 4 acontecem.
    b = tmp_path / "b"
    t = _treinador(ambiente, b, cfg=_cfg(total_passos=8, passos_validacao=4),
                   sessao=_sessao(intervalo_checkpoint_s=0.0, retencao_ultimos=10))
    _injetar(t, {3: float("nan")})
    assert t.treinar().situacao == "concluido"
    assert [x["passo"] for x in _log(b, "nao_finita")] == [3]
    assert [v["passo"] for v in _log(b, "validacao")] == [0, 4, 8]
    assert [p for p, _ in listar_checkpoints(b / laco.DIR_CHECKPOINTS)] == list(range(9))

    # (c) O ÚLTIMO passo é não finito: o modelo concluído é validado, uma vez só.
    c = tmp_path / "c"
    t = _treinador(ambiente, c, cfg=_cfg(total_passos=8, passos_validacao=4),
                   sessao=_sessao(exportar_ao_concluir=True))
    _injetar(t, {7: float("nan")})
    r = t.treinar()
    assert (r.situacao, r.passo) == ("concluido", 8)
    assert [x["passo"] for x in _log(c, "nao_finita")] == [7]
    assert [v["passo"] for v in _log(c, "validacao")] == [0, 4, 8]
    est = json.loads((ultimo_checkpoint(c / laco.DIR_CHECKPOINTS) / laco.NOME_ESTADO)
                     .read_text(encoding="utf-8"))
    assert est["passo"] == 8 and est["passo_da_ultima_validacao"] == 8
    # Retomar a execução concluída não valida de novo.
    _treinador(ambiente, c, cfg=_cfg(total_passos=8, passos_validacao=4),
               retomar_de=c).treinar()
    assert [v["passo"] for v in _log(c, "validacao")] == [0, 4, 8]


def test_com_pico_a_trajetoria_depende_dos_checkpoints_existentes(ambiente, tmp_path):
    """A igualdade bit a bit da retomada vale SEM picos (docstring do módulo).

    O pico volta ao último checkpoint no disco: corrido, o do passo 0; partido no
    passo 5, o do 5. A janela pulada fica registrada e os pesos finais diferem.
    """
    cfg = _cfg(total_passos=16, lr_pico=1e-3, frac_aquecimento=0.05)
    spike = ConfigSpike(janela=10, minimo_para_julgar=5, passos_lr_reduzida=4)
    corrido = tmp_path / "corrido"
    t = _treinador(ambiente, corrido, cfg=cfg, cfg_spike=spike)
    _injetar(t, {10: 1000.0})
    assert t.treinar().situacao == "concluido"
    assert t.janelas_puladas == [[0, 10]]

    partido = tmp_path / "partido"
    rel = Relogio()
    r1 = _com_relogio(_treinador(ambiente, partido, cfg=cfg, cfg_spike=spike,
                                 sessao=_sessao(prazo_s=55.0), relogio=rel),
                      rel, 10.0).treinar()
    assert (r1.situacao, r1.passo) == ("parou_no_prazo", 5)
    t2 = _treinador(ambiente, partido, cfg=cfg, cfg_spike=spike, retomar_de=partido)
    _injetar(t2, {10: 1000.0})
    assert t2.treinar().situacao == "concluido"
    assert t2.janelas_puladas == [[5, 10]]
    assert [v["passo_do_checkpoint"] for v in _log(partido, "volta")] == [5]
    assert _estado(partido)["janelas_puladas"] == [[5, 10]]
    final = json.loads((ultimo_checkpoint(partido / laco.DIR_CHECKPOINTS) /
                        laco.NOME_ESTADO).read_text(encoding="utf-8"))
    assert final["janelas_puladas"] == [[5, 10]]
    p1 = _pesos(ultimo_checkpoint(corrido / laco.DIR_CHECKPOINTS))
    p2 = _pesos(ultimo_checkpoint(partido / laco.DIR_CHECKPOINTS))
    assert any(not torch.equal(p1[k], p2[k]) for k in p1)


def test_o_prazo_conta_a_gravacao_e_a_validacao_medidas(ambiente, tmp_path):
    """agora + fator·t_passo + t_extra + t_gravação + margem <= limite, com tempos medidos.

    Passo de 10 s, validação de 30 s a cada 4 passos, fator 1,5, margem 0. O relógio
    anda dentro da gravação e da validação: o treinador mede os dois.
    """
    cfg = _cfg(total_passos=12, passos_validacao=4)
    # (A) Vale a gravação MAIS LENTA da sessão (40 s), não a última (10 s). No passo 4,
    # em 1170 s: 1170 + 15 + 40 = 1225 > 1220 para ali; com a última, 1195, seguiria.
    a = tmp_path / "a"
    rel = Relogio(1000.0)
    t = _relogio_completo(_treinador(ambiente, a, cfg=cfg, relogio=rel, sessao=_sessao(
        prazo_s=220.0, intervalo_checkpoint_s=25.0)), rel, 10.0, [20.0, 40.0, 10.0], 30.0)
    r = t.treinar()
    assert [x["tempo_s"] for x in _log(a, "checkpoint")] == [20.0, 40.0, 10.0]
    assert [v["passo"] for v in _log(a, "validacao")] == [0, 4]
    assert (r.situacao, r.passo) == ("parou_no_prazo", 4)
    assert t._t_gravacao_est() == 40.0 and rel.t == 1170.0 <= t.limite

    # (B) A validação do próximo passo entra na conta: no passo 3, em 1080 s, 1080 + 15
    # + 30 + 20 = 1145 > 1135 para ali, e a gravação do prazo termina em 1100. Sem a
    # validação na conta, o passo 4 terminaria em 1120 e a gravação, em 1140: depois.
    b = tmp_path / "b"
    rel = Relogio(1000.0)
    t = _relogio_completo(_treinador(ambiente, b, cfg=cfg, relogio=rel,
                                     sessao=_sessao(prazo_s=135.0)), rel, 10.0, 20.0, 30.0)
    r = t.treinar()
    assert (r.situacao, r.passo) == ("parou_no_prazo", 3)
    assert rel.t == 1100.0 <= t.limite
    est = json.loads((b / laco.DIR_CHECKPOINTS / "passo-00000003" / laco.NOME_ESTADO)
                     .read_text(encoding="utf-8"))
    assert (est["tempo_de_gravacao_s"], est["tempo_de_validacao_s"],
            est["tempo_de_passo_s"]) == (20.0, 30.0, 10.0)

    # (C) A sessão retomada parte dos tempos GRAVADOS no checkpoint, não das estimativas
    # da config (zero aqui): 2000 + 15 + 30 + 20 = 2065 > 2055, nenhum passo novo. Com
    # qualquer um dos três trocado pela estimativa, o passo 3 caberia.
    n_passos = len(_log(b, "passo"))
    rel = Relogio(2000.0)
    t = _relogio_completo(_treinador(ambiente, b, cfg=cfg, retomar_de=b, relogio=rel,
                                     sessao=_sessao(prazo_s=55.0)), rel, 10.0, 20.0, 30.0)
    assert (t._t_gravacao_est(), t._t_validacao, t._t_passo_anterior) == (20.0, 30.0, 10.0)
    r = t.treinar()
    assert (r.situacao, r.passo) == ("parou_no_prazo", 3)
    assert len(_log(b, "passo")) == n_passos and rel.t == 2000.0


def test_a_retomada_recusa_outra_configuracao_ou_outros_dados(ambiente, tmp_path):
    saida = tmp_path / "base_da_recusa"
    _treinador(ambiente, saida, cfg=_cfg(total_passos=4)).treinar()
    with pytest.raises(SystemExit, match="já tem checkpoints"):
        _treinador(ambiente, saida, cfg=_cfg(total_passos=4))
    with pytest.raises(SystemExit, match="lr_pico"):
        _treinador(ambiente, saida, cfg=_cfg(total_passos=4, lr_pico=1e-4),
                   retomar_de=saida)
    with pytest.raises(SystemExit, match="total_passos"):
        _treinador(ambiente, saida, cfg=_cfg(total_passos=5), retomar_de=saida)
    with pytest.raises(SystemExit, match="outro fluxo"):
        _treinador(ambiente, saida, cfg=_cfg(total_passos=4),
                   mistura=_mistura(ambiente, semente=99), retomar_de=saida)
    # Os campos de observação podem mudar entre sessões.
    t = _treinador(ambiente, saida, cfg=_cfg(total_passos=4, passos_validacao=2,
                                            max_janelas_validacao=2), retomar_de=saida)
    assert t.passo == 4
    with pytest.raises(SystemExit, match="nenhum checkpoint"):
        _treinador(ambiente, tmp_path / "nova", retomar_de=tmp_path / "vazia")


def test_tokenizer_vocabulario_e_eos_tem_de_ser_os_do_modelo(ambiente, tmp_path):
    with pytest.raises(ValueError, match="vocabulário"):
        _treinador(ambiente, tmp_path / "v", lm=_modelo(vocab=32))
    with pytest.raises(ValueError, match="EOS"):
        _treinador(ambiente, tmp_path / "e", lm=_modelo(eos=5))
    outra_base = tmp_path / "outra_base"
    outra_base.mkdir()
    (outra_base / "tokenizer.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="DOC-12"):
        Treinador(_modelo(), _mistura(ambiente), _cfg(), saida=tmp_path / "t",
                  sessao=_sessao(), dir_base=outra_base)


def test_a_validacao_nao_depende_do_micro_lote(ambiente, tmp_path):
    """As vagas que sobram no último micro-lote são preenchidas e não contam."""
    lm = _modelo()
    a = _treinador(ambiente, tmp_path / "a", lm=lm, mistura=_mistura(ambiente, micro_lote=2))
    b = _treinador(ambiente, tmp_path / "b", lm=lm, mistura=_mistura(ambiente, micro_lote=1,
                                                                      acumulacao=4))
    va, vb = a._validar(), b._validar()
    assert va.keys() == vb.keys() == {"a", "b"}
    for k in va:
        assert va[k] == pytest.approx(vb[k], rel=1e-6)


# ── os scripts ──────────────────────────────────────────────────────────────


def _script(nome: str):
    spec = importlib.util.spec_from_file_location(nome, RAIZ / "scripts" / f"{nome}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cfg_do_script(amb) -> dict:
    return {"status": "proposta, não aprovada", "modelo_base": str(amb["base"]),
            "dados": {"raiz": str(amb["fontes"][0].parent),
                      "fontes": {"a": 0.6, "b": 0.4}, "contexto": L, "micro_lote": 2,
                      "acumulacao": 2, "semente": 3, "frac_validacao": 0.05,
                      "bloco_validacao": 2, "amostras_por_rodada": 10, "_nota": "x"},
            "treino": {"fichas_alvo": 6 * 4 * L, "lr_pico": 5e-3, "frac_aquecimento": 0.1,
                       "bloco_perda": 7, "passos_validacao": 3, "max_janelas_validacao": 3},
            "pico": {"janela": 10, "minimo_para_julgar": 5},
            "sessao": {"intervalo_checkpoint_s": 1e9, "estimativa_gravacao_s": 0,
                       "margem_s": 0, "exportar_ao_concluir": False}}


def test_o_script_recusa_a_proposta_treina_e_retoma(ambiente, tmp_path, capsys):
    cfg = _cfg_do_script(ambiente)
    arq = tmp_path / "cfg.json"
    arq.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    mod = _script("treinar_cpt")
    saida = tmp_path / "saida"
    assert mod.main(["--config", str(arq), "--saida", str(saida)]) == 2
    assert not saida.exists()
    args = ["--config", str(arq), "--saida", str(saida), "--aceitar-proposta"]
    assert mod.main([*args, "--prazo-horas", "1"]) == 0
    est = _estado(saida)
    assert (est["situacao"], est["passo"], est["total_passos"]) == ("concluido", 6, 6)
    ex = json.loads((saida / laco.NOME_EXECUCAO).read_text(encoding="utf-8"))
    extra = ex["sessoes"][0]["extra"]
    assert extra["aceitar_proposta"] is True
    assert extra["sha256_config"] == hashlib.sha256(arq.read_bytes()).hexdigest()
    assert ex["sessoes"][0]["prazo"]["prazo_ate"] is not None
    # Retomar uma execução concluída não refaz nada e sai com 0.
    antes = _hashes(saida / laco.DIR_CHECKPOINTS)
    assert mod.main([*args, "--retomar"]) == 0
    assert _hashes(saida / laco.DIR_CHECKPOINTS) == antes
    cfg["treino"]["taxa"] = 1
    arq.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    capsys.readouterr()
    assert mod.main(["--config", str(arq), "--saida", str(tmp_path / "outra"),
                     "--aceitar-proposta", "--prazo-horas", "1"]) == 2
    assert "taxa" in capsys.readouterr().err


def test_o_script_devolve_2_para_toda_recusa(ambiente, tmp_path, capsys):
    """2 = "configuração recusada, não retome"; 1 seria lido como queda e retomado."""
    mod = _script("treinar_cpt")

    def rodar(nome: str, mudar=None, *extra: str, saida: str = "s") -> tuple[int, str]:
        cfg = _cfg_do_script(ambiente)
        if mudar is not None:
            mudar(cfg)
        arq = tmp_path / f"{nome}.json"
        arq.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        capsys.readouterr()
        codigo = mod.main(["--config", str(arq), "--saida", str(tmp_path / saida),
                           "--aceitar-proposta", *extra])
        return codigo, capsys.readouterr().err

    # O prazo: `prazo_s` na config é recusado, não descartado em silêncio.
    codigo, err = rodar("prazo_s", lambda c: c["sessao"].update(prazo_s=1.0),
                        "--prazo-horas", "1", saida="p")
    assert codigo == 2 and "--prazo-horas" in err and not (tmp_path / "p").exists()
    # Sem prazo, com liberar_antes_de_gravar: recusa, a menos de --sem-prazo.
    def liberar(c: dict) -> None:
        c["sessao"].update(liberar_antes_de_gravar=True, retencao_ultimos=1)

    codigo, err = rodar("liberar", liberar, saida="l")
    assert codigo == 2 and "--sem-prazo" in err and not (tmp_path / "l").exists()
    assert rodar("liberar", liberar, "--sem-prazo", saida="l")[0] == 0
    assert _estado(tmp_path / "l")["situacao"] == "concluido"
    # Valores que a própria configuração recusa, e dados ou base que não existem.
    assert rodar("lr", lambda c: c["treino"].update(lr_pico=-1.0), "--sem-prazo")[0] == 2
    assert rodar("fonte", lambda c: c["dados"]["fontes"].update(c=0.1), "--sem-prazo")[0] == 2
    assert rodar("base", lambda c: c.update(modelo_base=str(tmp_path / "nada")),
                 "--sem-prazo")[0] == 2
    # As recusas do Treinador: a retomada de outra configuração (fichas_alvo muda o
    # total de passos), e gravar por cima de uma pasta que já tem checkpoints.
    assert rodar("base_ok", None, "--prazo-horas", "1", saida="r")[0] == 0
    codigo, err = rodar("outro_total",
                        lambda c: c["treino"].update(fichas_alvo=8 * 4 * L),
                        "--retomar", saida="r")
    assert codigo == 2 and "total_passos" in err
    codigo, err = rodar("de_novo", None, "--prazo-horas", "1", saida="r")
    assert codigo == 2 and "já tem checkpoints" in err
    codigo, err = rodar("vazia", None, "--retomar-de", str(tmp_path / "nada"), saida="v")
    assert codigo == 2 and "nenhum checkpoint" in err
    # Tipos JSON errados: recusa (2), e não AttributeError ou TypeError (1).
    for nome, mudar in [("pico_lista", lambda c: c.update(pico=[1])),
                        ("sessao_texto", lambda c: c.update(sessao="abc")),
                        ("treino_lista", lambda c: c.update(treino=[1])),
                        ("dados_lista", lambda c: c.update(dados=[1])),
                        ("base_numero", lambda c: c.update(modelo_base=5)),
                        ("raiz_numero", lambda c: c["dados"].update(raiz=5))]:
        codigo, err = rodar(nome, mudar, "--sem-prazo", saida="t")
        assert codigo == 2 and "RECUSADO" in err, nome
    lista = tmp_path / "lista.json"
    lista.write_text("[1, 2]", encoding="utf-8")
    assert mod.main(["--config", str(lista), "--saida", str(tmp_path / "t"),
                     "--aceitar-proposta", "--sem-prazo"]) == 2
    assert not (tmp_path / "t").exists()


def test_a_config_do_piloto_e_valida_e_e_proposta(tmp_path, capsys):
    from phifm.training.cpt.agenda import Agenda

    mod = _script("treinar_cpt")
    arq = RAIZ / "configs" / "train" / "cpt" / "piloto_1.7b.json"
    cfg = json.loads(arq.read_text(encoding="utf-8"))
    assert cfg["status"] == "proposta, não aprovada"
    dados = {k: v for k, v in cfg["dados"].items() if k not in ("raiz", "fontes")}
    fontes = cfg["dados"]["fontes"]
    assert sum(fontes.values()) == pytest.approx(1.0)
    mistura = mod.construir(ConfigMistura, dados, "dados", fontes=tuple(fontes),
                            pesos=tuple(fontes.values()))
    assert mistura.fichas_por_passo == 131_072
    treino = dict(cfg["treino"])
    treino["total_passos"] = mod.total_de_passos(treino, mistura.fichas_por_passo)
    treino.pop("fichas_alvo")
    c = mod.construir(ConfigCPT, treino, "treino")
    assert c.total_passos == 3815 and c.otimizador == "adamw8bit" and c.lr_pico == 3e-5
    ag = Agenda.planejar(c.total_passos, pico=c.lr_pico, frac_aquecimento=c.frac_aquecimento)
    assert ag.passos_aquecimento == 57 and ag.lr_final() == pytest.approx(3e-6)
    mod.construir(ConfigSpike, cfg["pico"], "pico")
    s = mod.construir(ConfigSessao, cfg["sessao"], "sessao")
    assert s.liberar_antes_de_gravar and s.retencao_ultimos == 1
    assert s.intervalo_checkpoint_s <= 900  # DOC-08 §7.1: a cada <= 15 min
    # Sem --aceitar-proposta, recusa antes de carregar qualquer peso.
    assert mod.main(["--config", str(arq), "--saida", str(tmp_path / "x")]) == 2
    # Com ela e sem prazo, recusa também: o piloto libera o checkpoint antes de gravar.
    capsys.readouterr()
    assert mod.main(["--config", str(arq), "--saida", str(tmp_path / "x"),
                     "--aceitar-proposta"]) == 2
    assert "--sem-prazo" in capsys.readouterr().err and not (tmp_path / "x").exists()


# ── FSDP em dois processos (opcional) ───────────────────────────────────────


def _trabalhador_fsdp(rank: int, mundo: int, store: str, raiz: str, fontes: list[str],
                      base: str, total: int, sessao: str) -> None:
    """Um processo do FSDP, para UMA sessão. No nível do módulo: o `spawn` o importa."""
    import torch.distributed as dist

    if sys.platform == "win32":
        # Ver tests/regression/test_laco_ddp.py: sem isto o gloo trava nesta máquina.
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "Loopback Pseudo-Interface 1")
    dist.init_process_group("gloo", init_method=Path(store).as_uri(), rank=rank,
                            world_size=mundo)
    try:
        torch.set_num_threads(1)
        amb = {"fontes": [Path(f) for f in fontes], "base": Path(base)}
        d = Distribuicao(rank, mundo, rank)
        cfg = _cfg(total_passos=total, passos_validacao=2, checkpoint_ativacoes=True)
        raiz_p = Path(raiz)
        if sessao == "continuo":
            _treinador(amb, raiz_p / "continuo", cfg=cfg, dist=d,
                       sessao=_sessao(exportar_ao_concluir=True)).treinar()
        elif sessao == "prazo":
            rel = Relogio()
            r = _com_relogio(_treinador(amb, raiz_p / "partido", cfg=cfg, dist=d,
                                        sessao=_sessao(prazo_s=35.0), relogio=rel),
                             rel, 10.0).treinar()
            assert r.situacao == "parou_no_prazo" and r.passo == 3, r
        else:
            r = _treinador(amb, raiz_p / "partido", cfg=cfg, dist=d,
                           retomar_de=raiz_p / "partido",
                           sessao=_sessao(exportar_ao_concluir=True)).treinar()
            assert r.situacao == "concluido" and r.passo == total, r
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not FSDP_LIGADO, reason="lento (minutos): PHIFM_TESTE_FSDP=1 para rodar")
def test_fsdp_em_dois_processos_bate_com_um_e_retoma(ambiente, tmp_path, monkeypatch):
    from safetensors.torch import load_file

    # Os filhos escrevem caminhos com "í" no stderr; em cp1252 o pytest não os lê de
    # volta (UnicodeDecodeError ao fechar a captura).
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    N = 6
    um = tmp_path / "um"
    _treinador(ambiente, um, cfg=_cfg(total_passos=N, passos_validacao=2,
                                      checkpoint_ativacoes=True),
               sessao=_sessao(exportar_ao_concluir=True)).treinar()
    # Cada sessão em processos NOVOS, como no Kaggle: foi assim que apareceu a ordem
    # da soma da norma do `clip_grad_norm_` do FSDP (ver `Treinador._recortar`), que
    # num processo só reaproveitado passava por sorte.
    for sessao in ("continuo", "prazo", "retomada"):
        # ⚠️ O `FileStore` não decodifica a URI: o store vai para um diretório ASCII.
        dir_store = Path(tempfile.mkdtemp(prefix="phifm_fsdp_"))
        try:
            torch.multiprocessing.spawn(
                _trabalhador_fsdp,
                args=(2, str(dir_store / "store"), str(tmp_path),
                      [str(f) for f in ambiente["fontes"]], str(ambiente["base"]), N,
                      sessao),
                nprocs=2, join=True)
        finally:
            shutil.rmtree(dir_store, ignore_errors=True)

    ref = load_file(str(um / laco.DIR_MODELO_FINAL / laco.NOME_PESOS))
    finais = {n: load_file(str(tmp_path / n / laco.DIR_MODELO_FINAL / laco.NOME_PESOS))
              for n in ("continuo", "partido")}
    for nome, sd in finais.items():
        assert sd.keys() == ref.keys(), nome
        dif = max(float((sd[k] - ref[k]).abs().max()) for k in ref)
        assert dif < 1e-4, f"{nome}: FSDP difere de um processo em {dif:.2e}"
    # Contínuo e partido no FSDP: o mesmo treino.
    dif_cp = max(float((finais["continuo"][k] - finais["partido"][k]).abs().max())
                 for k in ref)
    assert dif_cp == 0.0, f"a retomada no FSDP mudou os pesos em {dif_cp:.2e}"
    chave = ("passo", "perda", "norma_grad", "norma_pesos", "lr")
    s1 = [tuple(x[c] for c in chave) for x in _log(um, "passo")]
    sc = [tuple(x[c] for c in chave) for x in _log(tmp_path / "continuo", "passo")]
    sp = [tuple(x[c] for c in chave) for x in _log(tmp_path / "partido", "passo")]
    assert sc == sp
    for a, b in zip(s1, sc, strict=True):
        assert a[0] == b[0] and a[4] == b[4]
        assert b[1:4] == pytest.approx(a[1:4], rel=1e-4)
    # O checkpoint do FSDP é por processo; o estado diz o mundo.
    ck = ultimo_checkpoint(tmp_path / "partido" / laco.DIR_CHECKPOINTS)
    nomes = {p.name for p in ck.iterdir()}
    assert {"pesos-rank0.safetensors", "pesos-rank1.safetensors", "otimizador-rank0.pt",
            "otimizador-rank1.pt", "treino-rank0.pt", "treino-rank1.pt"} <= nomes
    assert json.loads((ck / laco.NOME_ESTADO).read_text(encoding="utf-8"))["mundo"] == 2
    v1 = [(v["passo"], v["perda_por_fonte"]) for v in _log(um, "validacao")]
    vc = [(v["passo"], v["perda_por_fonte"]) for v in _log(tmp_path / "continuo",
                                                           "validacao")]
    assert [p for p, _ in v1] == [p for p, _ in vc] == [0, 2, 4, 6]
    vp = [(v["passo"], v["perda_por_fonte"]) for v in _log(tmp_path / "partido",
                                                           "validacao")]
    assert vp == vc
    for (_, a), (_, b) in zip(v1, vc, strict=True):
        assert b == pytest.approx(a, rel=1e-4)
