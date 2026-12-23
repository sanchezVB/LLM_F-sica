"""O contador das sondas do dev (scripts/contar_sondas_dev.py): as contagens do §4.2 do rascunho."""
import importlib.util
import json
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("contar_sondas_dev", RAIZ / "scripts/contar_sondas_dev.py")
dev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dev)


def test_s2_se_aplica_com_resto_de_13_fichas():
    # 22 fichas: mostra round(8,8) = 9 e sobram 13; 21: mostra 8 e sobram 13; 20: sobram 12
    assert dev.resto_da_solucao(22) == 13 and dev.s2_aplica(22)
    assert dev.resto_da_solucao(21) == 13 and dev.s2_aplica(21)
    assert dev.resto_da_solucao(20) == 12 and not dev.s2_aplica(20)
    assert not dev.s2_aplica(0)


def test_tercis_desempatam_pelo_id_e_o_ultimo_leva_a_sobra():
    restos = {"b": 5, "a": 5, "c": 1, "d": 9, "e": 7, "f": 3, "g": 9}
    assert dev.tercis(restos) == [["c", "f"], ["a", "b"], ["e", "d", "g"]]


def test_por_tipo_junta_os_outros():
    tipos = {"1": "EX", "2": "EX", "3": "NV", "4": "EQ", "5": "TF"}
    assert dev.por_tipo(tipos, {"1", "4"}) == {
        "EX": {"suspeitos": 1, "aplicaveis": 2}, "NV": {"suspeitos": 0, "aplicaveis": 1},
        "outros": {"suspeitos": 1, "aplicaveis": 2}}


def test_acerto_e_comparacao_so_nos_itens_da_rodada():
    v = {"ugphysics|a|0": "pass", "ugphysics|b|0": "fail", "ugphysics|c|0": "inconclusive",
         "olympiadbench|a|0": "fail", "ugphysics|a|1": "fail"}
    ac = dev.acerto_k1(v, "ugphysics")
    assert ac == {"a": True, "b": False, "c": False}
    assert dev.comparar(["a", "b", "c", "z"], {"a", "z"}, ac) == {
        "marcados": {"acertam": 1, "itens": 1}, "nao_marcados": {"acertam": 0, "itens": 2}}


def test_amostra_e_a_mesma_em_qualquer_ordem():
    ids = [f"m/{i}" for i in range(50)]
    assert dev.amostra_ug(ids, 10) == dev.amostra_ug(list(reversed(ids)), 10)


def test_lacre():
    with pytest.raises(ValueError):
        dev.ler("g2_saidas/qualquer.json")


@pytest.mark.skipif(not (RAIZ / "data/raw/benchmarks/ugphysics").exists(),
                    reason="sem o arquivo do UGPhysics, que fica fora do git")
def test_o_arquivo_versionado_e_o_que_o_contador_da():
    gravado = json.loads(dev.SAIDA.read_text(encoding="utf-8"))
    assert dev.contar() == gravado
