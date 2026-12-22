"""As duas listas candidatas da condição 3 do G2.1, montadas pelo contador versionado."""
import importlib.util
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("contar_condicao3", RAIZ / "scripts/contar_condicao3.py")
contar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(contar)

LISTAS = {"suspeitos": {"ugphysics": {"S1": ["u1"], "S2": ["u2", "u3"]},
                        "phybench": {"S2": ["p1"]}},
          "trecho_longo": {"ugphysics": {"S2": ["u3"]}, "scibench": {"S1": ["s1"]}}}


def test_lista_de_13_fichas_usa_as_duas_sondas():
    assert contar.lista_13(LISTAS) == {"phybench": {"S1": [], "S2": ["p1"]},
                                       "ugphysics": {"S1": ["u1"], "S2": ["u2", "u3"]}}


def test_lista_hibrida_usa_s1_de_13_e_s2_de_32():
    assert contar.lista_hibrida(LISTAS) == {
        "phybench": {"S1": [], "S2": []}, "scibench": {"S1": [], "S2": []},
        "ugphysics": {"S1": ["u1"], "S2": ["u3"]}}
