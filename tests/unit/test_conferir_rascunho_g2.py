"""O conferidor dos números do rascunho do artigo do portão G2 (scripts/conferir_rascunho_g2.py)."""
from __future__ import annotations

import importlib.util
import sys
from fractions import Fraction
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("conferir_rascunho_g2",
                                               RAIZ / "scripts" / "conferir_rascunho_g2.py")
cr = importlib.util.module_from_spec(_spec)
sys.modules["conferir_rascunho_g2"] = cr  # o @dataclass procura o módulo aqui
_spec.loader.exec_module(cr)


def test_formas_escritas():
    assert cr.dec(12.55) == {"12,6"}
    assert cr.dec(11.34) == {"11,3"}
    assert cr.pct(Fraction(7, 56), 0) == {"12", "13"}  # empate exato: as duas formas
    assert cr.pct(Fraction(23, 236)) == {"9,7"}        # a conta exata, não a fração arredondada
    assert cr.pct(0.0975) == {"9,8"}
    assert cr.milhar(1917) == {"1.917"}
    assert cr.truncado(0.86) == {"0,8"}
    assert cr.pct_curto(0) == {"0"}
    assert cr.pct_curto(0.0133) == {"1,3"}
    assert cr.igual({"14"}, {"14"}) == {"14"}
    assert cr.igual({"14"}, {"15"}) == set()


def test_fisher_bilateral():
    assert cr.fisher_bilateral(3, 1, 1, 3) == pytest.approx(0.4857, abs=1e-4)  # a senhora do chá
    assert cr.fisher_bilateral(0, 44, 5, 56) == pytest.approx(0.07286, abs=1e-5)  # o do scipy
    assert cr.fisher_bilateral(8, 14, 33, 60) == pytest.approx(1.0)


def test_molde_com_forma_vazia_nao_casa():
    c = cr.Conferencia("x", "a {} b", [set()])
    assert c.regex() is None
    assert "<divergente>" in c.esperado()


def test_lacre():
    with pytest.raises(ValueError):
        cr.ler("g2_saidas/qualquer.json")


def test_o_rascunho_bate_com_os_agregados():
    total, erros = cr.conferir(cr.RASCUNHO.read_text(encoding="utf-8"))
    assert total > 70
    assert erros == []


@pytest.mark.parametrize(("certo", "errado"), [
    ("(~7,9 pontos)", "(~7,8 pontos)"),
    ("| 1,7B, iteração 1 | UGPhysics | 0/44 (0%) | 5/61 (8%) | 0,07 |",
     "| 1,7B, iteração 1 | UGPhysics | 0/44 (0%) | 5/61 (8%) | 0,04 |"),
    ("| UGPhysics | 5,6% | 13,3% |", "| UGPhysics | 5,6% | 13,0% |"),
    ("+0,23 e +0,28 com a de 13 fichas", "+0,23 e +0,38 com a de 13 fichas"),  # o custo pareado
    ("de 0,005 a 0,23", "de 0,05 a 0,23"),                                     # o probit
    ("(pelo tipo efetivo do corretor, 50%, 33% e 7%)",
     "(pelo tipo efetivo do corretor, 50%, 33% e 9%)"),                         # o contador do dev
    ("6,0% e 7,5% no UG", "6,0% e 7,6% no UG"),                                 # a S2 ≥32 no nulo
])
def test_detecta_um_numero_errado(certo, errado):
    texto = cr.RASCUNHO.read_text(encoding="utf-8")
    assert certo in texto
    _, erros = cr.conferir(texto.replace(certo, errado))
    assert erros


def test_fisher_confere_com_as_contagens_do_dev():
    """Uma linha coerente por dentro, mas com contagens que não são as do dev, falha."""
    texto = cr.RASCUNHO.read_text(encoding="utf-8")
    certo = "| 8B, iteração 1 | UGPhysics | 5/41 (12%) | 8/46 (17%) | 0,56 |"
    p = f"{cr.fisher_bilateral(5, 36, 9, 37):.2f}".replace(".", ",")
    errado = f"| 8B, iteração 1 | UGPhysics | 5/41 (12%) | 9/46 (20%) | {p} |"
    assert certo in texto
    _, erros = cr.conferir(texto.replace(certo, errado))
    assert erros and all("iteração" in e for e in erros)
