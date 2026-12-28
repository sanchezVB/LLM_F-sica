"""A agenda de LR do CPT: o aquecimento, o cosseno até o piso e a variante do §5.4.

Pura, sem torch: roda nas duas venvs. Os valores são os do DOC-08 §5.2 (pico 3e-5,
aquecimento 1–2%, cosseno até 10% do pico) e §5.4 (pico→20%→15%→~0).
"""
from __future__ import annotations

import doctest
import json
import math
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from phifm.training.cpt import agenda as modulo_agenda  # noqa: E402
from phifm.training.cpt.agenda import (  # noqa: E402
    Agenda,
    passos_de_aquecimento,
)

PICO = 3e-5


def test_doctests_da_agenda():
    falhas, testados = doctest.testmod(modulo_agenda)
    assert testados > 0 and falhas == 0


def test_passos_de_aquecimento_arredondam_e_nunca_zeram():
    assert passos_de_aquecimento(1000, 0.015) == 15
    assert passos_de_aquecimento(1000, 0.02) == 20
    assert passos_de_aquecimento(3815, 0.015) == 57
    assert passos_de_aquecimento(10, 0.015) == 1
    for ruim in (0.0, -0.01, 0.5):
        with pytest.raises(ValueError):
            passos_de_aquecimento(1000, ruim)
    with pytest.raises(ValueError):
        passos_de_aquecimento(1, 0.015)


def test_o_aquecimento_termina_no_pico():
    ag = Agenda.planejar(1000, pico=PICO, frac_aquecimento=0.015)
    a = ag.passos_aquecimento
    assert a == 15
    assert ag.lr(0) == pytest.approx(PICO / a, rel=1e-12)
    assert ag.lr(a - 1) == pytest.approx(PICO, rel=1e-12)
    # Sobe linear, e o primeiro passo depois do aquecimento já desce.
    subida = [ag.lr(p) for p in range(a)]
    assert all(x < y for x, y in zip(subida, subida[1:], strict=False))
    assert ag.lr(a) < PICO
    assert max(ag.lr(p) for p in range(1000)) == pytest.approx(PICO, rel=1e-12)


def test_o_cosseno_desce_ate_10_por_cento_do_pico_e_fica():
    ag = Agenda.planejar(1000, pico=PICO)
    assert ag.lr(999) == pytest.approx(0.1 * PICO, rel=1e-12)
    assert ag.lr_final() == pytest.approx(0.1 * PICO, rel=1e-12)
    # Depois do plano, a LR fica no valor final (uma sessão que passe do total não
    # pode voltar a subir a LR).
    assert ag.lr(1000) == ag.lr(5000) == ag.lr(999)
    a = ag.passos_aquecimento
    descida = [ag.lr(p) for p in range(a - 1, 1000)]
    assert all(x >= y for x, y in zip(descida, descida[1:], strict=False))
    # O meio do cosseno é a média entre o pico e o piso.
    meio = (a - 1) + (1000 - a) / 2
    assert ag.lr(int(meio)) == pytest.approx((PICO + 0.1 * PICO) / 2, rel=2e-3)


def test_as_tres_fases_do_5_4():
    ag = Agenda.planejar(1000, pico=PICO, tipo="tres_fases")
    b1, b2 = ag.fronteiras()
    assert (b1, b2) == (850, 880)
    assert ag.lr(ag.passos_aquecimento - 1) == pytest.approx(PICO, rel=1e-12)
    assert ag.lr(b1) == pytest.approx(0.20 * PICO, rel=1e-12)
    assert ag.lr(b2) == pytest.approx(0.15 * PICO, rel=1e-12)
    assert ag.lr(999) == 0.0
    # Contínua nas fronteiras (sem salto de LR entre as fases) e só desce.
    serie = [ag.lr(p) for p in range(ag.passos_aquecimento - 1, 1000)]
    assert all(x >= y for x, y in zip(serie, serie[1:], strict=False))
    assert abs(ag.lr(b1) - ag.lr(b1 - 1)) < 0.01 * PICO
    assert abs(ag.lr(b2) - ag.lr(b2 - 1)) < 0.01 * PICO


def test_as_duas_agendas_divergem_no_fim_e_a_docstring_diz():
    """O DOC-08 §5.2 decai até 10% do pico e o §5.4 até ~0 (ADR-0006 §7)."""
    cos = Agenda.planejar(1000, pico=PICO)
    tres = Agenda.planejar(1000, pico=PICO, tipo="tres_fases")
    assert cos.lr_final() == pytest.approx(0.1 * PICO)
    assert tres.lr_final() == 0.0
    assert cos.lr(14) == tres.lr(14)  # o aquecimento é o mesmo
    doc = modulo_agenda.__doc__ or ""
    assert "ADR-0006" in doc and "5.2" in doc and "5.4" in doc


def test_configuracoes_invalidas_sao_recusadas():
    with pytest.raises(ValueError):
        Agenda(total_passos=100, passos_aquecimento=10, tipo="linear")
    with pytest.raises(ValueError):
        Agenda(total_passos=100, passos_aquecimento=100)
    with pytest.raises(ValueError):
        Agenda(total_passos=100, passos_aquecimento=0)
    with pytest.raises(ValueError):
        Agenda(total_passos=100, passos_aquecimento=5, pico=0.0)
    with pytest.raises(ValueError):
        Agenda(total_passos=100, passos_aquecimento=5, piso_frac=1.0)
    with pytest.raises(ValueError):
        Agenda(total_passos=1, passos_aquecimento=1)
    # Poucos passos para três fases: alguma ficaria vazia.
    with pytest.raises(ValueError, match="fase ficou vazia"):
        Agenda.planejar(10, tipo="tres_fases")
    with pytest.raises(ValueError):
        Agenda(total_passos=1000, passos_aquecimento=15, tipo="tres_fases",
               fases=(0.5, 0.3, 0.3))
    with pytest.raises(ValueError):
        Agenda(total_passos=1000, passos_aquecimento=15, tipo="tres_fases",
               niveis=(0.1, 0.2, 0.0))
    with pytest.raises(ValueError):
        Agenda.planejar(1000).lr(-1)


@pytest.mark.parametrize("tipo", ["cosseno", "tres_fases"])
def test_ida_e_volta_pelo_json(tipo):
    ag = Agenda.planejar(3815, pico=PICO, frac_aquecimento=0.015, tipo=tipo)
    de_volta = Agenda.de_dict(json.loads(json.dumps(ag.como_dict())))
    assert de_volta == ag
    assert all(de_volta.lr(p) == ag.lr(p) for p in (0, 56, 57, 1000, 3814, 4000))
    assert math.isfinite(ag.lr_final())
