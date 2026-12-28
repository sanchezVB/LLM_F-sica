"""A agenda de taxa de aprendizado do CPT do ΦGen. DOC-08 §5.2 e §5.4.

Puro, sem torch: o laço pergunta `lr(passo)` e recebe um número. Isso põe a agenda na
suíte rápida e deixa reproduzir a LR de qualquer passo de uma execução real sem GPU.

## A receita do §5.2, que é o PADRÃO

> **(1) Re-warmup seguido de re-decay.** Não continuar do agendamento antigo, nem
> começar com LR constante. Aquecer até um pico reduzido e decair.

| | valor | aqui |
|---|---|---|
| pico | 3e-5 (faixa 1e-5 a 1e-4) | `pico` |
| aquecimento | 1–2% dos passos | `passos_aquecimento`, linear |
| decaimento | cosseno até 10% do pico | `piso_frac=0.10` |

## A variante das três fases do §5.4, que é OPCIONAL

| fase | fração | LR |
|---|---|---|
| 1 · CPT principal | 85% | pico → 20% |
| 2 · extensão de contexto | 3% | 20% → 15% |
| 3 · annealing | 12% | 15% → ~0 |

⚠️ **As duas divergem no fim, e a divergência é do documento, não deste código.** O
§5.2 decai até 10% do pico; o §5.4 leva a LR a ~0. O ADR-0006 §7 registra isso entre
os "achados nos documentos de plano, para corrigir se o Tier 2 seguir". Até alguém
corrigir o DOC-08, as duas ficam aqui, o padrão é a do §5.2 (é a receita, com
referência — Ibrahim et al., 2024), e a escolhida vai no checkpoint e no hash da
configuração: uma execução não troca de agenda no meio.

⚠️ **A variante só dá a forma da LR.** A fase 2 do §5.4 é a extensão de contexto para
32.768 fichas com documentos longos, e a fase 3 muda a mistura (DOC-06 §4.2). Nada
disso existe no laço: o contexto e a mistura são fixos numa execução. As fronteiras
das fases são frações de PASSOS, que só coincidem com frações de FICHAS porque o
número de fichas por passo é constante aqui.

## Três decisões que o DOC-08 não especifica

**1. O aquecimento começa em `pico/A`, não em zero.** `lr(passo) = pico·(passo+1)/A`.
O `spike.lr_wsd` do ΦEnc começa em 0, e o passo 0 com LR zero é um passo jogado fora
que ainda move os momentos do Adam. Aqui o último passo do aquecimento, `A−1`, já é
o pico — e é isso que o teste do "fim do aquecimento" confere.

**2. A forma de cada trecho.** No §5.2, cosseno de `A−1` (pico) até `T−1` (piso). No
§5.4 o documento dá só os níveis: a fase 1 é cosseno (a mesma forma do §5.2, até 20%)
e as fases 2 e 3 são retas entre os níveis. Cada trecho termina exatamente onde o
seguinte começa: a LR é contínua.

**3. Os passos são ABSOLUTOS e vão no checkpoint.** É a lição do `spike.lr_wsd`:
derivar o aquecimento de uma fração a cada retomada mudaria a LR de passos já dados
se o total mudasse. `Agenda.planejar` converte a fração UMA vez; `como_dict` e
`de_dict` levam os inteiros ao checkpoint e de volta. E, ao contrário do WSD do ΦEnc
(§4), o cosseno depende do total: mudar `total_passos` no meio muda a LR do resto do
treino. Por isso o total entra no hash da configuração, e o laço recusa retomar com
outro.

Depois do último passo planejado (`passo ≥ T`) a LR fica no valor final, em vez de
voltar a subir como um cosseno continuado subiria.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

TIPOS = ("cosseno", "tres_fases")

# §5.4: frações de passos das três fases, e o nível da LR ao FIM de cada uma, em
# fração do pico. "~0" do documento é 0,0 aqui; o último passo com LR zero não move
# os pesos, e é isso que "annealing até ~0" significa.
FASES_DO_5_4 = (0.85, 0.03, 0.12)
NIVEIS_DO_5_4 = (0.20, 0.15, 0.0)


def passos_de_aquecimento(total_passos: int, frac: float = 0.015) -> int:
    """O aquecimento em passos, a partir da fração do §5.2 (1–2%).

    Chame UMA vez, no início da execução: o inteiro vai para o checkpoint. Ver a
    decisão 3 da docstring do módulo.

    >>> passos_de_aquecimento(1000, 0.015)
    15
    >>> passos_de_aquecimento(10, 0.015)
    1
    """
    if total_passos < 2:
        raise ValueError(f"total_passos={total_passos}: uma agenda precisa de >= 2 passos")
    if not 0.0 < frac < 0.5:
        raise ValueError(
            f"frac={frac}: o §5.2 pede 1–2% de aquecimento; fora de (0; 0,5) não sobra "
            "decaimento")
    # Arredondamento comercial e não o `round` do Python, que arredonda 0,5 para o par:
    # o mesmo total daria aquecimentos diferentes conforme a paridade.
    return max(1, math.floor(total_passos * frac + 0.5))


@dataclass(frozen=True)
class Agenda:
    """A LR de cada passo. Pura: mesma agenda, mesmo passo, mesmo número."""

    total_passos: int
    passos_aquecimento: int
    pico: float = 3e-5
    tipo: str = "cosseno"
    # §5.2: cosseno até 10% do pico.
    piso_frac: float = 0.10
    # §5.4, usados só em `tipo="tres_fases"`.
    fases: tuple[float, float, float] = FASES_DO_5_4
    niveis: tuple[float, float, float] = NIVEIS_DO_5_4

    def __post_init__(self) -> None:
        if self.tipo not in TIPOS:
            raise ValueError(f"tipo={self.tipo!r}; os conhecidos são {TIPOS}")
        if self.total_passos < 2:
            raise ValueError(f"total_passos={self.total_passos} < 2")
        if not 1 <= self.passos_aquecimento < self.total_passos:
            raise ValueError(
                f"passos_aquecimento={self.passos_aquecimento} fora de [1, "
                f"{self.total_passos}): o aquecimento tem de deixar decaimento")
        if not self.pico > 0.0:
            raise ValueError(f"pico={self.pico} tem de ser positivo")
        if not 0.0 <= self.piso_frac < 1.0:
            raise ValueError(f"piso_frac={self.piso_frac} fora de [0, 1)")
        if self.tipo == "tres_fases":
            if len(self.fases) != 3 or any(f <= 0 for f in self.fases):
                raise ValueError(f"fases={self.fases}: três frações positivas")
            if abs(sum(self.fases) - 1.0) > 1e-9:
                raise ValueError(f"fases={self.fases} somam {sum(self.fases)}, não 1")
            n1, n2, n3 = self.niveis
            if not 1.0 >= n1 >= n2 >= n3 >= 0.0:
                raise ValueError(
                    f"niveis={self.niveis}: a LR das fases só desce, e fica em [0, 1] "
                    "do pico")
            b1, b2 = self.fronteiras()
            if not self.passos_aquecimento < b1 < b2 < self.total_passos - 1:
                raise ValueError(
                    f"fronteiras {b1}, {b2} em {self.total_passos} passos com "
                    f"{self.passos_aquecimento} de aquecimento: alguma fase ficou vazia. "
                    "Use mais passos ou a agenda do §5.2")

    @classmethod
    def planejar(cls, total_passos: int, *, pico: float = 3e-5,
                 frac_aquecimento: float = 0.015, tipo: str = "cosseno",
                 piso_frac: float = 0.10) -> Agenda:
        """Converte a fração do aquecimento em passos, uma vez. Ver a decisão 3."""
        return cls(total_passos=total_passos,
                   passos_aquecimento=passos_de_aquecimento(total_passos, frac_aquecimento),
                   pico=pico, tipo=tipo, piso_frac=piso_frac)

    def fronteiras(self) -> tuple[int, int]:
        """`(b1, b2)`: o primeiro passo da fase 2 e o primeiro da fase 3 (§5.4)."""
        f1, f2, _ = self.fases
        b1 = math.floor(self.total_passos * f1 + 0.5)
        b2 = math.floor(self.total_passos * (f1 + f2) + 0.5)
        return b1, b2

    def lr(self, passo: int) -> float:
        """A LR do passo `passo` (contado de 0), antes de qualquer fator de pico."""
        if passo < 0:
            raise ValueError(f"passo={passo} negativo")
        a, t, pico = self.passos_aquecimento, self.total_passos, self.pico
        if passo < a:
            return pico * (passo + 1) / a
        passo = min(passo, t - 1)  # depois do plano, fica no valor final
        if self.tipo == "cosseno":
            piso = pico * self.piso_frac
            # De A−1 (fração 0, o pico) a T−1 (fração 1, o piso).
            p = (passo - (a - 1)) / (t - a)
            return piso + (pico - piso) * 0.5 * (1.0 + math.cos(math.pi * p))
        b1, b2 = self.fronteiras()
        n1, n2, n3 = (pico * x for x in self.niveis)
        if passo < b1:
            p = (passo - (a - 1)) / (b1 - (a - 1))
            return n1 + (pico - n1) * 0.5 * (1.0 + math.cos(math.pi * p))
        if passo < b2:
            return n1 + (n2 - n1) * (passo - b1) / (b2 - b1)
        return n2 + (n3 - n2) * (passo - b2) / (t - 1 - b2)

    def lr_final(self) -> float:
        return self.lr(self.total_passos - 1)

    def como_dict(self) -> dict:
        d = asdict(self)
        d["fases"], d["niveis"] = list(self.fases), list(self.niveis)
        d["referencia"] = ("DOC-08 §5.2 (cosseno até 10% do pico)" if self.tipo == "cosseno"
                           else "DOC-08 §5.4 (pico→20%→15%→~0)")
        return d

    @classmethod
    def de_dict(cls, d: dict) -> Agenda:
        return cls(total_passos=int(d["total_passos"]),
                   passos_aquecimento=int(d["passos_aquecimento"]),
                   pico=float(d["pico"]), tipo=str(d["tipo"]),
                   piso_frac=float(d["piso_frac"]),
                   fases=tuple(float(x) for x in d["fases"]),  # type: ignore[arg-type]
                   niveis=tuple(float(x) for x in d["niveis"]))  # type: ignore[arg-type]
