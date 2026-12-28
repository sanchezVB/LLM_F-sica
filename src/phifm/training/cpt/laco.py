"""O laço do pré-treino continuado (CPT) do ΦGen, com gravação e retomada entre sessões.

DOC-08 §5 a §9; ADR-0006 §2.3 e §2.4 item 4.

O requisito central é o que faltava no laço do ΦEnc: **a sessão acaba no relógio**
(o Kaggle desliga a sessão; a cota é contada em horas), e o treino tem de **parar
com checkpoint ANTES do prazo** e continuar na sessão seguinte como se nada tivesse
parado. O `pretrain/laco.py` aborta quando projeta que o run não cabe; aqui o run
nunca cabe numa sessão (ADR-0006 §2.3: 105–350 h de cota por bilhão de fichas nas
T4), então parar e retomar é o caminho normal, não a exceção.

## O que este módulo costura

| peça | de onde | por quê |
|---|---|---|
| o fluxo | `cpt/dados.py` | sem estado: o lote do passo `n` é função de `(semente, n, …)` (§7.2) |
| a LR | `cpt/agenda.py` | aquecimento + cosseno até 10% do pico (§5.2), ou as três fases (§5.4) |
| o detector de pico | `pretrain/spike.py`, importado sem mudança | o critério e a resposta do §6.1 |
| o modelo | o `transformers` (Qwen3ForCausalLM), carregado com `local_files_only` | o tokenizer e a arquitetura não mudam |

## Dispositivos, e a conta de memória que exclui o DDP na T4

CPU (os testes), CUDA de uma GPU, e várias GPUs por `torch.distributed` com **FSDP
FULL_SHARD**, envolvendo cada camada de decodificador numa unidade. A conta da
Qwen3-1.7B (1,72 B parâmetros, embeddings amarrados), por GPU:

| | DDP (tudo replicado) | FSDP em 2 placas |
|---|---|---|
| pesos fp32 (mestre) | 6,9 GB | 3,4 GB |
| gradientes fp32 | 6,9 GB | 3,4 GB |
| Adam de 8 bits (`m` e `v`, 1 byte cada) | 3,4 GB | 1,7 GB |
| **subtotal, antes de qualquer ativação** | **17,2 GB** | **8,6 GB** |

A T4 tem 16 GB (uns 15 utilizáveis). Com DDP, a conta passa do teto antes da primeira
ativação; o AdamW pleno (8 bytes/param de estado) daria 27,5 GB. Com FSDP sobram uns
6 GB para a unidade desfragmentada em curso (a raiz, com o embedding de 311 M
parâmetros, fica inteira durante o passo: 1,2 GB em fp32), as ativações com
checkpoint e os blocos da perda. As fronteiras do checkpoint de ativações são a
entrada de cada uma das 28 camadas: 28 × 4.096 × 2.048 × 4 bytes ≈ 0,94 GB por
sequência, em **fp32** — sob o `autocast` as projeções saem em fp16, mas os pesos
mestre são fp32 e a soma residual promove fp16 + fp32 a fp32, então o fluxo residual
fica em fp32 (conferido em 2026-12-27 com a Qwen3 minúscula dos testes: as entradas
das camadas são fp32 sob o `autocast`). Só com `fsdp_meia_precisao` o fluxo seria fp16
(~0,47 GB). Pelo mesmo motivo, uma T4 SOZINHA não treina a 1,7B: a "GPU única" deste
módulo é a de 24 GB ou mais (L4, A100).

**Por padrão o FSDP NÃO usa `MixedPrecision`:** as unidades são juntadas em fp32 e o
cálculo roda sob `autocast`, como na GPU única. Com `MixedPrecision(param_dtype=fp16)`
o fluxo residual inteiro ficaria em fp16 — sem autocast, a soma residual roda na
precisão dos parâmetros —, e é a faixa dinâmica do fp16 que mata o treino na T4 (ver
o `pretrain/spike.py`). O preço é o dobro de comunicação; `fsdp_meia_precisao=True`
troca isso de volta, e a medida de vazão no Kaggle decide.

⚠️ **O que foi validado onde.** O FSDP com gloo, em CPU, dois processos, roda nos
testes (opcional, por ser lento: `PHIFM_TESTE_FSDP=1`): bate com um processo (pesos
a ~1e-7 depois de 4 passos, medido em 2026-12-27), o checkpoint por fragmento
retoma bit a bit — com cada sessão em processos NOVOS, como no Kaggle, e com o
checkpoint de ativações ligado —, e a exportação junta o modelo inteiro. Para isso o
recorte do gradiente sob FSDP é o deste módulo, não o `clip_grad_norm_` do FSDP (ver
`Treinador._recortar`: a ordem da soma da norma dele muda de processo para
processo). **CUDA + NCCL + fp16 com
`ShardedGradScaler` + Adam de 8 bits do `bitsandbytes` não roda nesta máquina** (sem
CUDA e sem bitsandbytes na `.venv-treino`): está escrito e não está validado — só
uma rodada curta no Kaggle valida. Idem a memória e a vazão da 1,7B na T4: as
contas acima são contas.

## Precisão

- **CPU:** fp32 em tudo.
- **CUDA:** bf16 se a placa tem bf16 NATIVO (capacidade ≥ 8.0), senão fp16 com
  `GradScaler` (`ShardedGradScaler` sob FSDP). ⚠️ Não `torch.cuda.is_bf16_supported()`:
  ela pode responder sim por EMULAÇÃO, e a T4 rodaria bf16 sem tensor cores.
- **A perda é SEMPRE em fp32 e em BLOCOS ao longo da sequência**, sem materializar
  os logits `(L × 151.936)` inteiros: a 4.096 fichas, os logits em fp32 seriam 2,5 GB
  por sequência, e o gradiente deles outro tanto. Cada bloco projeta, faz o softmax
  e a entropia cruzada em fp32 e devolve só a soma; o bloco roda sob checkpoint, e
  no backward os logits dele são recalculados. O teste confere valor e gradiente
  contra a perda ingênua (tolerância 1e-5).
- A PROJEÇÃO (a matmul `h·Wᵀ`) roda na precisão do autocast, e o resultado é levado
  a fp32 antes do softmax — o "fp32 em softmax e perda" do DOC-08 §6.2. Fazer a
  matmul em fp32 na T4 custaria quase o dobro do passo (a cabeça é ~1/5 dos FLOPs e
  o fp32 da T4 é 8× mais lento que o fp16); `projecao_fp32=True` a liga.

## Otimizador

AdamW do torch (β = 0,9/0,95, ε = 1e-8, decaimento 0,1 por padrão), ou `adamw8bit`
do `bitsandbytes`, importado só quando pedido. Sem decaimento em normas e vieses
(qualquer tensor de 1 dimensão ou terminado em `.bias`), decidido pelos nomes ANTES
do FSDP — depois dele os parâmetros são fatias planas, e `ndim` não diz mais nada.
Recorte de gradiente em 1,0. Checkpoint de ativações opcional (o do `transformers`,
não reentrante).

## Perda não finita, picos e a volta (DOC-08 §6.1)

- **Perda não finita:** o passo é pulado (sem atualização), contado, e `K` seguidas
  param o treino com `parado_por_perda_nao_finita`. Um passo que o `GradScaler`
  pulou por estouro de gradiente NÃO é perda não finita nem pico: é o escalonador
  fazendo o trabalho dele (a lição do `pretrain/laco.py`).
- **Pico:** o `Detector` julga `(perda, norma)` do passo. No pico o laço volta ao
  último checkpoint no disco (nenhum checkpoint guarda o estado de um pico: o passo
  do pico nunca chega a ser gravado, e um passo não finito não muda os pesos),
  PULA a janela suspeita — do passo do checkpoint ao do pico —, e a LR fica em
  `fator_lr` (0,5) por `passos_lr_reduzida` (500) passos. Três picos em 5.000
  passos param o treino com `parado_por_picos`, sem gravar o estado do pico.
- Sem checkpoint para onde voltar, para também. Por isso uma execução nova grava um
  checkpoint no passo 0 (`checkpoint_inicial`).
- Depois de QUALQUER passo — aceito, pulado pelo escalonador, não finito, ou a volta
  de um pico — o laço confere a validação devida e o checkpoint vencido: como o passo
  terminou não muda o que se observa nem o que se grava. A validação final se decide
  pela última registrada (ela não é deste passo?), e não pela regra do intervalo: um
  último passo não finito não deixa o modelo concluído sem a perda por fonte.

## Checkpoint (DOC-08 §7.1) e o prazo da sessão

**Quando:** a cada `intervalo_checkpoint_s` (≤ 15 min, padrão 900 s), no prazo e no
fim. **Atômico:** tudo vai para `checkpoints/.tmp-passo-N/`, o `estado.json` é o
último arquivo escrito, e só então a pasta é renomeada para `passo-N`; uma pasta
com esse nome está completa, por construção. **Conteúdo:** pesos (safetensors, fp32),
otimizador, `GradScaler`, RNG (python, numpy, torch, cuda), passo, fichas por fonte,
a configuração e o hash dela, o hash da configuração de dados, a agenda, o estado do
detector e o git sha. **Retenção:** os `retencao_ultimos` mais novos + 1 a cada
`retencao_marcos_frac` do treino (padrão 3 + 1 a cada 10%, o DOC-08 §7.1); no Kaggle,
1, e com `liberar_antes_de_gravar` (um checkpoint da 1,7B tem ~10,5 GB, e dois não
cabem nos 20 GB de `/kaggle/working`: o anterior sai ANTES de o novo ser gravado, e o
checkpoint da sessão anterior, na entrada só de leitura, é a rede de segurança).

⚠️ **Nesse modo, a origem não sai antes da hora.** Retomando na MESMA pasta
(`--retomar`), o checkpoint de onde a sessão partiu é a única cópia do treino até
ali; liberado antes da primeira gravação da sessão, uma queda no meio dela (reinício
do PC, queda do Colab, disco cheio) deixaria a pasta sem checkpoint completo nenhum.
Por isso ele só sai depois que esta sessão gravou um checkpoint completo — e essa
primeira gravação pede espaço para dois. Daí em diante, com `retencao_ultimos=1`,
uma queda no meio de uma gravação ainda deixa a pasta sem checkpoint: a rede
contínua é retomar de OUTRA pasta (`--retomar-de`), como no Kaggle.

**O prazo** é um instante absoluto (`prazo_ate`, época UNIX) ou segundos desde a
criação do treinador (`prazo_s`, para o uso direto e os testes: o `treinar_cpt.py`
recusa `prazo_s` na config e só aceita o prazo pela linha de comando, contado do
início do script). Antes de cada passo o laço estima
`agora + fator × t_passo + t_extra + t_gravação + margem`; se passa do prazo, grava o
checkpoint e sai com `parou_no_prazo` (código 0). `t_passo` é o maior dos últimos dez
passos; `t_gravação`, o maior medido nesta sessão (ou o da anterior, ou a estimativa
da configuração); `t_extra`, a validação que vier em seguida. Com vários processos,
toda decisão de relógio é tomada por todos juntos (`all_reduce`), senão um grava e
o outro espera para sempre.

A sessão seguinte retoma com `retomar_de=<a mesma pasta>` ou `retomar_de=<pasta só
de leitura>` gravando numa pasta nova — o caso do Kaggle, em que a saída da sessão
anterior volta como entrada.

**Determinismo:** na CPU e SEM PICOS, N passos seguidos e (k passos, parada pelo
prazo, retomada até N) dão pesos idênticos bit a bit e a mesma sequência de perdas —
teste obrigatório, com e sem checkpoint de ativações. O que garante: o fluxo sem
estado, a agenda pura, o otimizador e o detector restaurados exatamente, os pesos em
fp32, e toda redução numa ordem fixa (o recorte, acima). **Com um pico, não:** a volta
vai ao último checkpoint EXISTENTE, e quais existem depende de onde as sessões
pararam e do relógio (o checkpoint periódico é por tempo de parede, e a parada no
prazo grava um). Pico no passo 10 de uma execução seguida, só com o checkpoint do
passo 0: volta ao 0 e pula a janela [0, 10]; a mesma execução partida no prazo do
passo 5: volta ao 5 e pula [5, 10] — outras fichas, outros pesos. A trajetória de
fato fica registrada em `janelas_puladas` (no checkpoint e no `estado.json`) e nos
eventos `volta` do log; para reproduzir uma execução com pico, é por eles que se
confere. Na GPU o bit a bit NÃO é prometido nem sem pico: os kernels CUDA do backward
(a soma do gradiente do embedding, os atômicos) não são determinísticos sem
`torch.use_deterministic_algorithms`, que custa vazão; lá a retomada vale pelo estado
restaurado, não pela igualdade de bits.

⚠️ O FSDP só retoma com o MESMO número de processos (cada um grava a sua fatia). O
`modelo_final/` exportado no fim é o modelo inteiro, no formato do `transformers`.

## Observabilidade (DOC-08 §9)

`passos.jsonl`, uma linha por passo: perda, norma do gradiente, norma dos pesos, LR e
fator, fichas/s, épocas consumidas por fonte, tempo do passo, MFU (com o pico de FLOPs informado; FLOPs de MODELO, `6N +
12·camadas·cabeças·dim·L` por ficha, sem o recálculo do checkpoint de ativações) e
memória CUDA (a norma das ativações por camada do §9 NÃO está: exigiria ganchos em
toda camada, e sob FSDP um coletivo a mais por camada). E eventos: `validacao` (perda por fonte nas janelas reservadas, a cada
`passos_validacao` e no passo 0 de uma execução nova — a linha de base é a própria
base), `pico`, `volta`, `nao_finita`, `checkpoint`, `fim_da_sessao`. Passos refeitos
depois de uma queda (não de um prazo) aparecem duas vezes; vale a última linha.
`execucao.json` guarda a configuração, o manifesto dos dados, o hash do `config.json`
da base, o git sha e a cadeia de sessões; `estado.json`, a situação.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import importlib
import json
import logging
import math
import os
import platform
import random
import re
import shutil
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from phifm.training.cpt.agenda import TIPOS, Agenda
from phifm.training.cpt.dados import (
    Mistura,
    com_retentativas,
    escrever_json,
    hash_canonico,
    ler_json,
    sha256_de_arquivo,
)
from phifm.training.pretrain.spike import ConfigSpike, Detector

log = logging.getLogger(__name__)

FORMATO_CHECKPOINT = "phifm.cpt.checkpoint/1"
FORMATO_EXECUCAO = "phifm.cpt.execucao/1"
FORMATO_ESTADO = "phifm.cpt.estado/1"
NOME_ESTADO = "estado.json"
NOME_LOG = "passos.jsonl"
NOME_EXECUCAO = "execucao.json"
NOME_PESOS = "model.safetensors"
DIR_CHECKPOINTS = "checkpoints"
DIR_MODELO_FINAL = "modelo_final"
PREFIXO = "passo-"
_RE_CKPT = re.compile(r"(\.old-)?passo-(\d{8,})")

SITUACOES = ("em_andamento", "parou_no_prazo", "concluido", "parado_por_picos",
             "parado_por_perda_nao_finita")
CODIGOS_DE_SAIDA = {"concluido": 0, "parou_no_prazo": 0, "parado_por_picos": 3,
                    "parado_por_perda_nao_finita": 4, "em_andamento": 1}
ARQUIVOS_DO_TOKENIZER = ("tokenizer.json", "tokenizer_config.json", "vocab.json",
                         "merges.txt", "special_tokens_map.json",
                         "generation_config.json")
# Campos de ConfigCPT que não mudam o treino, só o que se observa dele: ficam FORA do
# hash, e mudar entre sessões é permitido.
CAMPOS_DE_OBSERVACAO = ("passos_validacao", "max_janelas_validacao", "pico_flops")
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}

MSG_8BIT = (
    "o otimizador 'adamw8bit' pede o pacote bitsandbytes, que não está instalado. "
    "Não há troca silenciosa pelo AdamW pleno: na T4 a conta não fecha (pesos fp32 "
    "6,9 GB + gradientes 6,9 GB + AdamW pleno 13,8 GB = 27,5 GB por GPU com DDP; "
    "com Adam de 8 bits e FSDP em 2 placas, 8,6 GB). Instale o bitsandbytes na "
    "sessão, ou use otimizador='adamw' numa GPU que caiba.")


class SemBitsandbytes(RuntimeError):
    """O `adamw8bit` foi pedido e o `bitsandbytes` não importa. Ver `MSG_8BIT`.

    Classe própria para o `treinar_cpt.py` a tratar como recusa (código 2): repetir a
    sessão no mesmo ambiente dá o mesmo erro.
    """


# ── configuração ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ConfigCPT:
    """Os hiperparâmetros do CPT. Tudo fora de `CAMPOS_DE_OBSERVACAO` entra no hash."""

    total_passos: int
    lr_pico: float = 3e-5
    frac_aquecimento: float = 0.015
    agenda: str = "cosseno"
    piso_frac: float = 0.10
    otimizador: str = "adamw"
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    # O §5.2 pede "igual ao da base"; o da Qwen3 não é publicado. 0,1 é proposta.
    decaimento: float = 0.1
    recorte: float = 1.0
    bloco_perda: int = 512
    projecao_fp32: bool = False
    checkpoint_ativacoes: bool = False
    max_nao_finitas_seguidas: int = 5
    semente: int = 17
    fsdp_meia_precisao: bool = False
    # ── observação ──
    passos_validacao: int = 1000
    max_janelas_validacao: int = 32
    pico_flops: float | None = None

    def __post_init__(self) -> None:
        if self.total_passos < 2:
            raise ValueError(f"total_passos={self.total_passos} < 2")
        if self.otimizador not in ("adamw", "adamw8bit"):
            raise ValueError(f"otimizador={self.otimizador!r}: 'adamw' ou 'adamw8bit'")
        if self.agenda not in TIPOS:
            raise ValueError(f"agenda={self.agenda!r}: uma de {TIPOS}")
        if not self.lr_pico > 0 or not self.eps > 0 or not self.recorte > 0:
            raise ValueError("lr_pico, eps e recorte têm de ser positivos")
        if not (0 < self.beta1 < 1 and 0 < self.beta2 < 1):
            raise ValueError(f"betas ({self.beta1}, {self.beta2}) fora de (0, 1)")
        if self.decaimento < 0:
            raise ValueError(f"decaimento={self.decaimento} negativo")
        if self.bloco_perda < 1 or self.max_nao_finitas_seguidas < 1:
            raise ValueError("bloco_perda e max_nao_finitas_seguidas têm de ser >= 1")
        if self.passos_validacao < 0 or self.max_janelas_validacao < 0:
            raise ValueError("passos_validacao e max_janelas_validacao >= 0")

    def experimento(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k not in CAMPOS_DE_OBSERVACAO}

    def observacao(self) -> dict:
        return {k: getattr(self, k) for k in CAMPOS_DE_OBSERVACAO}

    def hash(self) -> str:
        return hash_canonico(self.experimento())


@dataclass(frozen=True)
class ConfigSessao:
    """O que muda de uma sessão para outra sem mudar o treino. Fora do hash."""

    prazo_s: float | None = None
    prazo_ate: float | None = None
    margem_s: float = 120.0
    fator_seguranca: float = 1.5
    intervalo_checkpoint_s: float = 900.0
    # Até a primeira gravação medida nesta sessão (ou na anterior).
    estimativa_gravacao_s: float = 300.0
    estimativa_passo_s: float = 0.0
    # DOC-08 §7.1: "Últimos 3 + 1 a cada 10% do treino". A config do Kaggle usa 1.
    retencao_ultimos: int = 3
    retencao_marcos_frac: float | None = 0.10
    liberar_antes_de_gravar: bool = False
    checkpoint_inicial: bool = True
    exportar_ao_concluir: bool = True

    def __post_init__(self) -> None:
        if self.retencao_ultimos < 1:
            raise ValueError("retencao_ultimos >= 1: o checkpoint mais novo nunca sai")
        if self.retencao_marcos_frac is not None and not 0 < self.retencao_marcos_frac < 1:
            raise ValueError(f"retencao_marcos_frac={self.retencao_marcos_frac}")
        if self.prazo_s is not None and not self.prazo_s > 0:
            raise ValueError(f"prazo_s={self.prazo_s}")
        if self.intervalo_checkpoint_s < 0 or self.margem_s < 0 or self.fator_seguranca < 1:
            raise ValueError("intervalo e margem >= 0; fator_seguranca >= 1")


@dataclass(frozen=True)
class Distribuicao:
    """Em que processo este treinador roda, e de quantos. `(0, 1)` é um processo só."""

    rank: int = 0
    mundo: int = 1
    rank_local: int = 0

    @property
    def principal(self) -> bool:
        return self.rank == 0


def iniciar_distribuicao(dispositivo: str | None = None) -> tuple[Distribuicao, torch.device]:
    """Lê o ambiente do `torchrun` e inicia o grupo de processos (NCCL ou gloo)."""
    if dispositivo == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--dispositivo cuda, e o torch não vê CUDA")
    cuda = (torch.cuda.is_available() if dispositivo in (None, "auto")
            else dispositivo == "cuda")
    mundo = int(os.environ.get("WORLD_SIZE", "1"))
    if mundo <= 1:
        return Distribuicao(), torch.device("cuda" if cuda else "cpu")
    rank, local = int(os.environ["RANK"]), int(os.environ.get("LOCAL_RANK", "0"))
    if cuda:
        torch.cuda.set_device(local)
        dev, backend = torch.device("cuda", local), "nccl"
    else:
        dev, backend = torch.device("cpu"), "gloo"
    torch.distributed.init_process_group(backend)
    return Distribuicao(rank, mundo, local), dev


def encerrar_distribuicao() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


# ── precisão ─────────────────────────────────────────────────────────────────


def bf16_nativo(dev: torch.device) -> bool:
    """bf16 com tensor cores (Ampere ou mais nova). Ver "Precisão" na docstring."""
    if dev.type != "cuda":
        return False
    return torch.cuda.get_device_capability(dev)[0] >= 8


def escolher_precisao(tipo_dispositivo: str, bf16: bool) -> str:
    """`fp32` fora da CUDA; na CUDA, `bf16` se nativo, senão `fp16` com escalonador."""
    if tipo_dispositivo != "cuda":
        return "fp32"
    return "bf16" if bf16 else "fp16"


# ── a perda em blocos ────────────────────────────────────────────────────────


def _soma_ce(h: torch.Tensor, w: torch.Tensor, alvos: torch.Tensor,
             vies: torch.Tensor | None, projecao_fp32: bool) -> torch.Tensor:
    """Soma da entropia cruzada de um bloco, em fp32. Os logits morrem aqui dentro."""
    if projecao_fp32:
        with torch.autocast(device_type=h.device.type, enabled=False):
            logits = F.linear(h.float(), w.float(), None if vies is None else vies.float())
    else:
        logits = F.linear(h, w, vies)
    return F.cross_entropy(logits.float(), alvos, reduction="sum", ignore_index=-100)


def perda_em_blocos(h: torch.Tensor, w: torch.Tensor, alvos: torch.Tensor, *,
                    bloco: int = 512, projecao_fp32: bool = False,
                    vies: torch.Tensor | None = None,
                    checkpoint: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """`(soma da entropia cruzada em fp32, número de alvos válidos)`.

    `h` é `(..., oculto)`, `w` é a matriz da cabeça `(vocabulário, oculto)` e `alvos`
    tem a forma de `h` sem a última dimensão, com −100 onde não há alvo. Os logits
    de no máximo `bloco` posições existem de cada vez; com `checkpoint`, nem no
    backward eles ficam guardados — são recalculados bloco a bloco.
    """
    if bloco < 1:
        raise ValueError(f"bloco={bloco}")
    hs = h.reshape(-1, h.shape[-1])
    a = alvos.reshape(-1)
    if hs.shape[0] != a.shape[0]:
        raise ValueError(f"{hs.shape[0]} posições e {a.shape[0]} alvos")
    usar_ckpt = (checkpoint and torch.is_grad_enabled()
                 and (h.requires_grad or w.requires_grad))
    total = torch.zeros((), dtype=torch.float32, device=h.device)
    for i in range(0, hs.shape[0], bloco):
        hb, ab = hs[i:i + bloco], a[i:i + bloco]
        if usar_ckpt:
            s = torch.utils.checkpoint.checkpoint(_soma_ce, hb, w, ab, vies, projecao_fp32,
                                                  use_reentrant=False)
        else:
            s = _soma_ce(hb, w, ab, vies, projecao_fp32)
        total = total + s
    return total, (a != -100).sum()


class ModeloComPerda(torch.nn.Module):
    """O LM causal do `transformers` com a perda em blocos DENTRO do `forward`.

    ⚠️ Dentro do `forward`, e não depois dele: sob FSDP, os parâmetros da cabeça só
    estão juntados durante o `forward` da unidade raiz. Calcular a perda fora leria
    a fatia local da matriz.
    """

    def __init__(self, lm: torch.nn.Module, bloco_perda: int = 512,
                 projecao_fp32: bool = False) -> None:
        super().__init__()
        self.lm = lm
        self.bloco_perda = int(bloco_perda)
        self.projecao_fp32 = bool(projecao_fp32)

    def corpo(self) -> torch.nn.Module:
        return self.lm.model

    def camadas(self) -> Sequence[torch.nn.Module]:
        return self.corpo().layers

    def forward(self, entrada: torch.Tensor,
                alvos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.corpo()(input_ids=entrada, use_cache=False).last_hidden_state
        cabeca = self.lm.get_output_embeddings()
        return perda_em_blocos(h, cabeca.weight, alvos, bloco=self.bloco_perda,
                               projecao_fp32=self.projecao_fp32,
                               vies=getattr(cabeca, "bias", None))


# ── parâmetros e otimizador ──────────────────────────────────────────────────


def nome_limpo(nome: str) -> str:
    """O nome do parâmetro sem os prefixos dos invólucros do FSDP e do checkpoint."""
    return nome.replace("_fsdp_wrapped_module.", "").replace(
        "_checkpoint_wrapped_module.", "")


def nomes_sem_decaimento(modelo: torch.nn.Module) -> set[str]:
    """Normas e vieses: 1 dimensão, ou `.bias`. Decidido ANTES do FSDP achatar tudo.

    ⚠️ Decaimento num `RMSNorm.weight` empurra o ganho para zero: apaga a
    normalização devagar, e nenhuma métrica aponta (a lição do `pretrain/laco.py`).
    """
    return {nome_limpo(n) for n, p in modelo.named_parameters()
            if p.ndim <= 1 or n.endswith(".bias")}


def grupos_de_parametros(modelo: torch.nn.Module, sem_decaimento: set[str],
                         decaimento: float, pular_vazios: bool = False) -> list[dict]:
    """Dois grupos, sempre os dois (a estrutura do `state_dict` não muda entre ranks).

    `pular_vazios`: sob FSDP, um parâmetro pode não ter nenhum elemento na fatia
    deste processo; ele não recebe gradiente aqui e fica fora do otimizador local.
    """
    com: list[torch.nn.Parameter] = []
    sem: list[torch.nn.Parameter] = []
    for n, p in modelo.named_parameters():
        if not p.requires_grad or (pular_vazios and p.numel() == 0):
            continue
        (sem if nome_limpo(n) in sem_decaimento else com).append(p)
    return [{"params": com, "weight_decay": float(decaimento)},
            {"params": sem, "weight_decay": 0.0}]


def construir_otimizador(grupos: list[dict], cfg: ConfigCPT) -> torch.optim.Optimizer:
    if cfg.otimizador == "adamw":
        return torch.optim.AdamW(grupos, lr=cfg.lr_pico, betas=(cfg.beta1, cfg.beta2),
                                 eps=cfg.eps, weight_decay=cfg.decaimento)
    try:
        bnb = importlib.import_module("bitsandbytes")
    except ImportError as e:
        raise SemBitsandbytes(MSG_8BIT) from e
    return bnb.optim.AdamW8bit(grupos, lr=cfg.lr_pico, betas=(cfg.beta1, cfg.beta2),
                               eps=cfg.eps, weight_decay=cfg.decaimento)


def envolver_fsdp(nucleo: ModeloComPerda, dev: torch.device, precisao: str,
                  meia_precisao: bool = False) -> torch.nn.Module:
    """FSDP FULL_SHARD, uma unidade por camada de decodificador. Ver a docstring."""
    from torch.distributed.fsdp import BackwardPrefetch, MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    classe = type(nucleo.camadas()[0])
    mp = None
    if meia_precisao and precisao in ("fp16", "bf16"):
        mp = MixedPrecision(param_dtype=DTYPES[precisao], reduce_dtype=torch.float32)
    # `limit_all_gathers` usa eventos de CUDA para segurar a próxima junção até a
    # anterior ser liberada: na CUDA evita o pico de memória de duas camadas juntas;
    # na CPU não há o que limitar.
    return FSDP(nucleo, sharding_strategy=ShardingStrategy.FULL_SHARD,
                auto_wrap_policy=functools.partial(transformer_auto_wrap_policy,
                                                   transformer_layer_cls={classe}),
                mixed_precision=mp, use_orig_params=True, device_id=dev,
                limit_all_gathers=dev.type == "cuda",
                backward_prefetch=BackwardPrefetch.BACKWARD_PRE)


# ── RNG, detector, retenção, prazo ───────────────────────────────────────────


def estados_rng() -> dict:
    cuda = (torch.cuda.get_rng_state_all()
            if torch.cuda.is_available() and torch.cuda.is_initialized() else None)
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": cuda}


def restaurar_rng(d: dict) -> None:
    random.setstate(d["python"])
    np.random.set_state(d["numpy"])
    torch.set_rng_state(d["torch"])
    if d.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(d["cuda"])


def estado_do_detector(d: Detector) -> dict:
    """O estado INTEIRO do detector, para a retomada continuar julgando igual.

    ⚠️ Lê campos privados do `Detector` porque o `pretrain/spike.py` não pode mudar
    e não exporta o estado (o `como_dict` dele é para leitura humana, sem as janelas).
    São campos do dataclass, parte da assinatura dele; se mudarem, o teste de
    retomada idêntica quebra.
    """
    return {"perdas": list(d._perdas), "normas": list(d._normas),
            "spikes": list(d._spikes), "reduzir_ate": int(d._reduzir_ate),
            "cfg": asdict(d.cfg)}


def restaurar_detector(d: Detector, est: dict) -> None:
    if est.get("cfg") and est["cfg"] != asdict(d.cfg):
        log.warning("o detector da retomada tem outra configuração (%s → %s)",
                    est["cfg"], asdict(d.cfg))
    d._perdas.clear()
    d._perdas.extend(float(x) for x in est["perdas"])
    d._normas.clear()
    d._normas.extend(float(x) for x in est["normas"])
    d._spikes[:] = [int(x) for x in est["spikes"]]
    d._reduzir_ate = int(est["reduzir_ate"])


def checkpoints_retidos(passos: Sequence[int], total_passos: int, ultimos: int,
                        frac_marcos: float | None) -> set[int]:
    """Os passos a manter: os `ultimos` mais novos + o primeiro depois de cada marco.

    Marcos em `k·total/n`, `n = round(1/frac_marcos)`, em aritmética inteira (com
    `0,1·3` em ponto flutuante, o marco de 30% de 1.000 passos cairia em 301).

    >>> sorted(checkpoints_retidos([0, 50, 120, 180, 260, 300, 310], 1000, 2, 0.1))
    [120, 260, 300, 310]
    >>> sorted(checkpoints_retidos([0, 50, 120], 1000, 1, None))
    [120]
    """
    ordenados = sorted({int(p) for p in passos})
    manter = set(ordenados[-ultimos:]) if ultimos > 0 else set()
    if frac_marcos:
        n = max(1, round(1.0 / frac_marcos))
        for k in range(1, n + 1):
            alvo = -(-k * total_passos // n)
            cand = [p for p in ordenados if p >= alvo]
            if cand:
                manter.add(cand[0])
    return manter


def listar_checkpoints(pasta: Path) -> list[tuple[int, Path]]:
    """`[(passo, pasta)]` dos checkpoints COMPLETOS em `pasta`, em ordem de passo.

    Completo = tem `estado.json`, que é gravado por último. Um `.old-passo-N` (o
    anterior, durante a troca de um checkpoint do mesmo passo) só conta se o
    `passo-N` não existir: é o que sobra de uma queda no meio da troca.
    """
    pasta = Path(pasta)
    if not pasta.is_dir():
        return []
    finais: dict[int, Path] = {}
    velhos: dict[int, Path] = {}
    for d in pasta.iterdir():
        m = _RE_CKPT.fullmatch(d.name)
        if not m or not d.is_dir() or not (d / NOME_ESTADO).exists():
            continue
        (velhos if m.group(1) else finais)[int(m.group(2))] = d
    for p, d in velhos.items():
        finais.setdefault(p, d)
    return sorted(finais.items())


def ultimo_checkpoint(pasta: Path) -> Path | None:
    cks = listar_checkpoints(pasta)
    return cks[-1][1] if cks else None


def cabe_mais_um_passo(agora: float, limite: float | None, t_passo: float,
                       t_gravacao: float, *, margem: float, fator: float,
                       t_extra: float = 0.0) -> bool:
    """Ainda dá tempo de um passo, do que vem depois dele e de gravar, antes do prazo?

    >>> cabe_mais_um_passo(0, 100, 10, 20, margem=30, fator=1.5)
    True
    >>> cabe_mais_um_passo(0, 100, 10, 20, margem=30, fator=1.5, t_extra=40)
    False
    """
    if limite is None:
        return True
    return agora + fator * t_passo + t_extra + t_gravacao + margem <= limite


def flops_por_ficha(config: Any, n_parametros: int, contexto: int) -> float:
    """FLOPs de MODELO por ficha de treino: `6N + 12·camadas·cabeças·dim·L` (PaLM)."""
    camadas = int(getattr(config, "num_hidden_layers", 0) or 0)
    cabecas = int(getattr(config, "num_attention_heads", 0) or 0)
    dim = int(getattr(config, "head_dim", 0) or (config.hidden_size // max(cabecas, 1)))
    return 6.0 * n_parametros + 12.0 * camadas * cabecas * dim * contexto


def memoria(dev: torch.device) -> dict | None:
    if dev.type != "cuda":
        return None
    return {"alocada_gb": torch.cuda.memory_allocated(dev) / 1e9,
            "pico_gb": torch.cuda.max_memory_allocated(dev) / 1e9,
            "reservada_gb": torch.cuda.memory_reserved(dev) / 1e9}


def carregar_base(dir_base: Path) -> torch.nn.Module:
    """A base, do disco, em fp32 (os pesos mestre), sem rede."""
    from transformers import AutoModelForCausalLM

    from phifm.training.versao_transformers import kwargs_fp32

    return AutoModelForCausalLM.from_pretrained(str(dir_base), local_files_only=True,
                                                **kwargs_fp32())


def trocar_atomicamente(tmp: Path, final: Path) -> None:
    """`tmp` passa a ser `final`. Se `final` existe, ele sai DEPOIS de o novo entrar."""
    if final.exists():
        velho = final.with_name(f".old-{final.name}")
        if velho.exists():
            com_retentativas(lambda: shutil.rmtree(velho))
        com_retentativas(lambda: os.replace(final, velho))
        com_retentativas(lambda: os.replace(tmp, final))
        com_retentativas(lambda: shutil.rmtree(velho, ignore_errors=True))
    else:
        com_retentativas(lambda: os.replace(tmp, final))


def _aliases(modulo: torch.nn.Module) -> set[str]:
    """Chaves do `state_dict` que dividem a memória com uma chave anterior (amarradas)."""
    vistos: set[int] = set()
    saida: set[str] = set()
    for k, v in modulo.state_dict(keep_vars=True).items():
        if v.numel() == 0:
            continue
        ptr = v.data_ptr()
        if ptr in vistos:
            saida.add(k)
        else:
            vistos.add(ptr)
    return saida


def _num(x: float) -> float | None:
    return float(x) if x is not None and math.isfinite(x) else None


def _agora_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@functools.lru_cache(maxsize=1)
def _git_sha() -> str:
    sha = os.environ.get("PHIFM_GIT_SHA")
    if sha:
        return sha
    from phifm.core.schema.reprodutibilidade import git_sha_curto

    return git_sha_curto()


def _versao(modulo: str) -> str | None:
    try:
        return str(importlib.import_module(modulo).__version__)
    except Exception:
        return None


# ── o treinador ──────────────────────────────────────────────────────────────


@dataclass
class ResultadoPasso:
    perda: float
    norma: float
    lr: float
    fator_lr: float
    aconteceu: bool
    nao_finita: bool
    fichas_por_fonte: np.ndarray = field(repr=False)


@dataclass
class Resultado:
    situacao: str
    passo: int
    fichas: int
    checkpoint: str | None
    motivo: str = ""

    @property
    def codigo_de_saida(self) -> int:
        return CODIGOS_DE_SAIDA[self.situacao]


class Treinador:
    """O CPT de um LM causal do `transformers` sobre uma `Mistura`. Ver a docstring."""

    def __init__(self, lm: torch.nn.Module, mistura: Mistura, cfg: ConfigCPT, *,
                 saida: Path, sessao: ConfigSessao | None = None,
                 cfg_spike: ConfigSpike | None = None, retomar_de: Path | None = None,
                 dist: Distribuicao | None = None, dev: torch.device | None = None,
                 dir_base: Path | None = None,
                 relogio: Callable[[], float] = time.perf_counter,
                 relogio_parede: Callable[[], float] = time.time,
                 extra: dict | None = None) -> None:
        self.cfg, self.mistura = cfg, mistura
        self.sessao = sessao or ConfigSessao()
        self.saida = Path(saida)
        self.dir_ckpt = self.saida / DIR_CHECKPOINTS
        self.retomar_de = Path(retomar_de) if retomar_de is not None else None
        self.dist = dist or Distribuicao()
        self.dev = dev or torch.device("cpu")
        self.dir_base = Path(dir_base) if dir_base is not None else None
        # `perf_counter`, não `monotonic`: no Windows com Python 3.12 o `monotonic` anda
        # de 15,6 em 15,6 ms, e um passo curto mediria zero (fichas/s indefinido; o
        # teste da perda falhou assim uma vez). Os dois são monótonos; no Linux são o
        # mesmo relógio.
        self.relogio, self.relogio_parede = relogio, relogio_parede
        self.extra = dict(extra or {})
        self._t_criacao = self.relogio()
        self._t_criacao_parede = self.relogio_parede()
        self._inicio_iso = _agora_iso()
        self.saida.mkdir(parents=True, exist_ok=True)

        if mistura.cfg.acumulacao % self.dist.mundo:
            raise ValueError(
                f"acumulação {mistura.cfg.acumulacao} não se divide por "
                f"{self.dist.mundo} processos: o lote do passo mudaria com o número de "
                "processos")
        self.acum_local = mistura.cfg.acumulacao // self.dist.mundo
        self.precisao = escolher_precisao(self.dev.type, bf16_nativo(self.dev))
        self.dtype = DTYPES[self.precisao]
        random.seed(cfg.semente)
        np.random.seed(cfg.semente % 2**32)
        torch.manual_seed(cfg.semente)

        self._conferir_compatibilidade(lm)
        self.lm = lm
        # As chaves amarradas (o `lm_head.weight` da Qwen3) são lidas ANTES do FSDP:
        # depois dele, `state_dict()` num submódulo dispararia os ganchos de junção
        # do FSDP num processo só, e o outro ficaria esperando.
        self._amarrados = _aliases(lm)
        if cfg.checkpoint_ativacoes:
            lm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            lm.config.use_cache = False
        self.n_parametros = int(sum(p.numel() for p in lm.parameters()))
        self.flops_por_ficha = flops_por_ficha(lm.config, self.n_parametros,
                                               mistura.cfg.contexto)
        self.nucleo = ModeloComPerda(lm, cfg.bloco_perda, cfg.projecao_fp32)
        sem = nomes_sem_decaimento(self.nucleo)
        if self.dist.mundo > 1:
            self.modelo: torch.nn.Module = envolver_fsdp(
                self.nucleo, self.dev, self.precisao, cfg.fsdp_meia_precisao)
        else:
            self.modelo = self.nucleo.to(self.dev)
        self.opt = construir_otimizador(
            grupos_de_parametros(self.modelo, sem, cfg.decaimento,
                                 pular_vazios=self.dist.mundo > 1), cfg)
        self.escala: Any = None
        if self.precisao == "fp16":
            if self.dist.mundo > 1:
                from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

                self.escala = ShardedGradScaler()
            else:
                self.escala = torch.amp.GradScaler("cuda")
        self.agenda = Agenda.planejar(cfg.total_passos, pico=cfg.lr_pico,
                                      frac_aquecimento=cfg.frac_aquecimento,
                                      tipo=cfg.agenda, piso_frac=cfg.piso_frac)
        self.detector = Detector(cfg_spike or ConfigSpike())
        self.hash_cfg = cfg.hash()
        self.hash_dados = mistura.hash()
        self._dados_dict = mistura.como_dict() if self.dist.principal else {}
        self._info_base = self._descrever_base()

        # O estado do treino: vai no checkpoint.
        n_fontes = len(mistura.fontes)
        self.passo = 0
        self.fichas_por_fonte = np.zeros(n_fontes, dtype=np.int64)
        self.passos_otimizados = 0
        # O histórico de eventos: sobrevive a uma volta de pico.
        self.pulados_pelo_escalonador = 0
        self.nao_finitas = 0
        self.nao_finitas_seguidas = 0
        self.picos: list[dict] = []
        self.voltas = 0
        self.janelas_puladas: list[list[int]] = []
        # As medidas de tempo da sessão.
        self._duracoes: deque[float] = deque(maxlen=10)
        self._t_gravacao: float | None = None
        self._t_gravacao_anterior: float | None = None
        self._t_passo_anterior: float | None = None
        self._t_validacao: float | None = None
        self._t_ultimo_ckpt = self._t_criacao
        self._ultimo_ckpt: Path | None = None
        self._ckpt_origem: Path | None = None
        # Checkpoints completos gravados NESTA sessão: até o primeiro, a origem de uma
        # retomada na mesma pasta não sai (ver `_aplicar_retencao`).
        self._gravados_nesta_sessao = 0
        # O passo da última validação registrada. Vai no checkpoint e sobrevive à volta
        # de um pico: é ele que decide a validação final (ver `treinar`).
        self._passo_validado: int | None = None
        self._sessoes_anteriores: list[dict] = []
        self.retomado_de: dict | None = None
        self.limite: float | None = None
        self._preparar_retomada()
        self._passo_inicial = self.passo

    # ── conferências de entrada ─────────────────────────────────────────────

    def _conferir_compatibilidade(self, lm: torch.nn.Module) -> None:
        """O tokenizer, o vocabulário e o EOS dos dados têm de ser os do modelo."""
        fontes = self.mistura.fontes
        vocab = int(lm.config.vocab_size)
        maximo = max(f.id_maximo for f in fontes)
        if maximo >= vocab:
            raise ValueError(f"os dados têm o id {maximo} e o modelo tem vocabulário "
                             f"{vocab}: preparados com outro tokenizer")
        eos_cfg = lm.config.eos_token_id
        eos_cfg = set(eos_cfg) if isinstance(eos_cfg, (list, tuple)) else {eos_cfg}
        if fontes[0].eos not in eos_cfg:
            raise ValueError(f"o EOS dos dados ({fontes[0].eos}) não é o do modelo "
                             f"({sorted(x for x in eos_cfg if x is not None)})")
        if self.dir_base is not None and (self.dir_base / "tokenizer.json").exists():
            sha = sha256_de_arquivo(self.dir_base / "tokenizer.json")
            if sha != fontes[0].tokenizer_sha256:
                raise ValueError(
                    f"o tokenizer.json da base tem SHA-256 {sha[:16]}… e os dados foram "
                    f"preparados com {fontes[0].tokenizer_sha256[:16]}…. O G2 exige o "
                    "tokenizer idêntico ao da base (DOC-12 §3.7.5).")

    def _descrever_base(self) -> dict:
        d: dict[str, Any] = {"parametros": self.n_parametros,
                             "arquitetura": getattr(self.lm.config, "architectures", None),
                             "vocab_size": int(self.lm.config.vocab_size),
                             "flops_por_ficha": self.flops_por_ficha}
        if self.dir_base is not None:
            d["caminho"] = self.dir_base.as_posix()
            for nome, chave in (("config.json", "sha256_config"),
                                ("tokenizer.json", "sha256_tokenizer")):
                p = self.dir_base / nome
                d[chave] = sha256_de_arquivo(p) if p.exists() else None
        return d

    def _preparar_retomada(self) -> None:
        proprios = listar_checkpoints(self.dir_ckpt)
        if self.retomar_de is None:
            if proprios:
                raise SystemExit(
                    f"{self.dir_ckpt} já tem checkpoints ({proprios[-1][1].name}). Para "
                    "continuar, retome (--retomar); para outra execução, use outra "
                    "--saida. Recomeçar por cima misturaria duas execuções na mesma "
                    "pasta.")
            return
        mesma = self.retomar_de.resolve() == self.saida.resolve()
        if not mesma and proprios:
            raise SystemExit(
                f"--retomar-de {self.retomar_de} gravando em {self.saida}, que já tem "
                "checkpoints próprios: escolha uma --saida nova (ou --retomar nela)")
        ckpt = ultimo_checkpoint(self.retomar_de / DIR_CHECKPOINTS)
        if ckpt is None:
            raise SystemExit(f"nenhum checkpoint completo em "
                             f"{self.retomar_de / DIR_CHECKPOINTS}")
        self._carregar(ckpt, nova_sessao=True)
        self.retomado_de = {"pasta": self.retomar_de.as_posix(), "checkpoint": ckpt.name,
                            "passo": self.passo, "mesma_pasta": mesma}
        self._ckpt_origem = ckpt
        if mesma:
            self._ultimo_ckpt = ckpt
            if self.sessao.liberar_antes_de_gravar and self.dist.principal:
                log.warning(
                    "liberar_antes_de_gravar com retomada na MESMA pasta: %s fica até o "
                    "primeiro checkpoint completo desta sessão, e essa gravação pede "
                    "espaço para dois. Depois dele, com retencao_ultimos=1, uma queda no "
                    "meio de uma gravação deixa a pasta sem checkpoint completo; a rede "
                    "contínua é retomar de outra pasta (--retomar-de).", ckpt.name)
        ex = self.retomar_de / NOME_EXECUCAO
        if ex.exists():
            self._sessoes_anteriores = list(ler_json(ex).get("sessoes", []))
        log.info("retomado de %s, passo %d", ckpt, self.passo)

    # ── os coletivos, que num processo só não fazem nada ────────────────────

    def _somar(self, t: torch.Tensor) -> torch.Tensor:
        if self.dist.mundo > 1:
            torch.distributed.all_reduce(t)
        return t

    def _decidir(self, valor: bool, todos: bool) -> bool:
        """`todos`: verdade só se for em todo processo; senão, se for em algum."""
        if self.dist.mundo == 1:
            return valor
        t = torch.tensor([int(valor)], dtype=torch.int64, device=self.dev)
        torch.distributed.all_reduce(
            t, op=torch.distributed.ReduceOp.MIN if todos else torch.distributed.ReduceOp.MAX)
        return bool(t.item())

    def _barreira(self) -> None:
        if self.dist.mundo > 1:
            torch.distributed.barrier()

    def _autocast(self) -> contextlib.AbstractContextManager:
        if (self.dev.type == "cuda" and self.precisao != "fp32"
                and not (self.dist.mundo > 1 and self.cfg.fsdp_meia_precisao)):
            return torch.autocast("cuda", dtype=self.dtype)
        return contextlib.nullcontext()

    # ── o laço ──────────────────────────────────────────────────────────────

    def _calcular_limite(self) -> float | None:
        cand = []
        if self.sessao.prazo_s is not None:
            cand.append(self._t_criacao + self.sessao.prazo_s)
        if self.sessao.prazo_ate is not None:
            cand.append(self._t_criacao + (self.sessao.prazo_ate - self._t_criacao_parede))
        return min(cand) if cand else None

    def _validacao_devida(self, passo: int) -> bool:
        m = self.cfg.passos_validacao
        return m > 0 and passo > 0 and passo % m == 0

    def _t_gravacao_est(self) -> float:
        if self._t_gravacao is not None:
            return self._t_gravacao
        if self._t_gravacao_anterior is not None:
            return float(self._t_gravacao_anterior)
        return self.sessao.estimativa_gravacao_s

    def _cabe(self, t_extra: float) -> bool:
        if self.limite is None:
            return True
        t_passo = (max(self._duracoes) if self._duracoes
                   else float(self._t_passo_anterior or self.sessao.estimativa_passo_s))
        return cabe_mais_um_passo(self.relogio(), self.limite, t_passo,
                                  self._t_gravacao_est(), margem=self.sessao.margem_s,
                                  fator=self.sessao.fator_seguranca, t_extra=t_extra)

    def treinar(self) -> Resultado:
        """Treina até o fim, até o prazo, ou até uma parada que exige intervenção."""
        self.limite = self._calcular_limite()
        self._escrever_execucao("em_andamento")
        fresco = self.retomado_de is None
        if fresco and self.sessao.checkpoint_inicial:
            self._gravar_checkpoint("inicial")
        if fresco and self.cfg.passos_validacao > 0:
            self._validar()  # a linha de base: a perda da própria base, por fonte
        self._t_ultimo_ckpt = self.relogio()
        self.modelo.train()
        total = self.cfg.total_passos
        while self.passo < total:
            extra = 0.0
            if self._validacao_devida(self.passo + 1) or self.passo + 1 == total:
                extra += self._t_validacao or 0.0
            if self.passo + 1 == total and self.sessao.exportar_ao_concluir:
                extra += self._t_gravacao_est()  # a exportação do modelo final
            if not self._decidir(self._cabe(extra), todos=True):
                ckpt = self._gravar_checkpoint("prazo")
                return self._encerrar("parou_no_prazo", ckpt,
                                      "o próximo passo e a gravação não caberiam antes "
                                      "do prazo")
            t_ini = self.relogio()
            r = self._passo(self.passo)
            dur = self.relogio() - t_ini
            self._duracoes.append(dur)
            parada = self._contabilizar(r, dur)
            if parada is not None:
                return parada
            # ⚠️ Todo passo chega aqui: o aceito, o que o escalonador pulou, o não finito
            # e a volta de um pico. A validação devida e o checkpoint vencido não
            # dependem de como o passo terminou (ver a docstring do módulo).
            if self._validacao_devida(self.passo) and self._passo_validado != self.passo:
                self._validar()
            vencido = self.relogio() - self._t_ultimo_ckpt >= self.sessao.intervalo_checkpoint_s
            if self._decidir(vencido, todos=False) and self.passo < total:
                self._gravar_checkpoint("periodico")

        # Pela última validação REGISTRADA, e não por `_validacao_devida(total)`: um
        # último passo não finito ou uma volta de pico não pode deixar o modelo
        # concluído sem a perda por fonte (DOC-08 §9.1).
        if self.cfg.passos_validacao > 0 and self._passo_validado != self.passo:
            self._validar()
        ckpt = self._gravar_checkpoint("fim")
        if self.sessao.exportar_ao_concluir:
            self._exportar(ckpt)
        return self._encerrar("concluido", ckpt, "")

    def _contabilizar(self, r: ResultadoPasso, dur: float) -> Resultado | None:
        """Conta o passo que acabou de rodar. Devolve o `Resultado` se o treino para.

        Três desfechos, e em todos o passo anda: o não finito é pulado sem atualização
        (DOC-08 §6.1); o pico volta ao último checkpoint e pula a janela suspeita; o
        aceito — ou o que o escalonador pulou — conta as fichas e vai ao log.
        """
        if r.nao_finita:
            self.nao_finitas += 1
            self.nao_finitas_seguidas += 1
            self._registrar({"tipo": "nao_finita", "passo": self.passo,
                             "perda": _num(r.perda), "norma_grad": _num(r.norma),
                             "seguidas": self.nao_finitas_seguidas})
            if self.nao_finitas_seguidas >= self.cfg.max_nao_finitas_seguidas:
                return self._encerrar(
                    "parado_por_perda_nao_finita", None,
                    f"{self.nao_finitas_seguidas} passos seguidos com perda ou "
                    "gradiente não finito (DOC-08 §6.1: parar e exigir humano)")
            self.passo += 1
            return None
        self.nao_finitas_seguidas = 0

        if r.aconteceu:
            v = self.detector.observar(self.passo, r.perda, r.norma)
            if v.e_spike:
                self.picos.append({"passo": self.passo, "perda": r.perda,
                                   "norma_grad": r.norma, "motivo": v.motivo})
                self._registrar({"tipo": "pico", "passo": self.passo,
                                 "perda": _num(r.perda), "norma_grad": _num(r.norma),
                                 "motivo": v.motivo, "exigir_humano": v.exigir_humano})
                if v.exigir_humano:
                    return self._encerrar("parado_por_picos", None, v.motivo)
                if not self._voltar(self.passo):
                    return self._encerrar("parado_por_picos", None,
                                          "pico sem checkpoint para onde voltar")
                return None
            self.passos_otimizados += 1
        else:
            self.pulados_pelo_escalonador += 1

        self.fichas_por_fonte += r.fichas_por_fonte
        self.passo += 1
        self._registrar_passo(r, dur)
        return None

    # ── um passo ────────────────────────────────────────────────────────────

    def _passo(self, passo: int) -> ResultadoPasso:
        """Um passo de otimizador sobre o lote GLOBAL do passo."""
        fator = self.detector.fator_lr(passo)
        lr = self.agenda.lr(passo) * fator
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        c = self.mistura.cfg
        # Normalizado pelos alvos DESTE processo: o FSDP faz a média dos gradientes
        # entre processos, e a média das médias locais é a média global.
        n_local = self.acum_local * c.micro_lote * c.contexto
        soma = torch.zeros((), dtype=torch.float64, device=self.dev)
        for j in range(self.acum_local):
            m = self.mistura.micro_global(passo, j, self.dist.rank, self.dist.mundo)
            fichas, _ = self.mistura.lote_do_micro(m)
            t = torch.from_numpy(fichas).to(self.dev, non_blocking=True)
            with self._autocast():
                s, _n = self.modelo(t[:, :-1], t[:, 1:])
            perda = s / n_local
            (self.escala.scale(perda) if self.escala is not None else perda).backward()
            soma += s.detach().double()
        perda_media = float(self._somar(soma)) / (c.acumulacao * c.micro_lote * c.contexto)
        base = {"lr": lr, "fator_lr": fator,
                "fichas_por_fonte": self.mistura.contagem_do_passo(passo) * c.contexto}
        if not math.isfinite(perda_media):
            self.opt.zero_grad(set_to_none=True)
            return ResultadoPasso(perda=perda_media, norma=float("nan"), aconteceu=False,
                                  nao_finita=True, **base)
        if self.escala is not None:
            self.escala.unscale_(self.opt)
        norma = float(self._recortar())
        if self.escala is not None:
            antes = self.escala.get_scale()
            self.escala.step(self.opt)
            self.escala.update()
            # O escalonador pula o passo quando acha inf/nan e então REDUZ a escala; é
            # assim que se sabe que ele pulou (não há bandeira pública).
            aconteceu = self.escala.get_scale() >= antes
        elif not math.isfinite(norma):
            self.opt.zero_grad(set_to_none=True)
            return ResultadoPasso(perda=perda_media, norma=norma, aconteceu=False,
                                  nao_finita=True, **base)
        else:
            self.opt.step()
            aconteceu = True
        return ResultadoPasso(perda=perda_media, norma=norma, aconteceu=aconteceu,
                              nao_finita=False, **base)

    def _norma_dos_pesos(self) -> float:
        """‖θ‖₂ do modelo inteiro (DOC-08 §9: todo passo). Chamado em TODOS os processos.

        Sob FSDP, fora do `forward` cada parâmetro é a fatia local: cada processo soma
        os quadrados da sua, e a soma global sai do `all_reduce`. `vector_norm` em vez
        de `p.pow(2).sum()`: não aloca uma cópia do embedding de 311 M parâmetros.
        """
        with torch.no_grad():
            s = torch.zeros((), dtype=torch.float64, device=self.dev)
            for p in self.modelo.parameters():
                if p.numel():
                    s += torch.linalg.vector_norm(p.detach(), dtype=torch.float32).double() ** 2
        return math.sqrt(float(self._somar(s)))

    def _recortar(self) -> torch.Tensor:
        """Recorta a norma GLOBAL do gradiente em `cfg.recorte`; devolve a de antes.

        Sob FSDP NÃO usa `FSDP.clip_grad_norm_`: no torch 2.4 ele junta os parâmetros
        num `set`, que itera na ordem dos endereços de memória, e a norma total sai de
        uma soma em ordem que muda de um processo para outro. Medido em 2026-12-27 (2
        processos gloo, cada sessão em processos novos): com pesos, otimizador e
        gradientes idênticos, a sessão retomada achou norma 1,389407754 onde a contínua
        achou 1,389407873; o fator de recorte mudou no último bit e os pesos se
        afastaram 7e-9 a partir dali. Aqui a ordem é a de `parameters()`, fixa, e a
        conta é a do FSDP: a norma da fatia local de cada parâmetro, em fp32; o
        quadrado da norma local somado entre processos (todo parâmetro é fatiado: o
        FULL_SHARD é o único que `envolver_fsdp` monta); o mesmo fator `recorte /
        (norma + 1e-6)`, limitado a 1.
        """
        params = [p for p in self.modelo.parameters() if p.grad is not None]
        if self.dist.mundo == 1:
            return torch.nn.utils.clip_grad_norm_(params, self.cfg.recorte)
        grads = [p.grad for p in params if p.grad.numel()]
        if grads:
            local = torch.linalg.vector_norm(torch.stack(
                [torch.linalg.vector_norm(g.detach(), 2.0, dtype=torch.float32)
                 for g in grads]), 2.0, dtype=torch.float32).to(self.dev)
        else:
            local = torch.zeros((), dtype=torch.float32, device=self.dev)
        total = self._somar(local ** 2) ** 0.5
        fator = torch.clamp(self.cfg.recorte / (total + 1e-6), max=1.0)
        for g in grads:
            g.mul_(fator.to(g.device, g.dtype))
        return total

    # ── a volta de um pico ──────────────────────────────────────────────────

    def _checkpoint_para_voltar(self) -> Path | None:
        proprio = ultimo_checkpoint(self.dir_ckpt)
        if proprio is not None:
            return proprio
        if self.retomar_de is not None:
            return ultimo_checkpoint(self.retomar_de / DIR_CHECKPOINTS)
        return None

    def _voltar(self, passo_do_pico: int) -> bool:
        """Passos 2 a 4 do DOC-08 §6.1: voltar, pular a janela, LR reduzida.

        ⚠️ Pular é o que impede o laço de bater no mesmo lote para sempre: o fluxo é
        determinístico, e refazer os mesmos passos traria o pico de volta. A LR
        reduzida já está no detector (`fator_lr`), que sobrevive à volta: só os pesos,
        o otimizador e as contas de fichas voltam ao checkpoint.
        """
        ckpt = self._checkpoint_para_voltar()
        if ckpt is None:
            return False
        self._carregar(ckpt, nova_sessao=False)
        de = self.passo
        self.passo = passo_do_pico + 1
        self.voltas += 1
        self.janelas_puladas.append([de, passo_do_pico])
        self._registrar({"tipo": "volta", "passo_do_pico": passo_do_pico,
                         "checkpoint": ckpt.name, "passo_do_checkpoint": de,
                         "proximo_passo": self.passo,
                         "fator_lr": self.detector.fator_lr(self.passo),
                         "lr_reduzida_ate": self.detector.como_dict()["reduzir_lr_ate"]})
        log.warning("pico no passo %d: de volta ao checkpoint %s, pulando para %d",
                    passo_do_pico, ckpt.name, self.passo)
        return True

    # ── validação ───────────────────────────────────────────────────────────

    def _validar(self) -> dict[str, float]:
        """Perda por fonte nas janelas reservadas (DOC-08 §9.1).

        ⚠️ Todo processo faz o MESMO número de `forward`: sob FSDP cada `forward` é um
        coletivo, e um processo com uma janela a menos deixaria o outro esperando.
        As vagas que sobram são preenchidas com alvos −100, que não contam.
        """
        t0 = self.relogio()
        c = self.mistura.cfg
        b, mundo, rank = c.micro_lote, self.dist.mundo, self.dist.rank
        resultado: dict[str, float] = {}
        janelas_n: dict[str, int] = {}
        self.modelo.eval()
        try:
            with torch.no_grad():
                for f, fonte in enumerate(self.mistura.fontes):
                    todas = self.mistura.janelas_de_validacao(
                        f, self.cfg.max_janelas_validacao or None)
                    if todas.size == 0:
                        continue
                    minhas = todas[rank::mundo]
                    por_processo = -(-todas.size // mundo)   # teto
                    n_iter = -(-por_processo // b)
                    soma = torch.zeros((), dtype=torch.float64, device=self.dev)
                    cont = torch.zeros((), dtype=torch.float64, device=self.dev)
                    for i in range(n_iter):
                        bloco = minhas[i * b:(i + 1) * b]
                        reais = int(bloco.size)
                        if reais < b:
                            bloco = np.concatenate([bloco, np.repeat(todas[:1], b - reais)])
                        t = torch.from_numpy(np.stack([fonte.janela(int(j))
                                                       for j in bloco])).to(self.dev)
                        alvos = t[:, 1:].clone()
                        alvos[reais:] = -100
                        with self._autocast():
                            s, n = self.modelo(t[:, :-1], alvos)
                        soma += s.double()
                        cont += n.double()
                    soma, cont = self._somar(soma), self._somar(cont)
                    resultado[fonte.nome] = float(soma) / max(float(cont), 1.0)
                    janelas_n[fonte.nome] = int(todas.size)
        finally:
            self.modelo.train()
        dur = self.relogio() - t0
        self._t_validacao = dur if self._t_validacao is None else max(self._t_validacao,
                                                                     dur)
        self._passo_validado = self.passo
        self._registrar({"tipo": "validacao", "passo": self.passo,
                         "perda_por_fonte": resultado, "janelas_por_fonte": janelas_n,
                         "tempo_s": dur})
        return resultado

    # ── checkpoint ──────────────────────────────────────────────────────────

    def _estado_dict(self, motivo: str) -> dict:
        fontes = self.mistura.fontes
        return {
            "formato": FORMATO_CHECKPOINT, "passo": self.passo, "motivo": motivo,
            "fichas": int(self.fichas_por_fonte.sum()),
            "fichas_por_fonte": {f.nome: int(n) for f, n in zip(fontes,
                                                                self.fichas_por_fonte,
                                                                strict=True)},
            "epocas_por_fonte": self.mistura.epocas_ate(self.passo),
            "passos_otimizados": self.passos_otimizados,
            "pulados_pelo_escalonador": self.pulados_pelo_escalonador,
            "nao_finitas": self.nao_finitas,
            "nao_finitas_seguidas": self.nao_finitas_seguidas,
            "picos": self.picos, "voltas": self.voltas,
            "janelas_puladas": self.janelas_puladas,
            "detector": estado_do_detector(self.detector),
            "agenda": self.agenda.como_dict(),
            "configuracao": self.cfg.experimento(), "hash_configuracao": self.hash_cfg,
            "hash_dados": self.hash_dados, "mundo": self.dist.mundo,
            "precisao": self.precisao, "dispositivo": str(self.dev),
            "git_sha": _git_sha(), "gravado_em": _agora_iso(),
            "tempo_de_gravacao_s": self._t_gravacao or self._t_gravacao_anterior,
            "tempo_de_passo_s": (max(self._duracoes) if self._duracoes
                                 else self._t_passo_anterior),
            "tempo_de_validacao_s": self._t_validacao,
            "passo_da_ultima_validacao": self._passo_validado,
            "escala": self.escala.get_scale() if self.escala is not None else None,
            "mensuravel_no_g2": self.mistura.mensuravel_no_g2,
        }

    def _gravar_checkpoint(self, motivo: str) -> Path:
        """Grava o checkpoint do passo atual. Chamado em TODOS os processos.

        Se o último checkpoint PRÓPRIO já é deste passo (uma sessão retomada que bate
        no prazo antes do primeiro passo, ou o fim de uma execução já concluída), não
        regrava: nada mudou, e regravar no Kaggle pediria espaço para dois.
        """
        t0 = self.relogio()
        nome = f"{PREFIXO}{self.passo:08d}"
        final, tmp = self.dir_ckpt / nome, self.dir_ckpt / f".tmp-{nome}"
        if self._ultimo_ckpt == final and (final / NOME_ESTADO).exists():
            self._t_ultimo_ckpt = self.relogio()
            return final
        removidos: list[str] = []
        if self.dist.principal:
            self.dir_ckpt.mkdir(parents=True, exist_ok=True)
            # Qualquer `.tmp-` daqui é sobra de uma gravação que caiu, de qualquer passo, e
            # não só o deste: a gravação é síncrona e só uma sessão grava na pasta. Ele
            # nunca conta como checkpoint, e no Kaggle um parcial da 1,7B ocupa até ~7 GB
            # dos 20 GB, somados aos dois checkpoints que a 1ª gravação de uma sessão
            # retomada na mesma pasta precisa. O `.old-` NÃO sai: uma queda entre as duas
            # trocas de `trocar_atomicamente` deixa nele a única cópia completa.
            for sobra in sorted(self.dir_ckpt.glob(f".tmp-{PREFIXO}*")):
                com_retentativas(lambda s=sobra: shutil.rmtree(s))
            if self.sessao.liberar_antes_de_gravar:
                removidos += self._aplicar_retencao(novo=self.passo)
            tmp.mkdir()
        self._barreira()
        sufixo = "" if self.dist.mundo == 1 else f"-rank{self.dist.rank}"
        if self.dist.mundo == 1:
            self._salvar_pesos_completos(tmp / NOME_PESOS)
        else:
            self._salvar_pesos_locais(tmp / f"pesos{sufixo}.safetensors")
        torch.save(self.opt.state_dict(), tmp / f"otimizador{sufixo}.pt")
        torch.save({"escala": self.escala.state_dict() if self.escala is not None
                    else None, "rng": estados_rng()}, tmp / f"treino{sufixo}.pt")
        self._barreira()
        if self.dist.principal:
            est = self._estado_dict(motivo)
            est["arquivos"] = {p.name: p.stat().st_size for p in sorted(tmp.iterdir())}
            escrever_json(tmp / NOME_ESTADO, est)  # o último: marca a pasta completa
            trocar_atomicamente(tmp, final)
            removidos += self._aplicar_retencao()
        self._barreira()
        dur = self.relogio() - t0
        self._t_gravacao = dur if self._t_gravacao is None else max(self._t_gravacao, dur)
        self._t_ultimo_ckpt = self.relogio()
        self._ultimo_ckpt = final
        self._gravados_nesta_sessao += 1
        self._escrever_estado_raiz("em_andamento", final, "")
        self._registrar({"tipo": "checkpoint", "passo": self.passo, "motivo": motivo,
                         "pasta": final.name, "tempo_s": dur, "removidos": removidos})
        return final

    def _aplicar_retencao(self, novo: int | None = None) -> list[str]:
        """Apaga os checkpoints PRÓPRIOS (os de `self.dir_ckpt`) que a política não retém.

        `novo`: o passo de um checkpoint prestes a ser gravado, contado como se já
        existisse (o modo `liberar_antes_de_gravar`). ⚠️ Nesse caso, o checkpoint de
        onde esta sessão retomou fica enquanto ela não tiver gravado um completo: na
        mesma pasta, ele é a única cópia do treino até ali (ver "a origem não sai antes
        da hora" na docstring do módulo). Retomando de outra pasta, ele nem está aqui.
        """
        existentes = listar_checkpoints(self.dir_ckpt)
        passos = [p for p, _ in existentes] + ([novo] if novo is not None else [])
        manter = checkpoints_retidos(passos, self.cfg.total_passos,
                                     self.sessao.retencao_ultimos,
                                     self.sessao.retencao_marcos_frac)
        origem = (self._ckpt_origem.resolve()
                  if novo is not None and self._ckpt_origem is not None
                  and not self._gravados_nesta_sessao else None)
        removidos = []
        for p, d in existentes:
            if p in manter or p == novo or (origem is not None and d.resolve() == origem):
                continue
            com_retentativas(lambda d=d: shutil.rmtree(d))
            removidos.append(d.name)
        return removidos

    def _salvar_pesos_completos(self, caminho: Path) -> None:
        """Os pesos do modelo inteiro no formato do `transformers` (fp32, sem amarrados)."""
        from safetensors.torch import save_file

        tensores = {k: v.detach().to("cpu").contiguous()
                    for k, v in self.lm.state_dict().items() if k not in self._amarrados}
        save_file(tensores, str(caminho),
                  metadata={"format": "pt",
                            "amarrados": json.dumps(sorted(self._amarrados))})

    def _carregar_pesos_completos(self, caminho: Path) -> None:
        from safetensors.torch import load_file

        sd = load_file(str(caminho))
        faltam, sobram = self.lm.load_state_dict(sd, strict=False)
        del sd
        faltam = [k for k in faltam if k not in self._amarrados]
        if faltam or sobram:
            raise SystemExit(f"{caminho}: chaves faltando {faltam[:5]}, sobrando "
                             f"{list(sobram)[:5]} — não é um checkpoint deste modelo")

    def _salvar_pesos_locais(self, caminho: Path) -> None:
        """Sob FSDP: a fatia deste processo de cada parâmetro (vistas 1-D)."""
        from safetensors.torch import save_file

        save_file({nome_limpo(n): p.detach().to("cpu").clone()
                   for n, p in self.modelo.named_parameters()}, str(caminho),
                  metadata={"format": "pt", "mundo": str(self.dist.mundo),
                            "rank": str(self.dist.rank)})

    def _carregar_pesos_locais(self, caminho: Path) -> None:
        from safetensors.torch import load_file

        sd = load_file(str(caminho))
        with torch.no_grad():
            for n, p in self.modelo.named_parameters():
                t = sd.get(nome_limpo(n))
                if t is None or tuple(t.shape) != tuple(p.shape):
                    raise SystemExit(
                        f"{caminho}: a fatia de {nome_limpo(n)} não confere ("
                        f"{None if t is None else tuple(t.shape)} contra "
                        f"{tuple(p.shape)}). O FSDP só retoma com o mesmo número de "
                        "processos e o mesmo modelo.")
                if p.numel():
                    p.data.copy_(t)
        del sd

    def _carregar(self, pasta: Path, *, nova_sessao: bool) -> None:
        """Lê um checkpoint. `nova_sessao`: restaura também o histórico de eventos."""
        est = ler_json(pasta / NOME_ESTADO)
        if est.get("formato") != FORMATO_CHECKPOINT:
            raise SystemExit(f"{pasta}: formato {est.get('formato')!r}")
        if int(est["mundo"]) != self.dist.mundo:
            raise SystemExit(
                f"{pasta} foi gravado com {est['mundo']} processo(s) e esta sessão tem "
                f"{self.dist.mundo}. Cada processo grava a sua fatia do FSDP; retome "
                "com o mesmo número.")
        if est["hash_configuracao"] != self.hash_cfg:
            antiga = est.get("configuracao", {})
            difere = sorted(k for k in set(antiga) | set(self.cfg.experimento())
                            if antiga.get(k) != self.cfg.experimento().get(k))
            raise SystemExit(
                f"{pasta} é de outra configuração (diferem: {difere}). Retomar com outra "
                "mudaria o treino no meio; os campos de observação "
                f"{CAMPOS_DE_OBSERVACAO} podem mudar, os outros não.")
        if est["hash_dados"] != self.hash_dados:
            raise SystemExit(
                f"{pasta} é de outro fluxo de dados (hash {est['hash_dados'][:16]}… "
                f"contra {self.hash_dados[:16]}…): outras fontes, pesos, contexto, "
                "lote, sementes ou conteúdo. O passo n não seria o mesmo lote.")
        if Agenda.de_dict(est["agenda"]) != self.agenda:
            raise SystemExit(f"{pasta}: a agenda gravada difere da planejada")
        if est.get("precisao") != self.precisao:
            log.warning("o checkpoint é de %s e esta sessão é %s", est.get("precisao"),
                        self.precisao)
        sufixo = "" if self.dist.mundo == 1 else f"-rank{self.dist.rank}"
        if self.dist.mundo == 1:
            self._carregar_pesos_completos(pasta / NOME_PESOS)
        else:
            self._carregar_pesos_locais(pasta / f"pesos{sufixo}.safetensors")
        self.opt.load_state_dict(torch.load(pasta / f"otimizador{sufixo}.pt",
                                            map_location="cpu", weights_only=False))
        treino = torch.load(pasta / f"treino{sufixo}.pt", map_location="cpu",
                            weights_only=False)
        if self.escala is not None and treino.get("escala"):
            self.escala.load_state_dict(treino["escala"])
        restaurar_rng(treino["rng"])
        self.passo = int(est["passo"])
        self.fichas_por_fonte = np.asarray(
            [int(est["fichas_por_fonte"][f.nome]) for f in self.mistura.fontes],
            dtype=np.int64)
        self.passos_otimizados = int(est["passos_otimizados"])
        if nova_sessao:
            restaurar_detector(self.detector, est["detector"])
            self.pulados_pelo_escalonador = int(est["pulados_pelo_escalonador"])
            self.nao_finitas = int(est["nao_finitas"])
            self.nao_finitas_seguidas = int(est["nao_finitas_seguidas"])
            self.picos = list(est["picos"])
            self.voltas = int(est["voltas"])
            self.janelas_puladas = [list(x) for x in est["janelas_puladas"]]
            self._t_gravacao_anterior = est.get("tempo_de_gravacao_s")
            self._t_passo_anterior = est.get("tempo_de_passo_s")
            self._t_validacao = est.get("tempo_de_validacao_s")
            self._passo_validado = est.get("passo_da_ultima_validacao")

    # ── o modelo final ──────────────────────────────────────────────────────

    def _exportar(self, ckpt: Path) -> Path:
        """`modelo_final/`: o modelo inteiro no formato do `transformers`, em fp32.

        fp32 e não bf16: a conversão para o GGUF Q8_0 do G2 (DOC-12 §3.7.5) parte daqui,
        e arredondar para bf16 antes seria um arredondamento a mais. Os arquivos do
        tokenizer são COPIADOS da base, byte a byte: o G2 confere o SHA-256.
        Chamado em todos os processos (sob FSDP, juntar o modelo é um coletivo).
        """
        destino = self.saida / DIR_MODELO_FINAL
        sd_cheio: dict[str, torch.Tensor] | None = None
        if self.dist.mundo > 1:
            from torch.distributed.fsdp import FullStateDictConfig, StateDictType
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

            # ⚠️ `offload_to_cpu` só na CUDA: com os parâmetros já na CPU, a "cópia" para
            # a CPU é o mesmo armazenamento, o FSDP o libera ao sair do contexto e o
            # `clone` do gancho lê memória liberada (violação de acesso, medido no
            # torch 2.4.1 com gloo).
            cfg_sd = FullStateDictConfig(offload_to_cpu=self.dev.type == "cuda",
                                         rank0_only=True)
            with FSDP.state_dict_type(self.modelo, StateDictType.FULL_STATE_DICT, cfg_sd):
                sd = self.modelo.state_dict()
            if self.dist.principal:
                sd_cheio = {k[len("lm."):]: v.contiguous() for k, v in sd.items()
                            if k.startswith("lm.")
                            and k[len("lm."):] not in self._amarrados}
            del sd
        if self.dist.principal:
            from safetensors.torch import save_file

            tmp = self.saida / f".tmp-{DIR_MODELO_FINAL}"
            if tmp.exists():
                com_retentativas(lambda: shutil.rmtree(tmp))
            tmp.mkdir(parents=True)
            if sd_cheio is None:
                try:
                    os.link(ckpt / NOME_PESOS, tmp / NOME_PESOS)
                except OSError:
                    shutil.copy2(ckpt / NOME_PESOS, tmp / NOME_PESOS)
            else:
                save_file(sd_cheio, str(tmp / NOME_PESOS), metadata={"format": "pt"})
            cfg = copy.deepcopy(self.lm.config)
            cfg.use_cache = True
            # O arquivo é fp32; o `config.json` da base diz bfloat16. Sem trocar, quem
            # carrega com o dtype "auto" arredondaria sem saber.
            cfg.dtype = "float32"
            cfg.save_pretrained(str(tmp))
            copiados = []
            if self.dir_base is not None:
                for nome in ARQUIVOS_DO_TOKENIZER:
                    if (self.dir_base / nome).exists():
                        shutil.copy2(self.dir_base / nome, tmp / nome)
                        copiados.append(nome)
            escrever_json(tmp / "origem.json", {
                "passo": self.passo, "fichas": int(self.fichas_por_fonte.sum()),
                "checkpoint": ckpt.name, "hash_configuracao": self.hash_cfg,
                "hash_dados": self.hash_dados, "base": self._info_base,
                "copiados_da_base": copiados,
                "mensuravel_no_g2": self.mistura.mensuravel_no_g2,
                "git_sha": _git_sha(), "dtype": "float32"})
            trocar_atomicamente(tmp, destino)
        self._barreira()
        return destino

    # ── registros ───────────────────────────────────────────────────────────

    def _registrar(self, d: dict) -> None:
        """Uma linha no `passos.jsonl`. Só o processo 0 escreve."""
        if not self.dist.principal:
            return
        d = {**d, "parede": round(self.relogio_parede(), 3)}
        with open(self.saida / NOME_LOG, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")

    def _registrar_passo(self, r: ResultadoPasso, dur: float) -> None:
        fichas = int(r.fichas_por_fonte.sum())
        fps = fichas / dur if dur > 0 else None
        mfu = (self.flops_por_ficha * fps / (self.cfg.pico_flops * self.dist.mundo)
               if self.cfg.pico_flops and fps else None)
        self._registrar({
            "tipo": "passo", "passo": self.passo - 1, "perda": _num(r.perda),
            "norma_grad": _num(r.norma), "norma_pesos": self._norma_dos_pesos(),
            "lr": r.lr, "fator_lr": r.fator_lr,
            "otimizado": r.aconteceu,
            "escala": self.escala.get_scale() if self.escala is not None else None,
            "fichas_por_s": fps, "tempo_passo_s": dur, "mfu": mfu,
            "memoria": memoria(self.dev), "fichas": int(self.fichas_por_fonte.sum()),
            "epocas_por_fonte": self.mistura.epocas_ate(self.passo)})

    def _escrever_estado_raiz(self, situacao: str, ckpt: Path | None, motivo: str) -> None:
        if not self.dist.principal:
            return
        fontes = self.mistura.fontes
        escrever_json(self.saida / NOME_ESTADO, {
            "formato": FORMATO_ESTADO, "situacao": situacao,
            "codigo_de_saida": CODIGOS_DE_SAIDA[situacao], "motivo": motivo,
            "passo": self.passo, "total_passos": self.cfg.total_passos,
            "fichas": int(self.fichas_por_fonte.sum()),
            "fichas_por_fonte": {f.nome: int(n) for f, n in zip(fontes,
                                                                self.fichas_por_fonte,
                                                                strict=True)},
            "epocas_por_fonte": self.mistura.epocas_ate(self.passo),
            "ultimo_checkpoint": (None if ckpt is None
                                  else ckpt.resolve().as_posix()),
            "passo_do_ultimo_checkpoint": (None if ckpt is None
                                           else int(_RE_CKPT.fullmatch(ckpt.name).group(2))),
            "picos": len(self.picos), "voltas": self.voltas,
            "janelas_puladas": self.janelas_puladas,
            "nao_finitas": self.nao_finitas,
            "pulados_pelo_escalonador": self.pulados_pelo_escalonador,
            "mensuravel_no_g2": self.mistura.mensuravel_no_g2,
            "atualizado_em": _agora_iso()})

    def _escrever_execucao(self, situacao: str, motivo: str = "") -> None:
        """O manifesto da execução: configuração, dados, base, e a cadeia de sessões."""
        if not self.dist.principal:
            return
        sessao_atual = {
            "inicio": self._inicio_iso,
            "fim": None if situacao == "em_andamento" else _agora_iso(),
            "situacao": situacao, "motivo": motivo, "git_sha": _git_sha(),
            "dispositivo": str(self.dev), "precisao": self.precisao,
            "mundo": self.dist.mundo, "fsdp": self.dist.mundo > 1,
            "otimizador": self.cfg.otimizador, "torch": torch.__version__,
            "transformers": _versao("transformers"),
            "bitsandbytes": (_versao("bitsandbytes")
                             if self.cfg.otimizador == "adamw8bit" else None),
            "python": platform.python_version(), "plataforma": platform.platform(),
            "retomado_de": self.retomado_de,
            "prazo": {"prazo_s": self.sessao.prazo_s, "prazo_ate": self.sessao.prazo_ate,
                      "segundos_do_inicio_ao_limite": (
                          None if self.limite is None else self.limite - self._t_criacao)},
            "passo_inicial": self._passo_inicial, "passo_final": self.passo,
            "observacao": self.cfg.observacao(), "extra": self.extra,
        }
        escrever_json(self.saida / NOME_EXECUCAO, {
            "formato": FORMATO_EXECUCAO,
            "configuracao": self.cfg.experimento(), "hash_configuracao": self.hash_cfg,
            "agenda": self.agenda.como_dict(), "pico": asdict(self.detector.cfg),
            "dados": self._dados_dict, "hash_dados": self.hash_dados,
            "base": self._info_base,
            "mensuravel_no_g2": self.mistura.mensuravel_no_g2,
            "sessao": asdict(self.sessao),
            "sessoes": [*self._sessoes_anteriores, sessao_atual],
        })

    def _encerrar(self, situacao: str, ckpt: Path | None, motivo: str) -> Resultado:
        if ckpt is None:
            ckpt = self._ultimo_ckpt or self._checkpoint_para_voltar()
        self._escrever_estado_raiz(situacao, ckpt, motivo)
        self._escrever_execucao(situacao, motivo)
        self._registrar({"tipo": "fim_da_sessao", "situacao": situacao,
                         "passo": self.passo, "motivo": motivo})
        nivel = logging.INFO if CODIGOS_DE_SAIDA[situacao] == 0 else logging.ERROR
        log.log(nivel, "%s no passo %d de %d: %s", situacao, self.passo,
                self.cfg.total_passos, motivo or "-")
        self._barreira()
        return Resultado(situacao, self.passo, int(self.fichas_por_fonte.sum()),
                         None if ckpt is None else str(ckpt), motivo)
