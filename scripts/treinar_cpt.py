"""Treina o ΦGen por pré-treino continuado, sessão a sessão. Ver `phifm.training.cpt.laco`.

    # primeira sessão (uma GPU, ou CPU para fumaça)
    python scripts/treinar_cpt.py --config configs/train/cpt/piloto_1.7b.json \\
        --saida runs/cpt/piloto --prazo-horas 11.5 --aceitar-proposta

    # a mesma pasta, na sessão seguinte
    python scripts/treinar_cpt.py --config ... --saida runs/cpt/piloto --retomar ...

    # Kaggle, 2×T4: a saída da sessão anterior volta como entrada SÓ DE LEITURA
    torchrun --nproc_per_node 2 scripts/treinar_cpt.py --config ... \\
        --dados /kaggle/input/<fontes> --modelo-base /kaggle/input/<base> \\
        --retomar-de /kaggle/input/<sessao-anterior>/cpt --saida /kaggle/working/cpt \\
        --prazo-horas 11.5 --aceitar-proposta

**O prazo conta do início DESTE script**, não da criação do treinador: carregar a
base e abrir os dados vem antes, e o relógio da sessão já está correndo. No Kaggle
a sessão começou antes ainda — desconte o tempo da instalação ao escolher as horas.

**O prazo vem da linha de comando**: `--prazo-horas` ou `--prazo-ate`. Um `prazo_s`
na seção `sessao` da config é RECUSADO, e não descartado: contaria da criação do
treinador, e descartá-lo em silêncio fazia a sessão rodar sem prazo nenhum — no
Kaggle, até ser morta no limite de 12 h sem o checkpoint do prazo. Rodar SEM prazo
com `liberar_antes_de_gravar` também é recusado, a menos de `--sem-prazo`: nesse modo
o checkpoint anterior sai antes de o novo ser gravado, e uma sessão morta no meio de
uma gravação periódica fica sem checkpoint completo. É o prazo que faz a última
gravação acontecer a tempo.

**Códigos de saída:** 0 para `concluido` e `parou_no_prazo` (a sessão fez o que devia;
retome na próxima), 3 para `parado_por_picos`, 4 para `parado_por_perda_nao_finita`, e
2 para TODA recusa — da config (status, chaves, valores, prazo), do ambiente (CUDA
pedida sem CUDA, `bitsandbytes` ausente para o `adamw8bit`, base sem `config.json`),
dos dados (fonte não preparada, tokenizer, vocabulário ou EOS de outro modelo) e da
retomada (outra configuração, outros dados, outro número de processos, pasta que já
tem checkpoints, nenhum checkpoint). Repetir uma recusa dá a mesma recusa: quem
orquestra as sessões não deve retomar depois de um 2. Qualquer outra saída (1, com
traceback) é queda, e retomar é seguro. A situação fica em `<saida>/estado.json`.

**`--aceitar-proposta`.** Uma configuração cujo `status` não é `aprovada` só roda com
esta bandeira, e ela fica registrada no `execucao.json`. O ADR-0006 escolheu NÃO
treinar agora (opção A); o piloto da opção B é proposta, e rodar uma proposta tem
de ser um ato explícito, não o padrão.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import logging
import math
import sys
import time
from datetime import datetime
from pathlib import Path

# O relógio da sessão começa aqui, antes dos imports pesados (torch, transformers).
T0_PAREDE = time.time()

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phifm.core.console import utf8 as console_utf8  # noqa: E402

console_utf8()

log = logging.getLogger("treinar_cpt")

RAIZ = Path(__file__).resolve().parents[1]
STATUS_APROVADO = "aprovada"
CODIGO_DE_RECUSA = 2


class Recusa(Exception):
    """A configuração, o ambiente, os dados ou a retomada não servem: o código 2.

    `main` a converte no código 2, sem traceback. As recusas do `Treinador` chegam como
    `SystemExit` com mensagem (e as conferências dele como `ValueError`); `main` e
    `_treinar` as tratam do mesmo jeito.
    """


def argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--saida", type=Path, required=True)
    r = p.add_mutually_exclusive_group()
    r.add_argument("--retomar", action="store_true",
                   help="retoma do último checkpoint da própria --saida")
    r.add_argument("--retomar-de", type=Path,
                   help="retoma da pasta de uma sessão anterior (só leitura) e grava "
                        "em --saida, que tem de ser nova")
    pz = p.add_mutually_exclusive_group()
    pz.add_argument("--prazo-horas", type=float,
                    help="horas a partir do início deste script")
    pz.add_argument("--prazo-ate",
                    help="instante absoluto, ISO 8601 com fuso (2026-12-28T03:00-03:00)")
    pz.add_argument("--sem-prazo", action="store_true",
                    help="roda sem prazo de propósito (obrigatória para rodar sem prazo "
                         "com liberar_antes_de_gravar)")
    p.add_argument("--dados", type=Path,
                   help="a pasta com as fontes preparadas (sobrepõe dados.raiz)")
    p.add_argument("--modelo-base", type=Path, help="sobrepõe modelo_base")
    p.add_argument("--dispositivo", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--aceitar-proposta", action="store_true",
                   help="roda uma configuração cujo status não é 'aprovada'")
    p.add_argument("-v", "--verboso", action="store_true")
    return p.parse_args(argv)


def _caminho(v: str | Path) -> Path:
    p = Path(v)
    return p if p.is_absolute() else RAIZ / p


def construir(cls: type, d: dict | None, nome: str, **fixos: object) -> object:
    """`cls(**d)` com as chaves conferidas: uma chave errada não vira padrão em silêncio.

    Um valor que a própria classe recusa (`ValueError`, ou `TypeError` de um tipo
    errado no JSON) também é recusa da config.
    """
    d = {k: v for k, v in (d or {}).items() if not k.startswith("_")}
    campos = {f.name for f in dataclasses.fields(cls)}
    estranhas = sorted(set(d) - campos)
    if estranhas:
        raise Recusa(f"[{nome}] chaves desconhecidas: {estranhas}. Conhecidas: "
                     f"{sorted(campos)}")
    try:
        return cls(**{**d, **fixos})
    except (TypeError, ValueError) as e:
        raise Recusa(f"[{nome}] {e}") from e


def _instante(texto: str, origem: str) -> float:
    try:
        quando = datetime.fromisoformat(texto)
    except ValueError as e:
        raise Recusa(f"{origem} {texto!r} não é um instante ISO 8601") from e
    if quando.tzinfo is None:
        raise Recusa(f"{origem} sem fuso horário: ambíguo entre a máquina e a sessão "
                     "remota. Use, por exemplo, 2026-12-28T03:00-03:00")
    return quando.timestamp()


def prazo_absoluto(a: argparse.Namespace, cfg_sessao: dict) -> float | None:
    """O limite da sessão em época UNIX, ou `None`. Ver "O prazo" na docstring.

    A linha de comando manda; da config só vale um `prazo_ate` absoluto (época UNIX ou
    ISO com fuso). `prazo_s` na config é recusado.
    """
    if "prazo_s" in cfg_sessao:
        raise Recusa(
            "[sessao] prazo_s não é aceito na config: contaria da criação do treinador, "
            "depois do carregamento da base, e uma config versionada não sabe quando a "
            "sessão começou. Passe --prazo-horas (horas desde o início deste script) ou "
            "--prazo-ate (instante ISO com fuso).")
    na_config = cfg_sessao.get("prazo_ate")
    if a.sem_prazo:
        if na_config is not None:
            raise Recusa("--sem-prazo, e a config tem sessao.prazo_ate: escolha um")
        return None
    if a.prazo_horas is not None:
        if not a.prazo_horas > 0:
            raise Recusa(f"--prazo-horas {a.prazo_horas}: tem de ser positivo")
        return T0_PAREDE + a.prazo_horas * 3600.0
    if a.prazo_ate is not None:
        return _instante(a.prazo_ate, "--prazo-ate")
    if na_config is None:
        return None
    if isinstance(na_config, str):
        return _instante(na_config, "sessao.prazo_ate")
    if isinstance(na_config, bool) or not isinstance(na_config, (int, float)):
        raise Recusa(f"sessao.prazo_ate = {na_config!r}: época UNIX ou ISO com fuso")
    return float(na_config)


def total_de_passos(treino: dict, fichas_por_passo: int) -> int:
    """`total_passos` da config, ou o teto de `fichas_alvo / fichas_por_passo`."""
    if "total_passos" in treino:
        return int(treino["total_passos"])
    if "fichas_alvo" not in treino:
        raise Recusa("[treino] precisa de total_passos ou de fichas_alvo")
    return max(2, math.ceil(float(treino["fichas_alvo"]) / fichas_por_passo))


def main(argv: list[str] | None = None) -> int:
    a = argumentos(argv)
    logging.basicConfig(level=logging.DEBUG if a.verboso else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        return _treinar(a)
    except Recusa as e:
        mensagem = str(e)
    except SystemExit as e:
        # As recusas do `Treinador` (retomada de outra configuração, pasta que já tem
        # checkpoints, nenhum checkpoint...) e a de `iniciar_distribuicao` são
        # `SystemExit` com MENSAGEM. Um código inteiro não é recusa e segue como está.
        if e.code is None or isinstance(e.code, int):
            raise
        mensagem = str(e.code)
    print(f"RECUSADO: {mensagem}", file=sys.stderr)
    return CODIGO_DE_RECUSA


SECOES = ("dados", "treino", "pico", "sessao")


def conferir_forma(cfg: object, origem: Path) -> None:
    """A forma da config, antes de qualquer uso: um tipo JSON errado é recusa (2).

    Sem isto, uma seção que é lista ou texto, ou um caminho que é número, saía com
    `AttributeError`/`TypeError` e código 1, que quem orquestra lê como queda e retoma
    para sempre, com a mesma config e a mesma queda.
    """
    if not isinstance(cfg, dict):
        raise Recusa(f"{origem}: a config tem de ser um objeto JSON, não "
                     f"{type(cfg).__name__}")
    for secao in SECOES:
        if cfg.get(secao) is not None and not isinstance(cfg[secao], dict):
            raise Recusa(f"[{secao}] tem de ser um objeto JSON, não "
                         f"{type(cfg[secao]).__name__}")
    for nome, valor in (("modelo_base", cfg.get("modelo_base")),
                        ("dados.raiz", (cfg.get("dados") or {}).get("raiz"))):
        if valor is not None and not isinstance(valor, str):
            raise Recusa(f"{nome} tem de ser texto (um caminho), não {type(valor).__name__}")


def _treinar(a: argparse.Namespace) -> int:
    try:
        bruto = a.config.read_bytes()
        cfg = json.loads(bruto.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Recusa(f"{a.config}: não deu para ler a config como JSON UTF-8 ({e})") from e
    conferir_forma(cfg, a.config)
    status = str(cfg.get("status", ""))
    if status != STATUS_APROVADO and not a.aceitar_proposta:
        raise Recusa(f"{a.config} tem status {status!r}, não {STATUS_APROVADO!r}. O "
                     "ADR-0006 escolheu não treinar agora (opção A); para rodar a "
                     "proposta mesmo assim, passe --aceitar-proposta (fica registrado).")

    import hashlib

    import torch

    from phifm.training.cpt.dados import ConfigMistura, Mistura
    from phifm.training.cpt.laco import (
        MSG_8BIT,
        ConfigCPT,
        ConfigSessao,
        SemBitsandbytes,
        Treinador,
        carregar_base,
        encerrar_distribuicao,
        iniciar_distribuicao,
    )
    from phifm.training.pretrain.spike import ConfigSpike

    dados = dict(cfg.get("dados") or {})
    raiz_dados = _caminho(a.dados or dados.pop("raiz", "data/processed/cpt_dados"))
    dados.pop("raiz", None)
    fontes = dados.pop("fontes", None)
    if not isinstance(fontes, dict) or not fontes:
        raise Recusa("[dados] precisa de 'fontes': {nome: peso, ...}")
    try:
        pesos = tuple(float(p) for p in fontes.values())
    except (TypeError, ValueError) as e:
        raise Recusa(f"[dados] pesos das fontes: {e}") from e
    cfg_mistura = construir(ConfigMistura, dados, "dados",
                            fontes=tuple(str(raiz_dados / n) for n in fontes), pesos=pesos)
    treino = {k: v for k, v in (cfg.get("treino") or {}).items() if not k.startswith("_")}
    try:
        passos = total_de_passos(treino, cfg_mistura.fichas_por_passo)  # type: ignore[attr-defined]
    except (TypeError, ValueError) as e:
        raise Recusa(f"[treino] total_passos/fichas_alvo: {e}") from e
    treino.pop("fichas_alvo", None)
    treino["total_passos"] = passos
    cfg_cpt = construir(ConfigCPT, treino, "treino")
    cfg_spike = construir(ConfigSpike, cfg.get("pico"), "pico")
    sessao = dict(cfg.get("sessao") or {})
    prazo = prazo_absoluto(a, sessao)
    sessao["prazo_ate"] = prazo
    cfg_sessao = construir(ConfigSessao, sessao, "sessao")
    if prazo is None:
        if cfg_sessao.liberar_antes_de_gravar and not a.sem_prazo:  # type: ignore[attr-defined]
            raise Recusa(
                "sem prazo, e a config liga liberar_antes_de_gravar: o checkpoint "
                "anterior sai antes de o novo ser gravado, e uma sessão morta pelo limite "
                "do provedor no meio de uma gravação fica sem checkpoint completo. Passe "
                "--prazo-horas ou --prazo-ate; para rodar sem prazo assim mesmo, "
                "--sem-prazo.")
        log.warning("sem prazo%s: a sessão roda até o fim ou até ser interrompida, e a "
                    "retomada parte do último checkpoint periódico",
                    " (--sem-prazo)" if a.sem_prazo else "")
    base = _caminho(a.modelo_base or cfg.get("modelo_base", ""))
    if not (base / "config.json").is_file():
        raise Recusa(f"a base {base} não tem config.json: modelo_base (ou --modelo-base) "
                     "não aponta para um modelo do transformers")
    # Antes de carregar a base (minutos na 1,7B), e não no otimizador, depois dela.
    if (cfg_cpt.otimizador == "adamw8bit"  # type: ignore[attr-defined]
            and importlib.util.find_spec("bitsandbytes") is None):
        raise Recusa(MSG_8BIT)

    dist, dev = iniciar_distribuicao(a.dispositivo)
    try:
        if dist.principal:
            log.info("%s · %d passos · %s fichas/passo · %d processo(s) em %s",
                     a.config.name, passos,
                     f"{cfg_mistura.fichas_por_passo:,}", dist.mundo, dev)  # type: ignore[attr-defined]
        try:
            mistura = Mistura(cfg_mistura)  # type: ignore[arg-type]
        except (FileNotFoundError, ValueError) as e:
            raise Recusa(f"[dados] {e}") from e
        if dist.principal and not mistura.mensuravel_no_g2:
            log.warning("alguma fonte foi preparada SEM descontaminação: o modelo "
                        "treinado não é mensurável no G2 (DOC-12 §3.7.9 B)")
        lm = carregar_base(base)
        retomar_de = a.saida if a.retomar else a.retomar_de
        try:
            t = Treinador(lm, mistura, cfg_cpt, saida=a.saida, sessao=cfg_sessao,  # type: ignore[arg-type]
                          cfg_spike=cfg_spike, retomar_de=retomar_de, dist=dist, dev=dev,  # type: ignore[arg-type]
                          dir_base=base,
                          extra={"config": a.config.as_posix(),
                                 "sha256_config": hashlib.sha256(bruto).hexdigest(),
                                 "status_da_config": status,
                                 "aceitar_proposta": bool(a.aceitar_proposta),
                                 "sem_prazo": bool(a.sem_prazo),
                                 "argv": sys.argv[1:],
                                 "inicio_do_script": T0_PAREDE,
                                 "torch_threads": torch.get_num_threads()})
        except (ValueError, SemBitsandbytes) as e:
            # As conferências do treinador: vocabulário, EOS e tokenizer de outro
            # modelo, acumulação que não se divide pelos processos, agenda impossível.
            raise Recusa(str(e)) from e
        r = t.treinar()
    finally:
        encerrar_distribuicao()
    if dist.principal:
        print(f"{r.situacao} · passo {r.passo}/{passos} · {r.fichas:,} fichas · "
              f"checkpoint {r.checkpoint}" + (f" · {r.motivo}" if r.motivo else ""))
    return r.codigo_de_saida


if __name__ == "__main__":
    raise SystemExit(main())
