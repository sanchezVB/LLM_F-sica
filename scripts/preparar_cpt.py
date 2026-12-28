"""Tokeniza as etapas do corpus para o CPT do ΦGen. Ver `phifm.training.cpt.dados`.

    # o caminho normal: com as remoções da varredura do DOC-12 §3.7.9 B
    python scripts/preparar_cpt.py --remocoes <pasta da varredura> \\
        --saida data/processed/cpt_dados --max-fichas-por-fonte 400000000 \\
        --semente-arquivos 17

    # sem descontaminação: só para fumaça; o manifesto grava mensuravel_no_g2: false
    python scripts/preparar_cpt.py --sem-descontaminacao --saida <pasta> ...

Uma pasta por etapa em `--saida`, cada uma com `tokens.u32.bin`, `docs.u64.bin` e
`manifesto.json`. Interrompida, a preparação retoma do último arquivo de entrada
terminado: basta rodar de novo com os mesmos argumentos.

**Por que um teto por fonte, sorteando os arquivos.** As quatro etapas têm ~156 GB de
texto (47 GB de parquet comprimido): ~42 B fichas pela razão de 3,3–4,8 caracteres
por ficha medida em amostras (2026-12-27), ~170 GB em `uint32`. O piloto do ADR-0006
usa 0,5–1 B fichas; preparar tudo seria disco e CPU para treinar sobre uma fração.
Com `--max-fichas-por-fonte`, os arquivos de cada etapa são lidos em ordem
SORTEADA por `--semente-arquivos` (a lição de `preparar_dados_phienc.py`: as
primeiras partes de uma etapa não representam a etapa) até o teto. O teto é por
fonte e é conferido entre arquivos: a fonte passa dele pelo tamanho de um arquivo.

**O que ela recusa** (código 2). Sem `--remocoes`, recusa — a menos que se peça
`--sem-descontaminacao`. Remoções cujo SHA-256 não confere com o relatório da
varredura, ou medidas noutra raiz do corpus, também recusam. E recusa uma etapa que a
varredura não cobriu, ou cobriu pela metade (o relatório diz quais etapas e quantos
parquet de cada uma ela leu): sem linhas nas remoções, a etapa passaria por limpa sem
ter sido lida. Essas conferências rodam em TODAS as etapas pedidas antes de tokenizar
a primeira. Ver a docstring de `phifm.training.cpt.dados`.

Lê só a coluna `texto` dos parquets das etapas e só as colunas `etapa`, `arquivo`,
`linha` e `vetor` das remoções; nada de benchmark passa por aqui.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phifm.core.console import utf8 as console_utf8  # noqa: E402
from phifm.training.cpt.dados import (  # noqa: E402
    ETAPAS_DO_CORPUS,
    ErroDeCadeia,
    ParametrosPreparacao,
    RecusaDeDescontaminacao,
    TokenizadorCPT,
    carregar_remocoes,
    conferir_remocoes,
    ler_cadeia,
    preparar_fonte,
)

# ⚠️ No IMPORT, e não dentro do `main()`: o argparse imprime `--help` antes de
# qualquer código nosso, e `Φ` não existe em cp1252. Ver `phifm.core.console`.
console_utf8()

log = logging.getLogger("preparar_cpt")

RAIZ = Path(__file__).resolve().parents[1]
MODELO = RAIZ / "models" / "base" / "Qwen3-1.7B-Base"
RAIZ_JSON = RAIZ / "data" / "processed" / "MANIFESTO-RAIZ.json"
SAIDA = RAIZ / "data" / "processed" / "cpt_dados"
# DOC-12 §3.7.5: o tokenizer da Qwen3 (o mesmo na 1,7B e na 8B).
SHA256_TOKENIZER_QWEN3 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"


def argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", type=Path, default=MODELO,
                   help="pasta da base: o tokenizer.json, o tokenizer_config.json e o "
                        "config.json (para o EOS) vêm dela")
    p.add_argument("--raiz-json", type=Path, default=RAIZ_JSON,
                   help="o MANIFESTO-RAIZ.json do corpus (G1.5)")
    p.add_argument("--base", type=Path, default=RAIZ,
                   help="contra o que os caminhos da raiz são relativos (a raiz do "
                        "repositório)")
    p.add_argument("--saida", type=Path, default=SAIDA)
    p.add_argument("--etapas", nargs="+", default=list(ETAPAS_DO_CORPUS))
    g = p.add_mutually_exclusive_group()
    g.add_argument("--remocoes", type=Path,
                   help="a pasta da varredura (remocoes.parquet + relatorio.json), ou o "
                        "próprio remocoes.parquet")
    g.add_argument("--sem-descontaminacao", action="store_true",
                   help="prepara sem as remoções; o manifesto grava "
                        "mensuravel_no_g2: false (DOC-12 §3.7.9 B)")
    p.add_argument("--max-fichas-por-fonte", type=int, default=None)
    p.add_argument("--semente-arquivos", type=int, default=None,
                   help="sorteia a ordem dos arquivos; obrigatória com o teto")
    p.add_argument("--por-lote", type=int, default=256,
                   help="documentos por chamada ao tokenizer")
    p.add_argument("--linhas-por-leitura", type=int, default=1024,
                   help="linhas de parquet na memória de cada vez")
    p.add_argument("--sem-conferir-blake3", action="store_true",
                   help="não confere o BLAKE3 de cada parquet contra o manifesto da "
                        "etapa (uma leitura a menos por arquivo)")
    p.add_argument("--recomecar", action="store_true",
                   help="apaga o que houver da preparação nas pastas de saída das etapas")
    p.add_argument("-v", "--verboso", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = argumentos(argv)
    logging.basicConfig(level=logging.DEBUG if a.verboso else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.remocoes is None and not a.sem_descontaminacao:
        print("RECUSADO: sem --remocoes a preparação recusa. A varredura do DOC-12 "
              "§3.7.9 B é pré-condição do G2; para preparar mesmo assim (fumaça, "
              "piloto de vazão), passe --sem-descontaminacao e o manifesto gravará "
              "mensuravel_no_g2: false.", file=sys.stderr)
        return 2
    try:
        params = ParametrosPreparacao(
            por_lote=a.por_lote, linhas_por_leitura=a.linhas_por_leitura,
            conferir_blake3=not a.sem_conferir_blake3,
            max_fichas=a.max_fichas_por_fonte, semente_arquivos=a.semente_arquivos)
    except ValueError as e:
        print(f"RECUSADO: {e}", file=sys.stderr)
        return 2

    try:
        remocoes = carregar_remocoes(a.remocoes) if a.remocoes is not None else None
        raiz, etapas = ler_cadeia(a.raiz_json, a.etapas, a.base)
        # Todas as etapas antes da primeira: uma varredura parcial recusa aqui, e não
        # depois de horas tokenizando as etapas que ela cobriu.
        if remocoes is not None:
            for etapa in etapas:
                conferir_remocoes(remocoes, etapa, raiz)
    except (RecusaDeDescontaminacao, ErroDeCadeia) as e:
        print(f"RECUSADO: {e}", file=sys.stderr)
        return 2
    if remocoes is not None:
        log.info("remoções %s · sha256 %s… · %d linhas · %s · etapas cobertas %s",
                 remocoes.caminho, remocoes.sha256_remocoes[:16], remocoes.total,
                 remocoes.por_vetor, dict(remocoes.arquivos_varridos))
    else:
        log.warning("SEM DESCONTAMINAÇÃO: as fontes desta preparação não servem para "
                    "medir o ΦGen no G2 (mensuravel_no_g2: false)")

    tok = TokenizadorCPT(a.modelo)
    log.info("tokenizer %s · sha256 %s… · EOS %r = %d · %d ids especiais · %d fichas "
             "adicionadas codificadas como texto", tok.caminho, tok.sha256[:16],
             tok.eos_token, tok.eos, len(tok.especiais), len(tok.como_texto))
    if tok.sha256 != SHA256_TOKENIZER_QWEN3:
        log.warning("o tokenizer.json NÃO é o da Qwen3 registrado no DOC-12 §3.7.5 "
                    "(%s…). O laço confere contra o da base que for treinada.",
                    SHA256_TOKENIZER_QWEN3[:16])

    resumo = []
    for etapa in etapas:
        t0 = time.perf_counter()
        try:
            man = preparar_fonte(etapa, a.saida, tok, raiz_da_cadeia=raiz,
                                 remocoes=remocoes,
                                 sem_descontaminacao=a.sem_descontaminacao,
                                 params=params, recomecar=a.recomecar)
        except (RecusaDeDescontaminacao, ErroDeCadeia) as e:
            print(f"RECUSADO em {etapa.etapa}: {e}", file=sys.stderr)
            return 2
        resumo.append((etapa.etapa, man, time.perf_counter() - t0))

    print()
    print("=" * 78)
    for nome, man, dt in resumo:
        lidos = len(man["arquivos_de_entrada"])
        total = lidos + len(man["arquivos_nao_lidos"])
        print(f"  {nome:<22} {man['n_tokens']:>15,} fichas · {man['n_docs']:>10,} docs · "
              f"{lidos}/{total} arquivos · {dt / 60:.1f} min"
              + (" · teto" if man["teto_atingido"] else ""))
    gb = sum(m["n_tokens"] * 4 + m["n_docs"] * 8 for _, m, _ in resumo) / 1e9
    print(f"  {gb:.2f} GB em {a.saida}")
    print(f"  raiz da cadeia {raiz[:16]}… · mensurável no G2: {remocoes is not None}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
