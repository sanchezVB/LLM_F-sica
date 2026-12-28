"""O corpus do CPT do ΦGen: a preparação offline e o fluxo SEM ESTADO. DOC-08 §5 e §7.2.

Sem torch: a preparação roda uma vez, offline, e o fluxo é numpy sobre `memmap`. O
laço (`laco.py`) só pede "o lote do micro-passo `m`" e recebe fichas.

## Por que um módulo novo, e não o `pretrain/dados.py`

O do ΦEnc é para outra carga de trabalho (DOC-08 §1): `uint16` porque o vocabulário
dele tem 40.960 ids, as três marcas de equação do mascaramento, um corpus só e uma
sequência por índice de passo. O ΦGen é a Qwen3, com **151.936 ids — mais que os
65.536 do `uint16`** —, mistura de várias fontes com pesos, validação reservada e
ranks. O que se reaproveita é a ideia, que vem do DOC-08 §7.2 e é a mesma lá e aqui:
**o fluxo não guarda posição, ele calcula**.

## O formato em disco, por fonte

| arquivo | dtype | o quê |
|---|---|---|
| `tokens.u32.bin` | `<u4` | os documentos concatenados, cada um seguido do EOS da base |
| `docs.u64.bin` | `<u8` | o offset (em fichas) do início de cada documento |
| `manifesto.json` | | tokenizer, contagens, entradas com BLAKE3, raiz da cadeia, descontaminação |
| `_progresso.json` | | a retomada da preparação, arquivo de entrada por arquivo de entrada |

Plano e não parquet pelo mesmo motivo do `pretrain/dados.py`: o acesso é aleatório
por offset, e um `scan_parquet` por janela descomprimiria um grupo de linhas inteiro.

## A preparação, e o que ela recusa

1. **Sem as remoções da varredura, recusa** — a menos que se peça
   `sem_descontaminacao`, e então o manifesto grava `mensuravel_no_g2: false`. O
   DOC-12 §3.7.9 B é pré-condição: "Sem ela, o ΦGen não é medido." Um corpus não
   descontaminado não pode chegar ao treino com cara de descontaminado.
2. **As remoções são conferidas antes de usadas:** o SHA-256 dos bytes de
   `remocoes.parquet` tem de bater com `sha256_remocoes` do `relatorio.json` ao lado,
   e a `raiz_da_cadeia` do relatório tem de ser a raiz do corpus que se prepara. Os
   índices de linha só significam alguma coisa no corpus em que foram medidos; uma
   linha fora do arquivo também recusa.
3. **A etapa tem de ter sido varrida, e INTEIRA.** Uma etapa fora da varredura não
   tem linha nenhuma em `remocoes.parquet` — exatamente como uma etapa varrida e
   limpa —, e sairia daqui com `mensuravel_no_g2: true` sem ter sido lida
   (`varrer_contaminacao.py --etapas` aceita parte das etapas). Só o relatório
   distingue os dois casos: `parametros.etapas`, conferido contra as chaves de
   `por_etapa`, diz o que foi varrido, e `por_etapa[etapa].arquivos`, quantos parquet
   — que tem de ser o número de parquet no manifesto da etapa. Etapa fora da
   varredura, ou varrida pela metade, recusa antes de qualquer tokenização
   (`conferir_remocoes`), e o manifesto da fonte grava as etapas cobertas.
4. **O tokenizer é o da base, byte a byte.** O G2 exige o tokenizer idêntico ao da
   base (DOC-12 §3.7.5, sha256 `c0382117…`; ADR-0006 §2.4 item 6): o SHA-256 do
   `tokenizer.json` vai no manifesto, e o laço confere contra o do modelo. Nada de
   estender o vocabulário.
5. **O EOS sai do `tokenizer_config.json` e é conferido contra o `config.json`.** Na
   Qwen3-Base os dois dizem `<|endoftext|>` = 151.643.
6. **Fichas adicionadas escritas no texto viram texto.** Com o padrão do `tokenizers`,
   um artigo que contenha a cadeia `<|endoftext|>` ganharia um EOS no meio, e um que
   contenha `<|im_start|>`, uma ficha de chat. Para as ESPECIAIS, `encode_special_tokens
   = True` faz o tokenizer tratá-las como texto comum. Ele não alcança as adicionadas
   NÃO especiais — na Qwen3-Base, `<tool_call>`, `</tool_call>`, `<|fim_prefix|>`,
   `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`, `<|repo_name|>` e `<|file_sep|>`,
   ids 151.657 a 151.664 —, e um documento de código de `redpajama_math_cs` que cite
   uma delas poria uma ficha de FIM ou de ferramenta no fluxo. Por isso a codificação
   usa um `Tokenizer` montado do MESMO `tokenizer.json` sem essas fichas em
   `added_tokens`: elas saem em pedaços BPE, como qualquer texto, e os ids do
   vocabulário base não mudam (conferido ao montar; nenhuma delas está no vocabulário
   do BPE). O arquivo da base não muda — o SHA-256 do item 4 é o dele —, só o uso. A
   preparação confere que nenhum id de ficha adicionada aparece DENTRO de um
   documento (o único é o EOS que ela mesma põe), e o manifesto registra a política
   (`adicionadas_como_texto`).

Streaming e retomável: lê o parquet por lotes de linhas, nunca o corpus inteiro, e
grava o progresso ao fim de cada arquivo de entrada. Uma preparação interrompida no
meio de um arquivo deixa bytes depois do último progresso; a retomada os corta antes
de continuar (a mesma lição do `pretrain.dados.truncar_ao_progresso`: sem isso, os
documentos do arquivo interrompido entrariam duas vezes, em silêncio).

## O fluxo, função pura de `(semente, passo, micro-lote, rank, configuração)`

- **Janelas.** Cada fonte vira janelas de `L+1` fichas com passo `L`: a janela `j`
  cobre `[j·L, j·L+L+1)`, a entrada é `[:-1]` e o alvo `[1:]`. Documentos são
  empacotados através das fronteiras, separados pelo EOS.
- **Validação reservada.** Uma fração das janelas de cada fonte sai do treino para
  sempre, escolhida por BLOCOS de janelas vizinhas.
- **A mistura.** A sequência global de amostras é cortada em rodadas de
  `amostras_por_rodada`; em cada rodada, cada fonte tem uma cota fixa (pesos ×
  rodada, pelo maior resto), em ordem embaralhada por `(semente, rodada)`.
- **A ordem dentro da fonte.** A `k`-ésima amostra da fonte `f` é a janela
  `perm(semente, f, época)[k mod n]`: uma permutação por época, e uma época é
  exatamente uma passagem (a mesma regra do `pretrain/dados.py`).
- **Ranks.** O passo tem `acumulacao` micro-lotes GLOBAIS; o processo `r` faz os
  micro-lotes `r·(acumulacao/mundo) + j`. Os ranks recebem amostras disjuntas, e o
  lote do passo é o mesmo com um processo ou com dois — a regra do
  `pretrain/laco.py` para o braço em duas GPUs ser comparável ao de uma.

## Decisões que o DOC-08 não especifica, e por quê

**Sem máscara de atenção entre documentos.** O EOS separa; a atenção atravessa. É o
empacotamento comum de pré-treino, e é o único que não exige `position_ids` por
documento no `transformers`. Se a mistura ganhar fonte de documentos curtos, isto
merece medida.

**Validação por blocos de janelas, não por janela.** Uma janela de validação sorteada
sozinha tem as duas vizinhas no treino, e os documentos que ela corta aparecem pela
metade no treino. Em blocos de `bloco_validacao` janelas (padrão 16, 64 mil fichas a
L=4.096) os cortes caem só nas bordas do bloco. Não elimina o vazamento por documento
— isso exigiria separar por documento antes do empacotamento —, reduz por um fator
de `bloco`.

**`semente_validacao` separada da `semente`.** A varredura de LR do §5.3 compara
execuções; se a reserva dependesse da semente do treino, duas execuções com sementes
diferentes seriam medidas em validações diferentes.

**A cota por rodada, e não um sorteio por amostra.** Um sorteio independente por
amostra exigiria contar todas as amostras anteriores para saber a posição dentro da
fonte (O(passo)); com cotas por rodada, a posição sai em O(rodada), e as proporções
são exatas a cada rodada — a tolerância do teste de proporções é a do arredondamento.

**O hash do conteúdo, por arquivo de entrada.** Rehashear 40 GB de fichas a cada
sessão de treino não cabe; a preparação guarda o SHA-256 dos bytes que cada arquivo
de entrada produziu, e o `hash_conteudo` da fonte resume a lista. É ele, e não o
caminho, que entra no hash da configuração de dados: o mesmo corpus em `/kaggle/input`
e em `data/processed` é o mesmo corpus.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import zlib
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

FORMATO = "phifm.cpt.dados/1"
NOME_TOKENS = "tokens.u32.bin"
NOME_DOCS = "docs.u64.bin"
NOME_MANIFESTO = "manifesto.json"
NOME_PROGRESSO = "_progresso.json"
# A interface com a varredura de descontaminação (DOC-12 §3.7.9 B), fixa.
NOME_REMOCOES = "remocoes.parquet"
NOME_RELATORIO = "relatorio.json"
VETORES = ("13grama", "gabarito", "ambos")
COLUNA_TEXTO = "texto"
# As etapas de `MANIFESTO-RAIZ.json` que são texto de treino (ADR-0006 §2.3 e §2.4).
ETAPAS_DO_CORPUS = ("redpajama_fisica", "openwebmath_fisica", "pes2o_fisica",
                    "redpajama_math_cs")

DT_TOKENS = np.dtype("<u4")
DT_DOCS = np.dtype("<u8")

# Sais das sementes, para as três famílias de sorteio não usarem a mesma sequência.
_SAL_MISTURA = 0x4D4958      # "MIX"
_SAL_VALIDACAO = 0x56414C    # "VAL"
_SAL_AVALIACAO = 0x41564C    # "AVL"
_VAZIO = np.zeros(0, dtype=np.int64)


class RecusaDeDescontaminacao(ValueError):
    """A preparação recusou por causa da descontaminação (DOC-12 §3.7.9 B)."""


class ErroDeCadeia(ValueError):
    """O corpus no disco não é o que a cadeia de manifestos atesta (G1.5)."""


# ── pequenos utilitários ─────────────────────────────────────────────────────


def sha256_de_arquivo(caminho: Path) -> str:
    """SHA-256 dos bytes, em blocos de 4 MB. Hexadecimal completo."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while bloco := f.read(4 << 20):
            h.update(bloco)
    return h.hexdigest()


def hash_canonico(obj: Any) -> str:
    """SHA-256 da serialização canônica (chaves ordenadas, sem espaços)."""
    texto = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       default=str)
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def com_retentativas(fn: Callable[[], Any], tentativas: int = 8) -> Any:
    """Repete uma operação de arquivo que o Windows recusou por estar em uso.

    ⚠️ No Windows, renomear ou apagar um arquivo recém-gravado falha de vez em quando
    com `PermissionError` porque outro processo (o antivírus, o indexador) o abriu por
    um instante. Não é erro de lógica, e derrubar uma sessão de treino por isso
    perderia horas de cota.
    """
    for i in range(tentativas):
        try:
            return fn()
        except PermissionError:
            if i == tentativas - 1:
                raise
            time.sleep(0.05 * 2 ** i)
    return None


def escrever_json(caminho: Path, obj: Any) -> None:
    """Grava JSON de forma atômica (arquivo temporário + `os.replace`), UTF-8 e LF.

    LF explícito: o mesmo conteúdo tem de dar os mesmos bytes no Windows e no Linux
    do Kaggle, senão um hash de arquivo muda conforme a máquina.
    """
    caminho = Path(caminho)
    tmp = caminho.with_name(f".{caminho.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    com_retentativas(lambda: os.replace(tmp, caminho))


def ler_json(caminho: Path) -> Any:
    return json.loads(Path(caminho).read_text(encoding="utf-8"))


# ── o tokenizer da base ──────────────────────────────────────────────────────


def eos_do_modelo(dir_modelo: Path, tok: Any) -> tuple[str, int]:
    """`(texto, id)` do EOS, lido do `tokenizer_config.json` e conferido no `config.json`.

    Os dois arquivos podem discordar num modelo mal empacotado, e cada consumidor lê
    um deles: o `llama.cpp` do G2 lê o id do GGUF (que vem do `config.json`), a
    preparação lê o texto. Discordância levanta, em vez de escolher um.
    """
    dir_modelo = Path(dir_modelo)
    token: str | None = None
    tc = dir_modelo / "tokenizer_config.json"
    if tc.exists():
        v = ler_json(tc).get("eos_token")
        token = v.get("content") if isinstance(v, dict) else v
    ids_cfg: list[int] = []
    cf = dir_modelo / "config.json"
    if cf.exists():
        v = ler_json(cf).get("eos_token_id")
        ids_cfg = ([int(x) for x in v] if isinstance(v, list)
                   else ([] if v is None else [int(v)]))
    if token is None and not ids_cfg:
        raise ValueError(
            f"{dir_modelo} não declara EOS nem no tokenizer_config.json nem no "
            "config.json. Sem ele os documentos se emendariam sem separador.")
    if token is not None:
        eos = tok.token_to_id(token)
        if eos is None:
            raise ValueError(f"o eos_token {token!r} do tokenizer_config.json não está "
                             "no vocabulário do tokenizer.json")
        if ids_cfg and eos not in ids_cfg:
            raise ValueError(
                f"EOS discorda: tokenizer_config.json diz {token!r} = {eos}, "
                f"config.json diz eos_token_id={ids_cfg}. Os consumidores leem um ou "
                "outro; treinar com um e avaliar com o outro muda a fronteira de "
                "documento.")
        return str(token), int(eos)
    eos = ids_cfg[0]
    texto = tok.id_to_token(eos)
    if texto is None:
        raise ValueError(f"eos_token_id={eos} do config.json não existe no tokenizer")
    return str(texto), int(eos)


POLITICA_DAS_FICHAS = (
    "fichas adicionadas escritas no texto são codificadas como texto: as especiais por "
    "encode_special_tokens=True, as não especiais (adicionadas_como_texto) por um "
    "Tokenizer montado do mesmo tokenizer.json sem elas em added_tokens; o único id de "
    "ficha adicionada no fluxo é o EOS entre documentos")


def tokenizer_de_codificacao(texto_json: str) -> Any:
    """O `Tokenizer` do mesmo JSON, SEM as fichas adicionadas não especiais.

    Item 6 da docstring do módulo. Fora de `added_tokens`, a cadeia `<tool_call>` não é
    mais separada antes do pré-tokenizador e chega ao BPE como texto. As especiais
    ficam (o EOS continua com o id dele) e são tratadas como texto pelo
    `encode_special_tokens`, ligado aqui.
    """
    from tokenizers import Tokenizer

    d = json.loads(texto_json)
    d["added_tokens"] = [a for a in d.get("added_tokens") or [] if a.get("special")]
    tok = Tokenizer.from_str(json.dumps(d, ensure_ascii=False))
    tok.encode_special_tokens = True
    return tok


class TokenizadorCPT:
    """O `tokenizer.json` da base, configurado para o CPT. Ver a docstring do módulo.

    Dois objetos do mesmo arquivo: `tok`, o da base intocado (o EOS, os ids
    adicionados, o `decode`), e `cod`, o que codifica (item 6 da docstring do
    módulo). Só depende do pacote `tokenizers` (Rust), importado aqui dentro: o fluxo
    não precisa dele.
    """

    def __init__(self, dir_modelo: Path) -> None:
        from tokenizers import Tokenizer

        self.dir = Path(dir_modelo)
        self.caminho = self.dir / "tokenizer.json"
        if not self.caminho.exists():
            raise FileNotFoundError(f"{self.caminho} não existe")
        bruto = self.caminho.read_bytes()
        self.sha256 = hashlib.sha256(bruto).hexdigest()
        texto = bruto.decode("utf-8")
        self.tok = Tokenizer.from_str(texto)
        self.eos_token, self.eos = eos_do_modelo(self.dir, self.tok)
        decod = self.tok.get_added_tokens_decoder()
        self.especiais = sorted(int(i) for i, a in decod.items() if a.special)
        self.adicionados = sorted(int(i) for i in decod)
        self.como_texto = [a.content for i, a in sorted(decod.items()) if not a.special]
        self._adicionados = np.asarray(self.adicionados, dtype=np.int64)
        self.vocab = int(self.tok.get_vocab_size(with_added_tokens=True))
        self.cod = tokenizer_de_codificacao(texto)
        # ⚠️ A promessa do item 6: tirar fichas de `added_tokens` não pode mexer em id
        # nenhum do vocabulário base, nem no das especiais que ficaram (o EOS).
        if self.cod.get_vocab(with_added_tokens=False) != self.tok.get_vocab(
                with_added_tokens=False):
            raise ValueError(f"{self.caminho}: sem as fichas não especiais, o vocabulário "
                             "base mudou; a codificação não seria a da base")
        ficam = {int(i): a.content for i, a in self.cod.get_added_tokens_decoder().items()}
        if ficam != {i: decod[i].content for i in self.especiais}:
            raise ValueError(f"{self.caminho}: as fichas especiais mudaram de id ao montar "
                             "o tokenizer de codificação")
        self._codificar = (getattr(self.cod, "encode_batch_fast", None)
                           or self.cod.encode_batch)

    def codificar(self, textos: list[str]) -> list[np.ndarray]:
        """Ids de cada texto, SEM especiais (nem BOS nem EOS: o EOS vem do escritor)."""
        if not textos:
            return []
        docs = [np.asarray(e.ids, dtype=DT_TOKENS)
                for e in self._codificar(textos, add_special_tokens=False)]
        if self._adicionados.size:
            tudo = np.concatenate(docs) if len(docs) > 1 else docs[0]
            if tudo.size and np.isin(tudo, self._adicionados).any():
                ruins = sorted(set(tudo[np.isin(tudo, self._adicionados)].tolist()))[:5]
                raise ValueError(
                    f"ids de fichas adicionadas {ruins} apareceram DENTRO de um documento. "
                    "O único permitido no fluxo é o EOS entre documentos (item 6 da "
                    "docstring do módulo).")
        return docs

    def como_dict(self) -> dict:
        return {
            "caminho": self.caminho.as_posix(),
            "sha256": self.sha256,
            "eos_token": self.eos_token,
            "eos": self.eos,
            "vocabulario_com_adicionados": self.vocab,
            "ids_especiais": self.especiais,
            "ids_adicionados": self.adicionados,
            "adicionadas_como_texto": self.como_texto,
            "politica": POLITICA_DAS_FICHAS,
        }


# ── as remoções da varredura (DOC-12 §3.7.9 B) ───────────────────────────────


@dataclass(frozen=True)
class Remocoes:
    """As linhas que a varredura mandou tirar, conferidas. Ver `carregar_remocoes`."""

    caminho: str
    sha256_remocoes: str
    sha256_relatorio: str
    raiz_da_cadeia: str
    total: int
    por_vetor: dict[str, int]
    # `{etapa: parquet varridos}`: o que a varredura cobriu, pelo relatório (item 3 da
    # docstring do módulo). Uma etapa fora daqui não foi lida.
    arquivos_varridos: dict[str, int]
    linhas_por_arquivo: dict[tuple[str, str], np.ndarray] = field(repr=False)

    @property
    def etapas_cobertas(self) -> tuple[str, ...]:
        return tuple(sorted(self.arquivos_varridos))

    def linhas(self, etapa: str, arquivo: str) -> np.ndarray:
        """Índices 0-based, ordenados e únicos, das linhas a pular naquele parquet."""
        return self.linhas_por_arquivo.get((etapa, arquivo), _VAZIO)

    def arquivos(self, etapa: str) -> set[str]:
        return {a for (e, a) in self.linhas_por_arquivo if e == etapa}

    def contagem(self, etapa: str) -> int:
        return int(sum(v.size for (e, _), v in self.linhas_por_arquivo.items()
                       if e == etapa))


def cobertura_do_relatorio(relatorio: dict, origem: Path) -> dict[str, int]:
    """`{etapa: parquet varridos}` do `relatorio.json`, com as duas listas conferidas.

    A interface com a varredura: `parametros.etapas` (a lista das etapas varridas) e
    `por_etapa[etapa].arquivos` (quantos parquet dela). As duas têm de nomear as mesmas
    etapas; um relatório que não diz o que cobriu é recusado, porque sem isso uma
    etapa não varrida passaria por limpa (item 3 da docstring do módulo).
    """
    params = relatorio.get("parametros")
    etapas = params.get("etapas") if isinstance(params, dict) else None
    por_etapa = relatorio.get("por_etapa")
    if (not isinstance(etapas, list) or not etapas or not isinstance(por_etapa, dict)
            or not all(isinstance(e, str) and e for e in etapas)):
        raise RecusaDeDescontaminacao(
            f"{origem} não diz que etapas a varredura cobriu ('parametros.etapas' e "
            "'por_etapa'): sem isso, uma etapa fora da varredura sairia marcada como "
            "descontaminada (DOC-12 §3.7.9 B).")
    if len(set(etapas)) != len(etapas) or set(etapas) != set(por_etapa):
        raise RecusaDeDescontaminacao(
            f"{origem}: 'parametros.etapas' {sorted(etapas)} e as chaves de 'por_etapa' "
            f"{sorted(por_etapa)} discordam; o relatório não é coerente consigo mesmo.")
    cobertura: dict[str, int] = {}
    for e in sorted(etapas):
        n = por_etapa[e].get("arquivos") if isinstance(por_etapa[e], dict) else None
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise RecusaDeDescontaminacao(
                f"{origem}: por_etapa[{e!r}]['arquivos'] = {n!r}; a interface pede o "
                "número de parquet varridos da etapa, inteiro e >= 1")
        cobertura[e] = n
    return cobertura


def carregar_remocoes(caminho: Path) -> Remocoes:
    """Lê `remocoes.parquet` da varredura DEPOIS de conferir o SHA-256 dos bytes.

    `caminho` é a pasta da varredura ou o próprio parquet; o `relatorio.json` fica ao
    lado, e dele vêm também as etapas cobertas (`cobertura_do_relatorio`). Lê só
    `etapa`, `arquivo`, `linha` e `vetor`: a coluna `benchmarks` não é necessária
    aqui, e o que não se lê não vaza.
    """
    caminho = Path(caminho)
    pasta, arq = ((caminho, caminho / NOME_REMOCOES) if caminho.is_dir()
                  else (caminho.parent, caminho))
    rel = pasta / NOME_RELATORIO
    for p in (arq, rel):
        if not p.exists():
            raise RecusaDeDescontaminacao(
                f"{p} não existe. A varredura do DOC-12 §3.7.9 B grava "
                f"{NOME_REMOCOES} e {NOME_RELATORIO} na mesma pasta.")
    relatorio = ler_json(rel)
    esperado = relatorio.get("sha256_remocoes")
    raiz = relatorio.get("raiz_da_cadeia")
    if not isinstance(esperado, str) or len(esperado) != 64:
        raise RecusaDeDescontaminacao(f"{rel} não tem 'sha256_remocoes' válido")
    if not isinstance(raiz, str) or not raiz:
        raise RecusaDeDescontaminacao(f"{rel} não tem 'raiz_da_cadeia'")
    obtido = sha256_de_arquivo(arq)
    if obtido != esperado.lower():
        raise RecusaDeDescontaminacao(
            f"o SHA-256 de {arq.name} é {obtido[:16]}… e o relatório da varredura diz "
            f"{esperado[:16]}…. Ou o parquet mudou depois da varredura, ou o relatório "
            "é de outra execução — nos dois casos as remoções não são as atestadas.")
    cobertura = cobertura_do_relatorio(relatorio, rel)

    import polars as pl

    df = pl.read_parquet(arq, columns=["etapa", "arquivo", "linha", "vetor"])
    if df.null_count().sum_horizontal().item():
        raise RecusaDeDescontaminacao(f"{arq.name} tem valores nulos")
    citadas = sorted(set(df["etapa"].unique().to_list()) - set(cobertura))
    if citadas:
        raise RecusaDeDescontaminacao(
            f"{arq.name} manda remover linhas de etapas que o relatório não diz ter "
            f"varrido: {citadas[:3]}. Parquet e relatório não são da mesma varredura.")
    if not df.schema["linha"].is_integer():
        raise RecusaDeDescontaminacao(
            f"a coluna 'linha' de {arq.name} é {df.schema['linha']}, não inteira")
    if df.height and int(df["linha"].min()) < 0:
        raise RecusaDeDescontaminacao(f"{arq.name} tem linha negativa")
    if df.height and df["arquivo"].str.contains("\\", literal=True).any():
        raise RecusaDeDescontaminacao(
            f"{arq.name} tem caminhos com '\\'; a interface pede '/' (relativo à pasta "
            "da etapa)")
    vetores = set(df["vetor"].unique().to_list())
    if vetores - set(VETORES):
        raise RecusaDeDescontaminacao(
            f"vetores desconhecidos em {arq.name}: {sorted(vetores - set(VETORES))}; "
            f"a interface conhece {VETORES}")
    por_vetor = {str(v): int(n) for v, n in df.group_by("vetor").len().iter_rows()}
    grupos = (df.select("etapa", "arquivo", pl.col("linha").cast(pl.Int64))
              .group_by(["etapa", "arquivo"]).agg(pl.col("linha")))
    linhas = {(str(e), str(a)): np.unique(np.asarray(ls, dtype=np.int64))
              for e, a, ls in grupos.iter_rows()}
    return Remocoes(
        caminho=arq.as_posix(), sha256_remocoes=obtido,
        sha256_relatorio=sha256_de_arquivo(rel), raiz_da_cadeia=raiz,
        total=int(sum(v.size for v in linhas.values())), por_vetor=por_vetor,
        arquivos_varridos=cobertura, linhas_por_arquivo=linhas)


# ── a cadeia de manifestos do corpus (G1.5) ──────────────────────────────────


@dataclass(frozen=True)
class ArquivoDeEntrada:
    arquivo: str          # relativo à pasta da etapa, com '/'
    caminho: Path
    blake3: str           # do `checksum_index` do manifesto da etapa


@dataclass(frozen=True)
class EtapaDoCorpus:
    etapa: str
    pasta: Path
    manifesto_rel: str
    manifesto_id: str
    hash_manifesto: str   # BLAKE3 do ARQUIVO de manifesto, conferido contra a raiz
    arquivos: tuple[ArquivoDeEntrada, ...]


def ler_cadeia(raiz_json: Path, etapas: Sequence[str],
               base: Path) -> tuple[str, list[EtapaDoCorpus]]:
    """`(hash_raiz, etapas)` do `MANIFESTO-RAIZ.json`, com a cadeia conferida.

    Confere o que é barato e o que importa aqui: a raiz é derivável da própria lista
    de etapas, e o manifesto de cada etapa pedida tem o BLAKE3 que a raiz registra. O
    BLAKE3 de cada parquet é conferido na preparação, arquivo a arquivo (ver
    `ParametrosPreparacao.conferir_blake3`).

    `base` é a pasta contra a qual os `caminho` da raiz são relativos — a raiz do
    repositório.

    Só os `.parquet` do `checksum_index` são documentos; os `.json` e `.html` das
    pastas das etapas são registros da coleta e da revisão.
    """
    from phifm.core.schema.manifest import canonical_hash
    from phifm.core.schema.reprodutibilidade import ManifestoRaiz, hash_arquivo

    raiz_json, base = Path(raiz_json), Path(base)
    raiz = ManifestoRaiz.model_validate_json(raiz_json.read_text(encoding="utf-8"))
    recalc = canonical_hash([e.model_dump(mode="json") for e in raiz.etapas])
    if recalc != raiz.hash_raiz:
        raise ErroDeCadeia(
            f"{raiz_json.name}: a lista de etapas dá {recalc[:16]}… e o arquivo diz "
            f"{raiz.hash_raiz[:16]}…. A raiz foi editada à mão.")
    por_nome = {e.etapa: e for e in raiz.etapas}
    saida: list[EtapaDoCorpus] = []
    for nome in etapas:
        ref = por_nome.get(nome)
        if ref is None:
            raise ErroDeCadeia(f"a etapa {nome!r} não está em {raiz_json.name}")
        p = base / ref.caminho
        if not p.exists():
            raise ErroDeCadeia(f"o manifesto da etapa {nome!r} não existe: {p}")
        h = hash_arquivo(p)
        if h != ref.hash_manifesto:
            raise ErroDeCadeia(
                f"o manifesto de {nome!r} tem BLAKE3 {h[:16]}… e a raiz registra "
                f"{ref.hash_manifesto[:16]}…. O manifesto mudou depois da raiz.")
        m = ler_json(p)
        pasta = base / m["raiz"]
        if not pasta.is_dir():
            raise ErroDeCadeia(f"a pasta da etapa {nome!r} não existe: {pasta}")
        idx = m.get("checksum_index") or {}
        arquivos = tuple(ArquivoDeEntrada(a, pasta / a, b)
                         for a, b in sorted(idx.items()) if a.endswith(".parquet"))
        if not arquivos:
            raise ErroDeCadeia(f"a etapa {nome!r} não tem .parquet no checksum_index")
        saida.append(EtapaDoCorpus(
            etapa=nome, pasta=pasta, manifesto_rel=ref.caminho,
            manifesto_id=str(m.get("manifesto_id") or ref.manifesto_id),
            hash_manifesto=h, arquivos=arquivos))
    return raiz.hash_raiz, saida


# ── o escritor de uma fonte ──────────────────────────────────────────────────


def truncar_fonte(pasta: Path, n_tokens: int, n_docs: int) -> int:
    """Corta os binários no último ponto REGISTRADO. Devolve os bytes descartados.

    A retomada da preparação depende disto: ver o parágrafo de streaming na docstring
    do módulo.
    """
    descartados = 0
    for nome, alvo in ((NOME_TOKENS, n_tokens * DT_TOKENS.itemsize),
                       (NOME_DOCS, n_docs * DT_DOCS.itemsize)):
        p = Path(pasta) / nome
        if not p.exists():
            if alvo:
                raise ValueError(f"{p} sumiu, e o progresso registra {alvo} bytes nele")
            continue
        excesso = p.stat().st_size - alvo
        if excesso < 0:
            raise ValueError(
                f"{p} tem menos bytes ({p.stat().st_size}) que o progresso registra "
                f"({alvo}): foi truncado por fora. Recomece a preparação desta fonte.")
        if excesso:
            with open(p, "r+b") as f:
                f.truncate(alvo)
            descartados += excesso
    return descartados


class EscritorDeFonte:
    """Acrescenta documentos já tokenizados a `tokens.u32.bin` e `docs.u64.bin`.

    Mantém, por "parte" (um arquivo de entrada), o SHA-256 dos bytes gravados: é o
    que forma o `hash_conteudo` da fonte sem reler o binário.
    """

    def __init__(self, pasta: Path, n_tokens: int = 0, n_docs: int = 0) -> None:
        self.pasta = Path(pasta)
        self.pasta.mkdir(parents=True, exist_ok=True)
        self.descartados = truncar_fonte(self.pasta, n_tokens, n_docs)
        self.n_tokens, self.n_docs = int(n_tokens), int(n_docs)
        self._ft = open(self.pasta / NOME_TOKENS, "ab")  # noqa: SIM115
        self._fd = open(self.pasta / NOME_DOCS, "ab")  # noqa: SIM115
        self._reiniciar_parte()

    def _reiniciar_parte(self) -> None:
        self._ht, self._hd = hashlib.sha256(), hashlib.sha256()
        self._p_fichas = self._p_docs = 0
        self._p_max = -1

    def acrescentar(self, docs: Sequence[np.ndarray], eos: int) -> None:
        if not docs:
            return
        comp = np.fromiter((int(d.size) + 1 for d in docs), dtype=np.int64,
                           count=len(docs))
        inicios = (self.n_tokens + np.concatenate(([0], np.cumsum(comp)[:-1]))
                   ).astype(DT_DOCS)
        fim = np.asarray([eos], dtype=DT_TOKENS)
        partes: list[np.ndarray] = []
        for d in docs:
            partes.append(np.asarray(d, dtype=DT_TOKENS))
            partes.append(fim)
        fichas = np.concatenate(partes)
        bt, bd = fichas.tobytes(), inicios.tobytes()
        self._ft.write(bt)
        self._fd.write(bd)
        self._ht.update(bt)
        self._hd.update(bd)
        self.n_tokens += int(fichas.size)
        self.n_docs += len(docs)
        self._p_fichas += int(fichas.size)
        self._p_docs += len(docs)
        self._p_max = max(self._p_max, int(fichas.max()))

    def fechar_parte(self) -> dict:
        """Sincroniza com o disco e devolve as contas e os hashes desta parte."""
        for f in (self._ft, self._fd):
            f.flush()
            os.fsync(f.fileno())
        parte = {"fichas": self._p_fichas, "docs": self._p_docs,
                 "sha256_fichas": self._ht.hexdigest(),
                 "sha256_docs": self._hd.hexdigest(), "id_maximo": self._p_max}
        self._reiniciar_parte()
        return parte

    def fechar(self) -> None:
        for f in (self._ft, self._fd):
            if not f.closed:
                f.close()

    def __enter__(self) -> EscritorDeFonte:
        return self

    def __exit__(self, *exc: object) -> None:
        self.fechar()


def hash_do_conteudo(partes: Sequence[dict]) -> str:
    """O `hash_conteudo` da fonte: SHA-256 da lista ordenada de partes."""
    h = hashlib.sha256()
    for p in partes:
        h.update(f"{p.get('arquivo', '')}:{p['sha256_fichas']}:{p['sha256_docs']}\n"
                 .encode())
    return h.hexdigest()


def escrever_fonte(pasta: Path, nome: str, docs: Sequence[Sequence[int]], *,
                   eos: int, tokenizer_sha256: str, mensuravel_no_g2: bool = False,
                   origem: str = "sintetica") -> dict:
    """Grava uma fonte inteira a partir de documentos JÁ tokenizados, na memória.

    Para fontes pequenas e sintéticas (os testes, um piloto de fumaça). Não passa
    pelo corpus nem pela descontaminação, e por isso grava `mensuravel_no_g2` como
    pedido e, por padrão, `False`.
    """
    pasta = Path(pasta)
    with EscritorDeFonte(pasta) as esc:
        esc.acrescentar([np.asarray(d, dtype=DT_TOKENS) for d in docs], eos)
        parte = esc.fechar_parte()
        n_tokens, n_docs = esc.n_tokens, esc.n_docs
    man = {
        "formato": FORMATO, "fonte": nome, "origem": origem,
        "completo": True, "teto_atingido": False,
        "n_docs": n_docs, "n_tokens": n_tokens, "id_maximo": parte["id_maximo"],
        "dtype": {"tokens": DT_TOKENS.str, "docs": DT_DOCS.str},
        "hash_conteudo": hash_do_conteudo([{"arquivo": nome, **parte}]),
        "tokenizer": {"sha256": tokenizer_sha256, "eos": int(eos)},
        "raiz_da_cadeia": None, "arquivos_de_entrada": [],
        "descontaminacao": {"aplicada": False,
                            "motivo": f"fonte {origem}, fora do corpus manifestado"},
        "mensuravel_no_g2": bool(mensuravel_no_g2),
    }
    escrever_json(pasta / NOME_MANIFESTO, man)
    return man


# ── a preparação de uma etapa do corpus ──────────────────────────────────────


@dataclass(frozen=True)
class ParametrosPreparacao:
    # Documentos por `encode_batch`: o Rust do `tokenizers` paraleliza dentro do lote.
    por_lote: int = 256
    # Linhas por leitura do parquet. Um artigo do peS2o tem dezenas de KB; 1.024
    # linhas são dezenas de MB de texto na memória, não o arquivo.
    linhas_por_leitura: int = 1024
    # BLAKE3 de cada parquet contra o `checksum_index`: uma leitura a mais por
    # arquivo, e é o que liga as fichas ao corpus atestado pela raiz.
    conferir_blake3: bool = True
    # Teto de fichas por fonte. ⚠️ Com teto, os arquivos são SORTEADOS: a lição de
    # `preparar_dados_phienc.py` (as primeiras partes não representam o corpus).
    max_fichas: int | None = None
    semente_arquivos: int | None = None

    def __post_init__(self) -> None:
        if self.por_lote < 1 or self.linhas_por_leitura < 1:
            raise ValueError("por_lote e linhas_por_leitura têm de ser >= 1")
        if self.max_fichas is not None:
            if self.max_fichas < 1:
                raise ValueError(f"max_fichas={self.max_fichas}")
            if self.semente_arquivos is None:
                raise ValueError(
                    "com max_fichas, passe semente_arquivos: pegar os primeiros "
                    "arquivos de uma etapa enviesa a fatia (as partes não são "
                    "intercambiáveis — ver scripts/preparar_dados_phienc.py)")


def ordem_dos_arquivos(etapa: EtapaDoCorpus,
                       params: ParametrosPreparacao) -> list[ArquivoDeEntrada]:
    """A ordem de leitura: a do disco sem teto, sorteada por semente com teto."""
    arquivos = list(etapa.arquivos)
    if params.semente_arquivos is None:
        return arquivos
    rng = np.random.default_rng([params.semente_arquivos, zlib.crc32(etapa.etapa.encode())])
    return [arquivos[i] for i in rng.permutation(len(arquivos))]


def _pertence(indices: np.ndarray, ordenado: np.ndarray) -> np.ndarray:
    """Máscara de `indices` que estão em `ordenado` (ordenado e único)."""
    if ordenado.size == 0:
        return np.zeros(indices.size, dtype=bool)
    pos = np.minimum(np.searchsorted(ordenado, indices), ordenado.size - 1)
    return ordenado[pos] == indices


def _preparar_arquivo(arq: ArquivoDeEntrada, esc: EscritorDeFonte, tok: Any,
                      remover: np.ndarray, params: ParametrosPreparacao) -> dict:
    import pyarrow.parquet as pq

    conferido = False
    if params.conferir_blake3:
        from phifm.core.schema.reprodutibilidade import hash_arquivo

        h = hash_arquivo(arq.caminho)
        if h != arq.blake3:
            raise ErroDeCadeia(
                f"{arq.arquivo}: BLAKE3 {h[:16]}… e o manifesto da etapa registra "
                f"{arq.blake3[:16]}…. O parquet mudou depois do manifesto; as linhas "
                "da varredura não se aplicariam a ele.")
        conferido = True
    pf = pq.ParquetFile(arq.caminho)
    if COLUNA_TEXTO not in pf.schema_arrow.names:
        raise ValueError(f"{arq.arquivo} não tem a coluna {COLUNA_TEXTO!r}")
    n = int(pf.metadata.num_rows)
    if remover.size and int(remover[-1]) >= n:
        raise RecusaDeDescontaminacao(
            f"a varredura manda remover a linha {int(remover[-1])} de {arq.arquivo}, "
            f"que tem {n} linhas: ela foi medida em outro arquivo")
    off = removidas = vazias = 0
    for lote in pf.iter_batches(batch_size=params.linhas_por_leitura,
                                columns=[COLUNA_TEXTO]):
        textos = lote.column(0).to_pylist()
        fora = _pertence(np.arange(off, off + len(textos), dtype=np.int64), remover)
        manter: list[str] = []
        for t, f in zip(textos, fora, strict=True):
            if f:
                removidas += 1
            elif not t:
                vazias += 1
            else:
                manter.append(t)
        for i in range(0, len(manter), params.por_lote):
            esc.acrescentar(tok.codificar(manter[i:i + params.por_lote]), tok.eos)
        off += len(textos)
    if off != n or removidas != remover.size:
        raise ValueError(f"{arq.arquivo}: li {off} de {n} linhas e removi {removidas} "
                         f"de {remover.size}")
    return {"arquivo": arq.arquivo, "blake3": arq.blake3, "blake3_conferido": conferido,
            "linhas": n, "linhas_removidas": removidas, "linhas_vazias": vazias,
            **esc.fechar_parte()}


def conferir_remocoes(remocoes: Remocoes, etapa: EtapaDoCorpus,
                      raiz_da_cadeia: str) -> None:
    """As remoções valem para esta etapa? Senão, `RecusaDeDescontaminacao`.

    Três conferências baratas, antes de tokenizar qualquer coisa (o script as faz em
    TODAS as etapas pedidas antes de começar a primeira, para não recusar a quarta
    depois de horas na terceira):

    1. a varredura foi medida na raiz do corpus que se prepara (item 2 da docstring);
    2. ela cobriu a etapa, e inteira: o número de parquet que leu é o do manifesto da
       etapa (item 3). Uma etapa não varrida não tem linha nas remoções, e passaria
       por limpa;
    3. os arquivos que ela cita existem na etapa.
    """
    if remocoes.raiz_da_cadeia != raiz_da_cadeia:
        raise RecusaDeDescontaminacao(
            f"a varredura foi medida na raiz {remocoes.raiz_da_cadeia[:16]}… e o "
            f"corpus é o da raiz {raiz_da_cadeia[:16]}…. Os índices de linha são "
            "do corpus em que foram medidos; refaça a varredura.")
    varridos = remocoes.arquivos_varridos.get(etapa.etapa)
    if varridos is None:
        raise RecusaDeDescontaminacao(
            f"a varredura não cobriu a etapa {etapa.etapa!r} (cobriu "
            f"{list(remocoes.etapas_cobertas)}): sem linhas nas remoções, ela passaria "
            "por limpa sem ter sido lida. Refaça a varredura com a etapa, ou prepare-a "
            "sem descontaminação (mensuravel_no_g2: false).")
    if varridos != len(etapa.arquivos):
        raise RecusaDeDescontaminacao(
            f"a varredura leu {varridos} parquet da etapa {etapa.etapa!r}, e o manifesto "
            f"da etapa tem {len(etapa.arquivos)}: coberta pela metade. Os parquet não "
            "varridos passariam por limpos; refaça a varredura com a etapa inteira.")
    conhecidos = {a.arquivo for a in etapa.arquivos}
    estranhos = sorted(remocoes.arquivos(etapa.etapa) - conhecidos)
    if estranhos:
        raise RecusaDeDescontaminacao(
            f"a varredura cita arquivos que a etapa {etapa.etapa!r} não tem: "
            f"{estranhos[:3]}")


def preparar_fonte(etapa: EtapaDoCorpus, saida: Path, tok: Any, *,
                   raiz_da_cadeia: str, remocoes: Remocoes | None = None,
                   sem_descontaminacao: bool = False,
                   params: ParametrosPreparacao | None = None,
                   recomecar: bool = False,
                   ao_terminar_arquivo: Callable[[dict], None] | None = None) -> dict:
    """Tokeniza uma etapa do corpus em `saida/<etapa>/`. Devolve o manifesto.

    `tok` é um `TokenizadorCPT` (ou qualquer objeto com `codificar`, `eos`, `sha256`
    e `como_dict`). `ao_terminar_arquivo` é chamado com as contas de cada arquivo de
    entrada depois que o progresso foi gravado.
    """
    params = params or ParametrosPreparacao()
    if remocoes is None and not sem_descontaminacao:
        raise RecusaDeDescontaminacao(
            "sem as remoções da varredura a preparação recusa: o DOC-12 §3.7.9 B é "
            "pré-condição, e sem ela o ΦGen não é medido. Passe as remoções, ou peça "
            "explicitamente a preparação sem descontaminação — o manifesto gravará "
            "mensuravel_no_g2: false.")
    if remocoes is not None and sem_descontaminacao:
        raise ValueError("remoções e sem_descontaminacao ao mesmo tempo")
    if remocoes is not None:
        conferir_remocoes(remocoes, etapa, raiz_da_cadeia)

    pasta = Path(saida) / etapa.etapa
    pasta.mkdir(parents=True, exist_ok=True)
    ordem = ordem_dos_arquivos(etapa, params)
    identidade = {
        "formato": FORMATO, "etapa": etapa.etapa, "hash_manifesto": etapa.hash_manifesto,
        "raiz_da_cadeia": raiz_da_cadeia, "tokenizer_sha256": tok.sha256, "eos": tok.eos,
        # A política das fichas adicionadas (item 6): outra política, outras fichas.
        "adicionadas_como_texto": tok.como_dict().get("adicionadas_como_texto"),
        "sha256_remocoes": remocoes.sha256_remocoes if remocoes else None,
        "sem_descontaminacao": bool(sem_descontaminacao),
        "ordem": [a.arquivo for a in ordem],
    }
    prog_p = pasta / NOME_PROGRESSO
    prog: dict[str, Any] = {"identidade": identidade, "arquivos": [], "n_tokens": 0,
                            "n_docs": 0}
    if recomecar:
        for nome in (NOME_TOKENS, NOME_DOCS, NOME_MANIFESTO, NOME_PROGRESSO):
            (pasta / nome).unlink(missing_ok=True)
    elif prog_p.exists():
        anterior = ler_json(prog_p)
        if anterior.get("identidade") != identidade:
            difere = sorted(k for k in identidade
                            if anterior.get("identidade", {}).get(k) != identidade[k])
            raise ValueError(
                f"o progresso em {prog_p} é de outra preparação (diferem: {difere}). "
                "Retomar emendaria fichas de duas preparações no mesmo binário; use "
                "recomecar.")
        prog = anterior
    feitos = {a["arquivo"] for a in prog["arquivos"]}
    pendentes = [a for a in ordem if a.arquivo not in feitos]
    teto = (params.max_fichas is not None and int(prog["n_tokens"]) >= params.max_fichas)
    if pendentes and not teto:
        # O manifesto antigo descreveria menos fichas que o binário durante o trabalho.
        (pasta / NOME_MANIFESTO).unlink(missing_ok=True)

    with EscritorDeFonte(pasta, int(prog["n_tokens"]), int(prog["n_docs"])) as esc:
        if esc.descartados:
            log.warning("%s: %s bytes depois do último progresso descartados (arquivo "
                        "interrompido)", etapa.etapa, f"{esc.descartados:,}")
        for arq in pendentes:
            if params.max_fichas is not None and esc.n_tokens >= params.max_fichas:
                teto = True
                break
            t0 = time.perf_counter()
            info = _preparar_arquivo(arq, esc, tok,
                                     remocoes.linhas(etapa.etapa, arq.arquivo)
                                     if remocoes else _VAZIO, params)
            prog["arquivos"].append(info)
            prog["n_tokens"], prog["n_docs"] = esc.n_tokens, esc.n_docs
            escrever_json(prog_p, prog)
            dt = time.perf_counter() - t0
            log.info("%s · %s · %s fichas · %s docs (−%d removidos) · %.0f mil fichas/s",
                     etapa.etapa, arq.arquivo, f"{info['fichas']:,}", f"{info['docs']:,}",
                     info["linhas_removidas"], info["fichas"] / max(dt, 1e-9) / 1e3)
            if ao_terminar_arquivo is not None:
                ao_terminar_arquivo(info)
        n_tokens, n_docs = esc.n_tokens, esc.n_docs

    partes = prog["arquivos"]
    completo = len(partes) == len(ordem)
    if params.max_fichas is not None and n_tokens >= params.max_fichas:
        teto = True
    if remocoes is not None:
        desc = {"aplicada": True, "remocoes": remocoes.caminho,
                "sha256_remocoes": remocoes.sha256_remocoes,
                "sha256_relatorio": remocoes.sha256_relatorio,
                "raiz_da_cadeia_da_varredura": remocoes.raiz_da_cadeia,
                # O que a varredura cobriu (item 3): esta etapa, com todos os parquet
                # do manifesto dela — conferido em `conferir_remocoes`.
                "etapas_cobertas_pela_varredura": list(remocoes.etapas_cobertas),
                "arquivos_varridos_por_etapa": dict(remocoes.arquivos_varridos),
                "arquivos_varridos_nesta_etapa": remocoes.arquivos_varridos[etapa.etapa],
                "arquivos_no_manifesto_da_etapa": len(etapa.arquivos),
                "linhas_removidas_nesta_fonte": int(sum(p["linhas_removidas"]
                                                        for p in partes)),
                "linhas_removidas_na_varredura_para_esta_etapa":
                    remocoes.contagem(etapa.etapa),
                "remocoes_por_vetor_na_varredura": remocoes.por_vetor,
                "regra": "DOC-12 §3.7.9 B"}
    else:
        desc = {"aplicada": False,
                "motivo": ("preparada sem a varredura do DOC-12 §3.7.9 B, a pedido. "
                           "Sem ela o ΦGen não é medido no G2.")}
    manifesto = {
        "formato": FORMATO, "fonte": etapa.etapa, "origem": "corpus",
        "completo": completo, "teto_atingido": teto,
        "n_docs": n_docs, "n_tokens": n_tokens,
        "id_maximo": max((int(p["id_maximo"]) for p in partes), default=-1),
        "dtype": {"tokens": DT_TOKENS.str, "docs": DT_DOCS.str},
        "hash_conteudo": hash_do_conteudo(partes),
        "tokenizer": tok.como_dict(),
        "etapa": {"nome": etapa.etapa, "manifesto": etapa.manifesto_rel,
                  "manifesto_id": etapa.manifesto_id,
                  "hash_manifesto_blake3": etapa.hash_manifesto},
        "raiz_da_cadeia": raiz_da_cadeia,
        "arquivos_de_entrada": partes,
        "arquivos_nao_lidos": [a.arquivo for a in ordem
                               if a.arquivo not in {p["arquivo"] for p in partes}],
        "parametros": {**asdict(params), "ordem": identidade["ordem"]},
        "descontaminacao": desc,
        "mensuravel_no_g2": remocoes is not None,
        "git_sha": _git_sha(),
    }
    escrever_json(pasta / NOME_MANIFESTO, manifesto)
    return manifesto


def _git_sha() -> str:
    sha = os.environ.get("PHIFM_GIT_SHA")
    if sha:
        return sha
    from phifm.core.schema.reprodutibilidade import git_sha_curto

    return git_sha_curto()


# ── o fluxo SEM ESTADO ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class ConfigMistura:
    fontes: tuple[str, ...]
    pesos: tuple[float, ...]
    contexto: int = 4096
    # Sequências por micro-lote, e micro-lotes por passo (GLOBAIS: com dois processos
    # cada um faz metade). O lote do passo tem `micro_lote × acumulacao` janelas.
    micro_lote: int = 1
    acumulacao: int = 1
    semente: int = 17
    semente_validacao: int = 0
    frac_validacao: float = 0.001
    bloco_validacao: int = 16
    amostras_por_rodada: int = 1000

    def __post_init__(self) -> None:
        object.__setattr__(self, "fontes", tuple(str(f) for f in self.fontes))
        object.__setattr__(self, "pesos", tuple(float(p) for p in self.pesos))
        if not self.fontes or len(self.fontes) != len(self.pesos):
            raise ValueError(f"{len(self.fontes)} fontes e {len(self.pesos)} pesos")
        if any(not p > 0 for p in self.pesos):
            raise ValueError(f"pesos={self.pesos}: todos positivos (tire a fonte em vez "
                             "de dar peso zero)")
        for nome in ("contexto", "micro_lote", "acumulacao", "bloco_validacao",
                     "amostras_por_rodada"):
            if getattr(self, nome) < 1:
                raise ValueError(f"{nome}={getattr(self, nome)} tem de ser >= 1")
        if self.semente < 0 or self.semente_validacao < 0:
            raise ValueError("sementes têm de ser >= 0")
        if not 0.0 <= self.frac_validacao < 0.5:
            raise ValueError(f"frac_validacao={self.frac_validacao} fora de [0; 0,5)")

    @property
    def amostras_por_passo(self) -> int:
        return self.micro_lote * self.acumulacao

    @property
    def fichas_por_passo(self) -> int:
        """Fichas de ALVO por passo: `L` por janela (a janela tem `L+1`)."""
        return self.amostras_por_passo * self.contexto


def repartir(total: int, pesos: Sequence[float]) -> np.ndarray:
    """Cotas inteiras proporcionais aos pesos, somando `total` (maior resto).

    >>> repartir(1000, [0.45, 0.25, 0.15, 0.15]).tolist()
    [450, 250, 150, 150]
    >>> repartir(10, [1, 1, 1]).tolist()
    [4, 3, 3]
    """
    w = np.asarray(pesos, dtype=np.float64)
    exato = w / w.sum() * total
    base = np.floor(exato).astype(np.int64)
    resto = int(total - base.sum())
    if resto:
        base[np.argsort(-(exato - base), kind="stable")[:resto]] += 1
    return base


def separar_validacao(n_janelas: int, bloco: int, frac: float, semente_validacao: int,
                      id_fonte: int) -> tuple[np.ndarray, np.ndarray]:
    """`(treino, validacao)`: índices de janela, ordenados e disjuntos.

    A validação são blocos inteiros de `bloco` janelas vizinhas, sorteados por
    `(semente_validacao, fonte)`. Ver "Validação por blocos" na docstring do módulo.
    """
    todas = np.arange(n_janelas, dtype=np.int64)
    if frac == 0.0:
        return todas, _VAZIO
    n_blocos = -(-n_janelas // bloco)
    n_val = max(1, int(np.floor(frac * n_blocos + 0.5)))
    if n_val >= n_blocos:
        raise ValueError(
            f"{n_janelas} janelas em {n_blocos} blocos de {bloco}: reservar {n_val} "
            "bloco(s) para a validação não deixaria treino. Reduza bloco_validacao ou "
            "frac_validacao, ou prepare mais dados.")
    rng = np.random.default_rng([semente_validacao, id_fonte, _SAL_VALIDACAO])
    blocos = rng.permutation(n_blocos)[:n_val]
    marca = np.isin(todas // bloco, blocos)
    return todas[~marca], todas[marca]


class Fonte:
    """Uma fonte preparada, em `memmap`. Só leitura."""

    def __init__(self, pasta: Path, *, contexto: int, frac_validacao: float = 0.001,
                 bloco_validacao: int = 16, semente_validacao: int = 0) -> None:
        self.pasta = Path(pasta)
        man_p = self.pasta / NOME_MANIFESTO
        if not man_p.exists():
            raise FileNotFoundError(
                f"{man_p} não existe: a fonte não foi preparada, ou a preparação não "
                "terminou (há só o _progresso.json). Rode scripts/preparar_cpt.py — o "
                "laço não tokeniza, de propósito.")
        self.manifesto = ler_json(man_p)
        if self.manifesto.get("formato") != FORMATO:
            raise ValueError(f"{man_p}: formato {self.manifesto.get('formato')!r}, "
                             f"esperado {FORMATO!r}")
        self.nome = str(self.manifesto["fonte"])
        self.n_tokens = int(self.manifesto["n_tokens"])
        self.n_docs = int(self.manifesto["n_docs"])
        for arq, dt, n in ((NOME_TOKENS, DT_TOKENS, self.n_tokens),
                           (NOME_DOCS, DT_DOCS, self.n_docs)):
            p = self.pasta / arq
            tam = p.stat().st_size if p.exists() else -1
            if tam != dt.itemsize * n:
                raise ValueError(
                    f"{p} tem {tam:,} bytes e o manifesto declara {n:,} × "
                    f"{dt.itemsize}. Preparação interrompida, ou arquivo trocado: "
                    "treinar sobre um prefixo silencioso mudaria a política de épocas.")
        self.contexto = int(contexto)
        self.n_janelas = max((self.n_tokens - 1) // self.contexto, 0)
        if self.n_janelas < 1:
            raise ValueError(f"{self.nome}: {self.n_tokens} fichas não dão uma janela "
                             f"de {self.contexto + 1}")
        self.id = zlib.crc32(self.nome.encode("utf-8"))
        self.tokens = np.memmap(self.pasta / NOME_TOKENS, dtype=DT_TOKENS, mode="r",
                                shape=(self.n_tokens,))
        self.treino, self.validacao = separar_validacao(
            self.n_janelas, bloco_validacao, frac_validacao, semente_validacao, self.id)

    def janela(self, j: int) -> np.ndarray:
        """As `L+1` fichas da janela `j`, em int64 (o que o `nn.Embedding` quer)."""
        if not 0 <= j < self.n_janelas:
            raise IndexError(f"janela {j} fora de [0, {self.n_janelas})")
        a = j * self.contexto
        return np.asarray(self.tokens[a:a + self.contexto + 1], dtype=np.int64)

    @property
    def tokenizer_sha256(self) -> str:
        return str(self.manifesto.get("tokenizer", {}).get("sha256", ""))

    @property
    def eos(self) -> int:
        return int(self.manifesto.get("tokenizer", {}).get("eos", -1))

    @property
    def id_maximo(self) -> int:
        return int(self.manifesto.get("id_maximo", -1))

    @property
    def mensuravel_no_g2(self) -> bool:
        return bool(self.manifesto.get("mensuravel_no_g2", False))

    def identidade(self) -> dict:
        return {"nome": self.nome, "hash_conteudo": self.manifesto.get("hash_conteudo"),
                "n_tokens": self.n_tokens, "n_docs": self.n_docs,
                "tokenizer_sha256": self.tokenizer_sha256}


class Mistura:
    """O fluxo do CPT: amostra `g` → `(fonte, janela)`, sem estado. DOC-08 §7.2."""

    _MAX_RODADAS = 8

    def __init__(self, cfg: ConfigMistura, fontes: Sequence[Fonte] | None = None) -> None:
        self.cfg = cfg
        self.fontes: list[Fonte] = list(fontes) if fontes is not None else [
            Fonte(Path(p), contexto=cfg.contexto, frac_validacao=cfg.frac_validacao,
                  bloco_validacao=cfg.bloco_validacao,
                  semente_validacao=cfg.semente_validacao) for p in cfg.fontes]
        if len(self.fontes) != len(cfg.pesos):
            raise ValueError(f"{len(self.fontes)} fontes e {len(cfg.pesos)} pesos")
        nomes = [f.nome for f in self.fontes]
        if len(set(nomes)) != len(nomes):
            raise ValueError(f"fontes com o mesmo nome: {nomes}")
        if any(f.contexto != cfg.contexto for f in self.fontes):
            raise ValueError("as fontes foram abertas com outro contexto")
        shas = {f.tokenizer_sha256 for f in self.fontes}
        if len(shas) != 1:
            raise ValueError(
                f"as fontes foram preparadas com tokenizers diferentes: {sorted(shas)}. "
                "Misturá-las poria ids de dois vocabulários no mesmo lote.")
        eoses = {f.eos for f in self.fontes}
        if len(eoses) != 1:
            raise ValueError(f"as fontes têm EOS diferentes: {sorted(eoses)}")
        self.cotas = repartir(cfg.amostras_por_rodada, cfg.pesos)
        if (self.cotas == 0).any():
            raise ValueError(
                f"cotas {self.cotas.tolist()} por rodada de {cfg.amostras_por_rodada}: "
                "alguma fonte não seria amostrada. Aumente amostras_por_rodada.")
        self._base_rodada = np.repeat(np.arange(len(self.fontes)), self.cotas)
        self._rodadas: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._perms: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()

    # ── a mistura ───────────────────────────────────────────────────────────

    def _rodada(self, r: int) -> tuple[np.ndarray, np.ndarray]:
        """`(fonte de cada posição, ocorrência dela na rodada)`. Pura em `(semente, r)`."""
        if r in self._rodadas:
            self._rodadas.move_to_end(r)
            return self._rodadas[r]
        rng = np.random.default_rng([self.cfg.semente, _SAL_MISTURA, r])
        ordem = rng.permutation(self._base_rodada)
        oc = np.empty(ordem.size, dtype=np.int64)
        for f in range(len(self.fontes)):
            pos = np.flatnonzero(ordem == f)
            oc[pos] = np.arange(pos.size)
        self._rodadas[r] = (ordem, oc)
        if len(self._rodadas) > self._MAX_RODADAS:
            self._rodadas.popitem(last=False)
        return ordem, oc

    def _permutacao(self, f: int, epoca: int) -> np.ndarray:
        """A ordem das janelas de treino da fonte `f` na época. Pura."""
        chave = (f, epoca)
        if chave in self._perms:
            self._perms.move_to_end(chave)
            return self._perms[chave]
        rng = np.random.default_rng([self.cfg.semente, self.fontes[f].id, epoca])
        perm = rng.permutation(self.fontes[f].treino.size)
        self._perms[chave] = perm
        if len(self._perms) > 2 * len(self.fontes):
            self._perms.popitem(last=False)
        return perm

    def amostra(self, g: int) -> tuple[int, int]:
        """`(índice da fonte, índice da janela)` da amostra global `g`."""
        if g < 0:
            raise ValueError(f"amostra {g} negativa")
        r, q = divmod(g, self.cfg.amostras_por_rodada)
        ordem, oc = self._rodada(r)
        f = int(ordem[q])
        k = r * int(self.cotas[f]) + int(oc[q])
        fonte = self.fontes[f]
        epoca, p = divmod(k, fonte.treino.size)
        return f, int(fonte.treino[self._permutacao(f, epoca)[p]])

    # ── passos, micro-lotes e ranks ─────────────────────────────────────────

    def micro_global(self, passo: int, micro_local: int = 0, rank: int = 0,
                     mundo: int = 1) -> int:
        """O índice GLOBAL do micro-lote `micro_local` do processo `rank`."""
        if passo < 0:
            raise ValueError(f"passo={passo} negativo")
        if self.cfg.acumulacao % mundo:
            raise ValueError(
                f"acumulação {self.cfg.acumulacao} não se divide por {mundo} processos: "
                "o lote do passo mudaria com o número de processos")
        local = self.cfg.acumulacao // mundo
        if not 0 <= micro_local < local or not 0 <= rank < mundo:
            raise ValueError(f"micro_local={micro_local}, rank={rank} fora do passo")
        return passo * self.cfg.acumulacao + rank * local + micro_local

    def indices_do_micro(self, m: int) -> list[tuple[int, int]]:
        g0 = m * self.cfg.micro_lote
        return [self.amostra(g0 + i) for i in range(self.cfg.micro_lote)]

    def lote_do_micro(self, m: int) -> tuple[np.ndarray, np.ndarray]:
        """`(fichas (micro_lote, L+1) int64, fonte de cada linha)` do micro-lote global `m`."""
        idx = self.indices_do_micro(m)
        fichas = np.stack([self.fontes[f].janela(j) for f, j in idx])
        return fichas, np.asarray([f for f, _ in idx], dtype=np.int64)

    def lote(self, passo: int, micro_local: int = 0, rank: int = 0,
             mundo: int = 1) -> tuple[np.ndarray, np.ndarray]:
        return self.lote_do_micro(self.micro_global(passo, micro_local, rank, mundo))

    # ── contabilidade ───────────────────────────────────────────────────────

    def amostras_por_fonte_ate(self, n_amostras: int) -> np.ndarray:
        """Quantas das primeiras `n_amostras` amostras globais vieram de cada fonte."""
        r, q = divmod(int(n_amostras), self.cfg.amostras_por_rodada)
        cont = r * self.cotas.astype(np.int64)
        if q:
            cont = cont + np.bincount(self._rodada(r)[0][:q], minlength=len(self.fontes))
        return cont

    def contagem_do_passo(self, passo: int) -> np.ndarray:
        """Amostras de cada fonte no lote GLOBAL do passo (igual em todo rank)."""
        s = self.cfg.amostras_por_passo
        return self.amostras_por_fonte_ate((passo + 1) * s) - self.amostras_por_fonte_ate(
            passo * s)

    def epocas_ate(self, passos: int) -> dict[str, float]:
        """Épocas consumidas de cada fonte pelos passos `[0, passos)` do fluxo.

        É a posição no fluxo: inclui passos pulados por uma volta de pico, cujos
        dados foram descartados, e por isso pode passar das fichas de fato treinadas.
        """
        cont = self.amostras_por_fonte_ate(passos * self.cfg.amostras_por_passo)
        return {f.nome: float(c) / f.treino.size for f, c in zip(self.fontes, cont,
                                                                    strict=True)}

    # ── validação ───────────────────────────────────────────────────────────

    def janelas_de_validacao(self, f: int, n_max: int | None = None) -> np.ndarray:
        """As janelas reservadas da fonte `f` que a validação periódica usa.

        Um subconjunto fixo por `(semente_validacao, fonte)`: a mesma régua em toda
        avaliação da execução e entre execuções da varredura.
        """
        v = self.fontes[f].validacao
        if n_max is None or n_max >= v.size:
            return v
        rng = np.random.default_rng([self.cfg.semente_validacao, self.fontes[f].id,
                                     _SAL_AVALIACAO])
        return np.sort(v[rng.permutation(v.size)[:n_max]])

    # ── identidade ──────────────────────────────────────────────────────────

    def identidade(self) -> dict:
        """O que define o fluxo. Sem caminhos: ver "hash do conteúdo" na docstring."""
        c = self.cfg
        return {"formato": FORMATO, "contexto": c.contexto, "micro_lote": c.micro_lote,
                "acumulacao": c.acumulacao, "semente": c.semente,
                "semente_validacao": c.semente_validacao,
                "frac_validacao": c.frac_validacao, "bloco_validacao": c.bloco_validacao,
                "amostras_por_rodada": c.amostras_por_rodada,
                "fontes": [{**f.identidade(), "peso": p, "cota": int(q)}
                           for f, p, q in zip(self.fontes, c.pesos, self.cotas,
                                              strict=True)]}

    def hash(self) -> str:
        return hash_canonico(self.identidade())

    @property
    def mensuravel_no_g2(self) -> bool:
        return all(f.mensuravel_no_g2 for f in self.fontes)

    def como_dict(self) -> dict:
        """Para o manifesto da execução: a identidade e o que cada fonte declara."""
        return {
            **self.identidade(), "hash": self.hash(),
            "mensuravel_no_g2": self.mensuravel_no_g2,
            "fichas_por_passo": self.cfg.fichas_por_passo,
            "detalhe_das_fontes": [{
                "nome": f.nome, "pasta": f.pasta.as_posix(),
                "sha256_manifesto": sha256_de_arquivo(f.pasta / NOME_MANIFESTO),
                "n_janelas": f.n_janelas, "janelas_de_treino": int(f.treino.size),
                "janelas_de_validacao": int(f.validacao.size),
                "completo": f.manifesto.get("completo"),
                "teto_atingido": f.manifesto.get("teto_atingido"),
                "raiz_da_cadeia": f.manifesto.get("raiz_da_cadeia"),
                "descontaminacao": f.manifesto.get("descontaminacao"),
                "mensuravel_no_g2": f.mensuravel_no_g2,
            } for f in self.fontes],
        }
