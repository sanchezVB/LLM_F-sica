"""Descontaminação do corpus do CPT contra os itens do G2 (DOC-12 §3.7.9 B; DOC-04 §6).

- `varredura`: os dois vetores que REMOVEM (13-grama de palavras e forma canônica do
  gabarito), a passada retomável sobre os parquet das etapas e a finalização
  (`remocoes.parquet`, `itens_atingidos.json` lacrado, `relatorio.json`), nas duas
  leituras da frase-feita por itens (por problemas, o padrão, e por itens, a literal).
- `semantico`: o vetor semântico, que só é relatado.

O script é `scripts/varrer_contaminacao.py`. Os itens do G2 só existem em memória; os
parciais da passada e as linhas de `remocoes.parquet` são lacrados até o veredito do ΦGen
(ninguém abre o texto dos documentos listados).
"""

from phifm.corpus.decontaminate.semantico import LIMIARES, pedacos, relatar_similaridade
from phifm.corpus.decontaminate.varredura import (
    ETAPAS,
    FICHAS_MIN,
    LEITURA_PADRAO,
    LEITURAS,
    MAX_DOCUMENTOS,
    MIN_ITENS,
    SEGMENTO_LONGO,
    SPLITS_MMLU,
    ArquivoDoCorpus,
    CadeiaQuebrada,
    Carregadores,
    ContadorDeFichasQwen3,
    Indice,
    IndiceBusca,
    ItemG2,
    N,
    ParciaisIncompletos,
    conferir_normalizacao,
    construir_indice,
    finalizar,
    listar_arquivos,
    montar_itens,
    segmentos_matematicos,
    varrer,
    varrer_textos,
)

__all__ = [
    "ETAPAS", "FICHAS_MIN", "LEITURAS", "LEITURA_PADRAO", "LIMIARES", "MAX_DOCUMENTOS",
    "MIN_ITENS", "N", "SEGMENTO_LONGO", "SPLITS_MMLU",
    "ArquivoDoCorpus", "CadeiaQuebrada", "Carregadores", "ContadorDeFichasQwen3",
    "Indice", "IndiceBusca", "ItemG2", "ParciaisIncompletos",
    "conferir_normalizacao", "construir_indice", "finalizar", "listar_arquivos",
    "montar_itens", "pedacos", "relatar_similaridade", "segmentos_matematicos",
    "varrer", "varrer_textos",
]
