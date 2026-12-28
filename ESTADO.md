# Estado do projeto — 2026-12-28

Ponto de retomada para migração de máquina. Instalação em [SETUP.md](SETUP.md).

## Onde estamos

**Corpus de projeto:** completo. 19 documentos + 1 ADR, cobrindo os 20 pipelines.

| Sprint | Estado | Observação |
|---|---|---|
| **S1** · tabela mestra de metadados | 🟢 completo | 1,59 M arXiv + 4,61 M obras; junção de **99,1%** |
| **S2** · classificador de Física | 🟢 completo | subárea + `is_physics`; acurácia **0,954** com os 4 domínios, FP 2,4–3,7% em cada |
| **S3** · fatias do HuggingFace | 🟢 **27,75 B tokens** | RedPajama 10,54 B + OpenWebMath 2,62 B + **peS2o 14,60 B**, custo zero. S3b: o RedPajama **degrada 16,6%** |
| **ΦEmb** | 🟢 **G1.1 ✅ / G1.2 ✅** | nDCG@10 **0,6223** contra 0,5788 do GTE-large — **+0,044** a 1/14,8 dos parâmetros, teto do protocolo **1,0000**. Supera nas **quatro** métricas; em recall@1 o pareado dá p=0,065, então esse ainda não é estabelecido |
| **T1a** · volume × diversidade | 🟢 **−0,052 → +0,044** | cinco runs, uma variável cada. Sinal de platô no 6 M: **15 avaliações consecutivas abaixo do pico** e queda de 1%, contra ≤1 ponto e ~0 nos outros três |
| **Recuperador do sistema** | 🟢 trocado e a cadeia remedida | `phiemb-do-sistema` (6 M), **+0,098** no G1. Mas a cadeia foi de 0,1685 para **0,1688** — **+0,0003** |
| **Base do recuperador** · T1f | 🟢 **a BASE vence, e por margem grande** | GTE-base@400k faz nDCG@10 **0,6094** contra **0,5462** do MiniLM@400k — **+0,0633**, pareado **219×104 em 323 discordantes, p=1,5e-10**. Uma variável, os dois em 400 mil pares. ⚠️ E o mais forte: ele **EMPATA com o ΦEmb do sistema, que treinou em 6 M** (147×150, p=0,908) — a base entrega com **15× menos dados** o que o volume comprou. ⚠️ **Vencer não é trocar**: o GTE custa 4,4× para embutir, e empatar com o que já está no sistema não paga isso. A pergunta vira o GTE-base@6M (~39 h) |
| **T1e** · profundidade | 🔴 **o ΦRank SAI do sistema** | dobrar o candidato move **1,95%** das consultas (19×20, p=1,0). O teto subiu 0,098 e o recall@10 subiu **+1 consulta** de 195 oportunidades. A cadeia é `ΦEmb → top-10` |
| **Truncagem 192** | 🔴 **não custa nada** | 63,8% das âncoras truncadas e 28,2% dos tokens descartados, e ler 256 ou 384 **não muda o recall** (pareado p=0,08–0,84) e custa 2,9× para embutir. Era a minha melhor aposta |
| **Teto do recuperador** | 🟢 **diagnosticado** | os 37% perdidos têm posto **mediano 396** de 88.807, e só **10 consultas** (0,5%) são inalcançáveis pelos dois métodos. É lacuna de modelo. `@100 → @200` vale **+0,098** de teto — cinco dobras de dado |
| **T1d** · ΦRank retreinado | 🔴 **fechado: dois negativos** | a hipótese da distribuição **não se sustentou** (empate, p=0,50) e o novo NÃO substitui. E a leitura independente: **nenhuma das duas cadeias vence o ΦEmb sozinho** (p=0,14 e p=0,38) — pelo critério pré-registrado, o estágio de reordenação não paga o próprio custo com este recuperador |
| **T1b2** · a cadeia | 🟢 **o BM25 SAIU da composição** | a regra pré-registrada decidiu; e em 2026-09-10 o ΦRank saiu também (T1e). A fusão RRF parou de somar (empate, p=0,95) e cobrava **0,026 de teto**. O ΦRank fica, com a evidência enfraquecida (p=0,0081 → **p=0,086**) |
| **G1.5** · corpus por um hash | 🟡 **o hash cobria 55% do corpus** | ⚠️ o peS2o (18,34 GB, 14,60 B tokens) estava FORA da tabela `ETAPAS` desde 2026-08-26, e o raiz atestava 21,79 GB de um corpus de ~40 GB. Nada acusava: o construtor só percorre a lista, e o relatório sai ✅ sobre o que ele conhece. Agora **52,39 GB · 35 etapas · 1.296 arquivos**, raiz `72514b57…`, reconstruída em 2026-12-25 com as licenças corrigidas na tabela mestra (a anterior, `3113f0fe…`, de 2026-09-12, já tinha a fatia `math`+`cs` dentro). Guarda nova: toda fonte de `filtrar_hf.FONTES` tem de ter entrada em `ETAPAS`, código contra código |
| **G1.5** · parâmetros capturados | 🟡 **os 5 scripts capturam; os artefatos são de antes** | `build_spine`, `build_pairs`, `train_classifier`, `coletar_redpajama` e `filtrar_hf` gravam o próprio manifesto ao terminar, com os argumentos da execução. ⚠️ E o `coletar_redpajama` tinha um elo SOLTO: capturava desde o começo e montava `Entrada(caminho=…)` **sem `manifesto_id`** — parecia bem atestado e a proveniência terminava na primeira aresta. `entrada_de()` centraliza a busca do id nas três formas do repositório |
| **Pares de citação** · reprodutibilidade | 🔴 **reexecutar troca a RÉGUA do G1** | o embaralhamento mudou depois de 2026-08-07 (`sample(shuffle)` → `sort` por hash, em `c9b7b8d`), então o teto de 8 por âncora escolhe outras arestas. Reexecutado e medido: `pares_validacao` sai com **2,1% das âncoras antigas** — é outro benchmark. Todo número do G1 (nDCG 0,6223, T1a, T1b2, T1c, T1d, T1e) e o dataset T1a publicado no Kaggle foram medidos contra o arquivo atual. **Restaurado byte a byte**; a etapa fica `parametros_reconstruidos=True` de propósito |
| **Tabela mestra** · reprodutibilidade | 🔴 **a entrada não existe mais** | `data/raw/openalex_works` — quem traz `n_references` e `cited_by_count` — sumiu depois de 2026-08-07. Reexecutar `build_spine` gravou **nulo por cima de 14.052.319 referências**, com relatório completo e **saída 0**; só não se perdeu o grafo que sustenta os 6,7 M de pares porque havia backup. Guardas: `recusar_regressao` roda ANTES de `build`, e `entrada_de` passa a distinguir "caminho AUSENTE" de "sem manifesto". ⚠️ **Um manifesto capturado de uma execução ruim é pior que um reconstruído** — tem mais credibilidade e nada o contradiz |
| Barramento de verificação | 🟢 5 de 6 | falta só `sandbox` — exige gVisor/Firecracker |
| **T1a** · ΦEmb na T4 | 🟢 medido | **181,6 pares/s** contra 20-26 aqui; 13 h viram 36 min. Destrava o ΦEnc: ~80 h de T4 em vez de 37 dias |
| **T1b** · busca híbrida | 🟢 **composição completa** | RRF entrega nDCG 0,1576 e vence os isolados (p<0,001); com o ΦRank de PhysBERT vai a **0,1666** (p=0,0062). O reordenador **entrou no sistema** em 2026-09-03 |
| **T1c** · ΦRank de base diferente | 🟢 **fechado: domínio** | PhysBERT vence a fusão (nDCG **0,1666** vs 0,1576, **p=0,0062**); `gte-base`, do MESMO tamanho, **empata** (p=0,637). Não é diversidade de base nem capacidade — é **pré-treino em Física** |
| **ΦEnc** · dado | 🟢 **destravado, US$ 0** | RedPajama-arXiv tem ambiente de equação em **84,9%** contra 0,0% do peS2o. ~10 B tokens de LaTeX íntegro no disco. A recomendação de comprar acesso ao arXiv estava errada — [ADR-0002](docs/adr/ADR-0002-fonte-latex-para-o-phienc.md) |
| **LaTeX de `math`+`cs`** | 🟢 **COLETADO em 2026-09-12** | 100 shards · 93,8 GB · **~39 min** · 0 falhas → **687.907 docs, 44,9 G chars, 11,2 B tokens**. Duplicação **1,000×** e sobreposição **0** com a fatia de Física (os 179.441 cross-list saíram do filtro). A sonda de 4,62 GB previu com **<2% de erro** em tudo. O LaTeX íntegro do corpus **dobrou**: 42,15 → 87,0 G chars. ⚠️ A ressalva de composição segue de pé, e as fatias ficam SEPARADAS para permitir medi-la |
| ~~LaTeX disponível e NÃO coletado~~ | 🟢 resolvido acima | sonda em 5 de 100 shards sorteados (4,62 GB, 1,8 min): a Física é **52,2%** do RedPajama; `math` **25,0%** e `cs` **20,1%** foram baixados e DESCARTADOS pelo filtro. Extrapolado ×20: **685.200 docs, 44,6 G chars, +106%** sobre os 42,15 G da Física. Régua: a Física extrapolada dá 794.100 contra 828.601 em disco (−4,2%). ⚠️ Mas isso é VOLUME; acrescentar põe **45% de não-Física** no corpus de um modelo de Física, e esse trade-off nenhum número daqui mediu. Custo de coletar: **92 GB de download, ~45 min, US$ 0** (o bruto não aterra; a saída são ~13 GB de parquet) |
| **ΦEnc** · código | 🟢 **treinado três vezes do zero; o quarto, CPT, rodando** | mascaramento de equações, fluxo sem estado, detector de spike e laço WSD, todos exercidos em run real: **três encoders de 48 M a 0,6 B** no Kaggle — A e E do T2a e o tratado do §2.3 (E levou 8 h 08, o tratado 8 h 11, ~20,5 mil tok/s numa T4). O **detector de spike disparou em dois** e o run seguiu: A no passo 3.798 (volta ao 3.500, 299 lotes descartados) e o tratado no 8.075 (volta ao 8.000, 76 lotes, LR pela metade). Depois o laço ganhou **duas GPUs** (`torchrun`, pesos iguais a 1,2×10⁻⁷) e **CPT** (`--base`). O quarto, o CPT do ModernBERT-base (150 M), completou o braço controle em 2026-09-19 a 15,2 mil tok/s em duas T4; o tratado será refeito, com o detector corrigido. Fumaça original em CPU: perda inicial **10,7343** contra ln(40.960)=**10,6204** |
| **ΦEnc** · fatia de avaliação | 🟢 **51,7 M tokens, DISJUNTA** | `part-00022` — uma das 35 partes que o treino não usou. O manifesto declara `disjunto_do_treino` e as 9 excluídas; o avaliador de MLM **recusa** fatia que não declare |
| **ΦEnc** · dados | 🟢 **2,00 B tokens prontos** | 244.295 sequências de 8.192, 6,0 GB. Partes SORTEADAS. `fracao_tratada` **0,903**, taxa efetiva **0,3000** |
| **Revisão do peS2o** | 🟡 amostra REFEITA, julgamento pendente | a amostra anterior cobria **0,67%** do corpus e era 100% resumo. A nova é estratificada: 200 resumo + 200 texto pleno, sorteio uniforme sobre os 277 parquets |
| **ΦEnc** · avaliação | 🟢 **as três medidas rodaram em modelo real** | recuperação em 6 encoders, sonda tensorial em 4, e o MLM por região no ModernBERT-base: **+0,1286 de vantagem em equação SEM tratamento**, o que muda como a medida se lê. Falta o ΦEnc |
| **§11.2** · o bake-off A×E | 🟢 **E vence, a 0,6 B** | bits por byte por três instrumentos, e só o terceiro (PLL-word-l2r) decide: A − E = **+0,047** [+0,043; +0,050]. Os dois primeiros se anularam, cada um a favor do braço que favorece. **A §8 cai.** ⚠️ A teve um spike com rollback e E não — assimetria a favor de E, estimada pequena, não medida. Ver a seção de 2026-09-15. ⚠️ Secundária de recuperação (2026-09-17) CONTRARIA: A à frente, nDCG@10 0,0296 contra 0,0171, os dois perto do piso; sonda sem diferença |
| **§2.3** · mascarar equações inteiras | 🟢 **ajuda a RECUPERAÇÃO, a 48 M** | primária de MLM negativa (−0,0040), mas a base tratada recupera melhor antes (nDCG@10 0,017 → 0,139) e **depois do ajuste como ΦEmb**: 0,3872 → **0,4712**, +0,084 [+0,071; +0,097]. Pelo ADR-0003, caminho B (CPT do ModernBERT-base com `p_equacao` 0,6) — decisão do dono |
| **Passo 1** · a barra do caminho B | 🟢 **medido: 0,5270** | o ModernBERT-base CRU, ajustado nos mesmos 200 mil pares, supera o nosso tratado de 48 M por **+0,056** [+0,043; +0,069] — e o tratado segue à frente do controle por +0,084. Rodou no Colab (2,56 h), fora da cota. O caminho A fecha na prática; o B ganha alvo. Decisão no [ADR-0003 §8](docs/adr/ADR-0003-phienc-do-zero-ou-cpt.md) |
| **Caminho B** · primária MEDIDA | 🟢 **NÃO DECIDIDO a 0,4 B** | diferença das diferenças **−0,00039** [−0,0016; +0,0009] — o negativo de 48 M (−0,0040) NÃO se repetiu, e encolheu 10×. O tratamento pegou mais forte que no proxy (equação inteira 0,0266 → **0,1999**, +0,173), mas não transfere para a máscara pontual. A assimetria de spike agora é a FAVOR do tratado. Falta a secundária — os dois ajustados em 200 mil pares contra a barra de 0,5270 | controle treinou os **6.103 passos** (441 min) e está exportado em `models/phienc-cpt-controle`; o tratado parou no passo **4.489** por três spikes de perda que eram **composição do lote** (+3,0σ a +4,1σ de alvos de equação inteira), não instabilidade — o detector agora julga só os alvos uniformes. E o exportador gravava `[MASK]`=`#` num CPT, o que teria envenenado a primária sem nada acusar; corrigido e travado por teste. Ver a seção de 2026-09-19 |
| **A busca** · FUNCIONANDO | 🟢 **1,59 M artigos, 28 ms por consulta** | `scripts/indexar.py` (57 min, retomável), `scripts/buscar.py` (terminal) e `scripts/servir_busca.py` (página em 127.0.0.1:8765). Texto, conta e modelo iguais aos do treino e das medições, com teste. Algum artigo citado aparece no top-10 em 35% das buscas por resumo, entre 1,59 M |
| **O assistente** · MEDIDO: gerador BASTA, busca LIMITA | 🟢 **Qwen3-8B local + a busca, com citações** | `scripts/perguntar.py` e a página local. **Medido em 2026-10-07** (DOC-13 §9.1, regra escrita antes): com a fonte certa no prompt o Qwen3-8B acerta **0,976** [0,962; 0,988] — passa da barra de 0,90 até sem a revisão R (0,944); o sistema como é acerta **0,700**, e a lacuna de **0,244** [0,206; 0,282] é da BUSCA, que traz o artigo certo em 0,686. De memória, 0,168. **O ΦGen não se justifica pelo assistente; o investimento é na busca.** ⚠️ Juiz calibrado contra o Claude (κ 0,76), sem revisão humana |
| **Portão G2** · as duas bases medidas | 🟢 **regra ACEITA em 2026-10-19, congelada em 2026-10-24 e emendada 4 vezes; a Qwen3-1.7B-Base e a Qwen3-8B-Base medidas por inteiro, com as sondas de contaminação lacradas** | A regra foi escrita antes de medir as bases e antes de qualquer treino: [DOC-12 §3.7](docs/03-evaluation/DOC-12-harness-protocolo-estatistico.md), `configs/eval/preregistration/g2.yaml` e as travas em `src/phifm/eval/g2.py` (`PROTOCOLO_G2_SHA256` = `ff210a62…`, o da emenda 4; o código e os dados da medida estão em `g2_congelamento.json`, e o teste recusa qualquer mudança sem emenda). **G2.1**: o limite de baixo do IC 95% de Δ_macro em UGPhysics, OlympiadBench, PHYBench e SciBench tem de ser ≥ +10, nenhum benchmark pode piorar, e sem os itens de memorização nova o limite continua ≥ +10. **G2.3**: não-inferioridade de 2 pontos no MMLU; EvalPlus e IFEval desclassificam se Δ̂ < −2 com o IC abaixo de 0. **G2.2**, só na 8B: contra Qwen3-14B-Base, Qwen3-30B-A3B-Base e Qwen2.5-32B, 3 vitórias de 5. Tudo medido está no livro de acessos (`g2_acessos.jsonl`, um acesso por medida), as gerações de teste ficam fora do git, e até o veredito só se leem agregados (DOC-12 §3.7.4, itens 1–37):
- **As 4 emendas** (`scripts/congelar_g2.py --emenda`): (1) o parser do verify e o leitor de jsonl; (2) o código e os dados do G2.3 entram no congelamento; (3) o executável e o rótulo da GPU vêm do ambiente, para o Kaggle; (4) as sondas, e a lista híbrida na condição 3 (decisão do dono, 2026-11-07).
- **Qwen3-1.7B-Base**, na RX 7600 (Vulkan), hash da geração `e1535689…`: G2.1 em avg@k **UG 10,0 · Oly 4,3 · PHY 0,1 · Sci 10,6** (macro ≈ 6,3); MMLU sem física **62,72%** (guarda do instrumento 62,63 contra 62,63 ± 3 ✓); IFEval strict médio **35,28%**; EvalPlus pass@1 plus **52,49%** (sanidade gulosa ✓). O PC caiu 3 vezes no IFEval e a medida retomou pelo livro, com o mesmo hash.
- **Qwen3-8B-Base**, no Kaggle 2×T4 (CUDA, o mesmo commit b11159), em 6 sessões e ~34 h de cota, pela CLI (`scripts/publicar_g2_8b.py`, `trazer_g2_8b.py`; o estado viaja num zip com hash e o livro é fundido por registro): Q8_0 idêntico byte a byte ao daqui, KL 0,00174 (CPU) e 0,00175 (CUDA); G2.1 **UG 17,8 · Oly 12,3 · PHY 1,1 · Sci 25,3** (macro ≈ 14,1; corrigido aqui com o código congelado); MMLU **76,56%** (76,78 ✓); IFEval **54,57%**; EvalPlus **64,06%** (✓).
- **Sondas de contaminação S1/S2** (§3.7.9 A) nos 2.528 itens, nas duas bases, com 1 slot e ordem fixa (com 4 slots, 42% das gerações gulosas mudavam; com 1 slot, servidor novo e a mesma ordem, uma repetição do dev deu as mesmas). As listas por item ficam lacradas fora do git, com o SHA-256 no agregado. O que saiu: a S2 de 13 fichas marca **37% (1,7B) e 49% (8B) no nulo** (o PHYBench, que supomos fora dos dados das bases, que são privados), o mesmo que no UG e no OlympiadBench ou mais; ela depende do tamanho do resto da solução e do tipo da resposta, o que ela mede não foi isolado, e a relação com o acerto não foi demonstrada (errata, DOC-12 itens 33 e 37). A S1 fica em 1% no nulo e vai a 40–47% no OlympiadBench e a 20–52% no SciBench: compatível com contaminação herdada, sem demonstrá-la. A condição 3 usa a lista híbrida (S1 com 13 fichas, S2 só com trecho ≥32), mantida pelo dono em 2026-12-21, sem emenda 5, depois de duas aprovações (2026-12-01 e 2026-12-19) para voltar às 13 fichas, por recomendação minha, que não viraram emenda (DOC-12 itens 36 e 37): no placebo 8B×1,7B, supondo o PHYBench fora dos dados das bases, ela marcaria memorização nova em 2% do nulo, contra 16% da lista de 13; o placebo mede só alarmes falsos, e a sensibilidade não foi medida. As contagens têm contador versionado (`scripts/contar_condicao3.py`, DOC-12 item 35), e as do dev também (`scripts/contar_sondas_dev.py`, item 37).
- **O corretor** é por regras, com autoteste do gabarito, auditoria cega cumprida (`g2_auditoria.json`) e os mesmos vereditos aqui e no Kaggle.
- **O poder do G2.1**, recalculado com as bases medidas sem mudar a regra (`scripts/poder_g2_1.py`, `g2_poder_g2_1.json`; DOC-12 itens 32, 35 e 37): com o ganho concentrado em 30% dos itens e sem marcas de memorização nova, a regra passa com 80% de chance a partir de **+12,2 (1,7B) e +12,1 (8B)** pontos de ganho efetivo no macro; com as marcas ao acaso, que a condição 3 tira, a partir de +12,2 e +12,6 (o mais favorável dos dois cenários de marcas simulados); com +10 nominal, passa em 0–1,3% das vezes. Com a regra como está (avg@k), a faixa é **+11,3 a +12,6**: o uniforme, simulado sem as marcas, e o concentrado, com elas ao acaso (errata, DOC-12 itens 33 e 37: os 30% são hipótese e foram adotados depois de ver o uniforme; o +13,5 que estava aqui era de uma amostra por item, que a regra não usa). Nas mesmas réplicas, a condição 3 custa +0,15 e +0,25 com a híbrida e as marcas ao acaso. Se as marcas de memorização nova caírem 3× mais nos itens que ganham, outra hipótese, a barra sobe para **~+14** com a híbrida, e para +15,3 (1,7B) e mais de +14,9 (8B) com a lista de 13 fichas. Para o ΦGen, +12 é levar o macro da 1,7B de ~6,3 a ~18,3, ou o da 8B de ~14,1 a ~26.

Falta:
- o ΦGen: o Tier 2 não começa sem um ADR (§3.7.10), e esse ADR é o [ADR-0006](docs/adr/ADR-0006-treinar-o-phigen-para-o-g2.md), **aceito pelo dono em 2026-12-21, com a opção A: não treinar o ΦGen agora** (DOC-12 item 36). As razões (ADR-0006 §5): antes de qualquer ΦGen medido há quatro travas que não custam GPU; o gratuito só chega a piloto na 1,7B, salvo o TRC ou a TPU v5e-8 do Kaggle; o piloto fica onde a literatura viu pouco; na escala do plano, a literatura não diz se a barra é alcançada; o corpus é quase todo de artigos, e o CPT só em arXiv deu sinal misto; e o que já existe é completo e publicável. A literatura não permite prever o resultado (errata, DOC-12 itens 34 e 37): medido na base, os ganhos de +10 ou mais no MATH vieram de bases fracas nele (sobre bases com MATH ≥ 36, um corte nosso, +2,4 a +9,4); fora do MATH, passaram de +10 o MMLU-STEM e o OCWCourses do Minerva e o MMLU-STEM da OctoThinker-1B (que parte abaixo do acaso) e da 3B (em 2 de 4 ramos), sobre bases fracas em matemática, um teste de matemática em chinês sobre bases fortes (a outra prova do mesmo exame deu +5,7 e −3,1; números aproximados) e provas chinesas de química e de biologia, num CPT com pares sintéticos; e um CPT em literatura científica passou de +10 numa 70B, medido depois de uma destilação. Na outra direção: o CPT só em arXiv mexeu pouco e com sinal misto, os CPTs em literatura científica medidos na base mexeram de −0,1 a +3,0, e a matemática transfere pouco para a Física. A Qwen3 tem notas baixas nos testes de Física do G2, sem comparação que diga se são fracas. A TPU está na conta (20 h por semana, conferido em 2026-11-18), mas pede verificação de identidade e o porte do treino para JAX. Antes do treino, a varredura do corpus do CPT contra todos os itens do G2 é pré-condição (§3.7.9 B; o código dela e o do CPT existem desde 2026-12-28, as travas 3 e 4 do ADR-0006 §2.4, na seção dessa data); depois, as sondas no ΦGen entram por emenda, com o GGUF dele, e vem o veredito;
- o G2.2, só depois do ΦGen-8B (~20 h de Kaggle) |
| **Busca por encoder** · ENCERRADA | ✅ **decisão do dono, 2026-09-24** | seis bases medidas na mesma régua (MiniLM-L6/L12, gte-small, bge-small, e5-small, GTE-base, ModernBERT) e dois pré-treinos próprios (do zero e continuado): nenhuma supera o ΦEmb do sistema (MiniLM-L6@6M, 0,6223) a um custo aceitável. O teste que sobrou — uma pequena a 6 M, ~17 h de T4 para ~+0,02 no máximo — não será feito. O encoder do sistema está decidido |
| **T1i** · as pequenas a 1 M | 🔴 **ABAIXO do sistema — o sistema fica** | gte-small 0,6014 e bge-small 0,6012 contra 0,6223 (−0,021, IC 97,5% exclui zero); recall@1 empata. Crescem ~+0,013 por dobra de pares; alcançar o sistema pediria ~3 M, e uma pequena a 6 M custaria ~17 h de T4 para, no máximo, ~+0,02 a 1,77× de custo |
| **T1h** · bases pequenas | 🟢 **gte-small e bge-small ACIMA, a 1,75× do custo** | +0,042 e +0,040 sobre o MiniLM-L6@200k (IC 98,75%, Bonferroni), recall@1 p<1e-5; e5-small e MiniLM-L12 empatam. As duas vencedoras sobem de volume pela regra: 1 M de pares (~2,8 h cada) contra o ΦEmb do sistema (0,6223) |
| **ADR-0003** · o encoder próprio | ✅ **ACEITO em 2026-09-23** | o ΦEnc não é treinado, por nenhum dos dois caminhos; o ΦEmb do sistema continua o MiniLM@6M; o §2.3 fica como resultado publicado. DOC-07 revisto (tabela de decisões, §2.3 a 150 M, §14). O que reabriria: uma base do porte do MiniLM que ganhe dele por margem da ordem da do GTE |
| **A base do caminho B** · GTE × ModernBERT | 🔴 **GTE À FRENTE, +0,069** | a 200 mil pares, GTE-base **0,5964** contra ModernBERT-base **0,5270** (+0,0694 [+0,058; +0,081]). O CPT partiu da base errada para o produto; o que ele mede sobre o §2.3 continua valendo. A barra remedida deu 0,5270 de novo |
| **T1g** · GTE-base@1M contra o sistema | 🟢 **EMPATE — o sistema fica** | GTE@1M **0,6211** contra **0,6223** do MiniLM@6M (−0,0012 [−0,011; +0,008]; recall@1 148 × 144, p=0,861). Alcança com 1/6 dos pares e custa 4,4× para embutir; pela regra, nada muda no sistema |
| **Secundária do caminho B** · MEDIDA | 🟢 **§2.3 +0,0076 a 150 M; o GTE domina** | tratado − controle +0,0076 [+0,0013; +0,0139] (11× menor que a 48 M, e a assimetria de spike o favorece); tratado − ModernBERT cru +0,0103; GTE cru **0,5964** contra 0,5373 do melhor braço. A base vale ~7× o pré-treino continuado. Decisão no [ADR-0003 §9](docs/adr/ADR-0003-phienc-do-zero-ou-cpt.md) | os dois braços do CPT ajustados como ΦEmb no **Colab** (`colab/t2eq_cpt_emb.py`, pesos conferidos por blake3), um depois do outro na mesma plataforma; e, em paralelo no **Kaggle**, o **GTE-base@200k** (`t2eq_emb_gte`, código `9993d14`) — a pergunta é se o ModernBERT-base é a base certa, já que o T1f só mediu o GTE a 400 mil pares. Comparador pronto: `scripts/comparar_t2eq_cpt_emb.py` |
| **ΦEnc** · duas GPUs | 🟢 **pronto, e o Kaggle SEMPRE deu duas T4** | `torchrun --nproc_per_node 2` com os mesmos argumentos: mesmos dados e máscaras, pesos a < 10⁻⁵ (teste) e 1,2×10⁻⁷ (script, 48 M). ⚠️ A máscara passou a sair de `(semente, micro-passo)`. ✅ Conferido pelo dono: os notebooks estão em **"GPU T4 x2"**, então todo run até hoje usou **uma de duas** placas. **Vazão medida em 2026-09-19**: mediana de **15,2–15,9 mil tok/s** no ModernBERT-base (150 M), contexto 1.024, contra 15,6 mil projetados |
| **PB-Formula** · MEDIDO e revisto | 🟢 **a premissa do §6.3 cai; especificação revista ACEITA em 2026-09-23** | no estrato que exige variação notacional, o ΦEmb do sistema faz recall@10 **0,9550** contra **0,9300** do BM25 (+0,0250 [0,0115; 0,039]) e recall@1 **0,8595** contra 0,7115. O denso NÃO perde casamento simbólico aqui. ⚠️ A primeira execução foi ANULADA: cada modelo pegou um pool diferente (ver a seção) |
| **Versões** · `transformers` 5.0 local | 🟢 **TROCADO em 2026-09-23** | a `.venv-treino` agora é a de `transformers` 5.0.0, a mesma do Kaggle e do Colab, fixada no `SETUP.md`. A anterior (4.48.3) ficou em `.venv-treino-tf4` até 2026-09-25, quando foi apagada. Medido antes de trocar: embeddings bit a bit iguais (ModernBERT, MiniLM, GTE; CPU e DirectML), e toda a medição da semana de 2026-09-22 já rodou na nova |
| **Artigo do programa** | 🟡 **v0.6.1** (2026-12-27: raiz nova da cadeia, fração redistribuível recontada e o tamanho do índice na Tabela 1; a v0.6 é de 2026-10-01) · revisado | **Revisão independente da v0.5**: 183 achados de 12 revisores, 110 correções aplicadas ao texto (pré-tokenização A×E não isola as regras de LaTeX; checkpoint escolhido em metade do conjunto do veredito; a base all-MiniLM-L6-v2 já viu pares de citação do S2ORC; T1h/T1i e o encerramento da busca incorporados). Faltam medições que só a máquina do corpus faz — ver `docs/papers/revisao-v0.5.md` §5. Conteúdo vindo da v0.5: §4.9.3 (pré-treino continuado a 150 M), §4.10 (recuperação por equação, o PB-Formula), §5.4 nova (mecanismos que dependem da variável sob teste: o detector, o exportador, a ressalva herdada) e a oitava ocorrência de amostragem. Tabelas 1–24, corrigida a Tabela 20 duplicada da v0.4. A conclusão sobre o encoder do sistema incorpora o T1g (empate; o sistema fica). `docs/papers/rascunho-artigo-recuperacao-fisica.md` |
| **Pendências na máquina do corpus** · da revisão de 2026-10-01 | ✅ **feitas em 2026-12-23 e 2026-12-25** | **(1)** O plano de `scripts/reaplicar_licencas.py` deu os 9.291 registros previstos: 4.618 `by/3.0` e 3.013 `by-nc-sa/3.0` com a versão certa no identificador, e 1.660 `licenses/publicdomain/` de `train_only` para `train_open`. Aplicado com `--gravar` em 2026-12-23, com a tabela antiga copiada em `data/processed/spine.antes-licencas-2026-12-23.parquet`; refeito, o plano diz "nada a fazer". A tabela regravada (zstd) tem 752,6 MB em vez de 764,5 MB; conferida coluna a coluna contra a cópia, as outras 25 colunas e a ordem dos registros não mudaram, e só as 9.291 linhas mudaram de rótulo. **(2)** Raiz reconstruída em 2026-12-25: `72514b57…`, 35 etapas, 1.296 arquivos, 52,39 GB, commit `5212e04` com a árvore limpa. As 28 coletas brutas têm os mesmos bytes; mudaram a tabela mestra, o manifesto do classificador (`max_por_classe` 300.000) e, por eles, as entradas das etapas seguintes. Todo manifesto reconstruído leva o commit da construção, então os das 28 coletas brutas mudaram de id com os mesmos bytes (`4f280c2` → `5212e04`); só o de `redpajama_math_cs`, capturado na execução, ficou igual. Comparados os índices de arquivos, 32 das 33 etapas com cópia de 2026-09-12 têm os mesmos arquivos, byte a byte, e o peS2o só ganhou um; a tabela mestra e o classificador, sem cópia do manifesto antigo, conferem em tamanho. A limpeza de 7,8 GB de 2026-09-25 não tirou nada do corpus atestado. As colunas de licença foram regravadas por `scripts/reaplicar_licencas.py`, que aplica o mesmo resolvedor que o `build_spine.py` usa em `5212e04`; o manifesto da etapa registra só a construção, e registrar a regravação em `ETAPAS['spine']` fica para a próxima reconstrução, porque mexer em `ETAPAS` muda a raiz. O arquivo a mais é `veredictos_revisao_backup_2026-09-23.json`, cópia dos veredictos da revisão da amostra do filtro do peS2o, gravada na pasta da etapa depois da raiz anterior; a etapa indexa tudo o que está na pasta, como já indexava a `revisao.html` e as amostras dessa revisão. A primeira reconstrução, de 2026-12-23, saiu com o commit `5212e04-sujo`, porque o `MANIFESTO-RAIZ.json` antigo estava fora do git, e foi refeita (uma tentativa limpa no mesmo dia parou com o desligamento do PC); a raiz antiga e a primeira reconstrução ficaram em `data/processed/_manifestos_antes_2026-12-23/`. **(3)** `data/processed/MANIFESTO-RAIZ.json` versionado, e o hash trocado no README, aqui e no artigo de recuperação (§3.7 e Disponibilidade, onde ele ainda não estava). **(4)** Fração redistribuível no índice atestado: 14,78% (235.795) → 14,88% (237.455), e nenhum registro ficou com a licença não reconhecida; as frações por época citadas no artigo não mudam. Tabela 1 e §4.1 alinhadas (a linha do tamanho em disco passou a dar o índice, 752,6 MB e 472 bytes/registro; os 674 MB eram a coleta bruta em MiB), e o artigo passou à v0.6.1. **(5)** Verificação profunda da raiz nova em 2026-12-27: OK, com os 1.296 arquivos das 35 etapas relidos e re-hasheados. As medições que faltam ao artigo continuam em `docs/papers/revisao-v0.5.md` §5. |
| **Travas 3 e 4 do ADR-0006** · código | 🟡 **escritos, revisados e testados; a varredura real roda agora** | a varredura de descontaminação (DOC-12 §3.7.9 B) contra todos os itens do G2, e o CPT que grava e retoma entre sessões (DOC-08), em duas T4 por FSDP. Nenhum usa GPU; o ADR-0006 segue na opção A. Ver a seção de 2026-12-28 |
| **§11.2** · o instrumento | 🟢 **bits por byte, e a acurácia saiu** | acurácia de MLM **não compara vocabulários**: quem parte em pedaços menores acerta mais sem ser melhor, e o viés aponta CONTRA a hipótese. Confirmado num ensaio real — E marcou acurácia maior (0,0237 contra 0,0195) e bits/byte pior (2,890 contra 2,761). `phifm.eval.bits_por_byte`, fumaça com o mesmo modelo contra si mesmo: Δ 0,00000 |
| **Proxy de fertilidade** | 🟢 **erra por 3×, medido** | E gasta **13,6%** mais tokens por documento no corpus de treino real, não os 37,7% da razão de fertilidade. A §11.1 mediu **resumos**, onde a matemática é *inline* e curta. E a §11.1-medido declarava a §8 "vindicada pelo teste que o §11.2 estipulou" — o §11.2 estipulou TREINAR MODELOS; corrigido |
| **Teto de sessão** no laço | 🟢 **`horas_estimadas` existia e NINGUÉM a chamava** | o laço sabia projetar o custo e nunca fazia nada com a projeção. Dimensionar por FLOPs é supor MFU, e a 48 M isso é frouxo: 15% contra 25% é **8,9 h contra 5,9 h**, os dois lados de uma sessão de 9 h. `--limite-horas` compara com a vazão MEDIDA e aborta na SEGUNDA janela de log (a primeira carrega autotune do cuDNN). Custa ~2 min em vez de 9 h |
| **Ensaio do T2a** | 🟢 **a cadeia inteira em miniatura, 7 min** | treinar 30 passos com A e com E, exportar, e rodar as três medidas — antes de gastar 15 h de T4. Pegou um bug real: `avaliar_encoders.py --dispositivo dml` morria no primeiro modelo, depois de carregar 133 mil pares e sortear o pool, porque `torch.device("dml")` levanta. Exportação com ida e volta de logits **0,0** |
| **Termos** | 🟢 **"reranqueador" era neologismo meu** | 115 ocorrências → "reordenador"; "espinha" (tradução literal de *spine*) → "tabela mestra", 62. ⚠️ "espinha dorsal" fica (é *backbone*, outra metáfora) e os IDENTIFICADORES também — renomear `spine.parquet` invalidaria o que o hash raiz atesta. Nomes de datasets ficam como os donos publicam: `peS2o` é "Pretraining Efficiently on S2ORC" |
Suíte: **2.115 testes** na venv rápida (37 saltados) + **21 na venv de treino** + **69 do CPT** (`tests/regression/test_cpt_*.py`, na venv de treino), `PYTHONPATH=src .venv/Scripts/python.exe -m pytest tests/ -q`.
Mais 9 do laço de pré-treino, que rodam na venv de treino:
`.venv-treino/Scripts/python.exe -m pytest tests/regression/test_laco_pretreino.py -q`
Os que dependem de torch rodam na venv de treino:
`.venv-treino/Scripts/python.exe -m pytest tests/regression/test_g1_criterios.py tests/regression/test_comparacao_pareada.py tests/regression/test_melhor_checkpoint.py tests/regression/test_gradcache.py tests/regression/test_estado_progresso.py -q`
E os do ΦEnc de ponta a ponta (exportador + corrente até o avaliador do G1):
`.venv-treino/Scripts/python.exe -m pytest tests/regression/test_exportar_phienc.py tests/regression/test_phienc_ate_a_recuperacao.py -q`

## As travas 3 e 4 do ADR-0006 têm código: a varredura de descontaminação e o CPT que grava e retoma (2026-12-28)

O ADR-0006 continua na opção A: não treinar o ΦGen agora. Das quatro travas sem GPU (§5), duas eram código, e as duas existem agora; nenhuma usa GPU nem cota. Os pareceres jurídicos e o corpus que falta continuam abertos.

**A varredura** (`scripts/varrer_contaminacao.py`; `src/phifm/corpus/decontaminate/`), a regra do DOC-12 §3.7.9 B:
- **Contra todos os itens do G2:** UGPhysics em todas as partições; OlympiadBench com todas as soluções (o carregador congelado dá só a primeira, e um adaptador no script lê as outras do mesmo parquet, conferindo os ids); PHYBench; SciBench; MMLU (dev, validation e test); HumanEval+, MBPP+ e o MBPP-dev; o dev do IFEval e o envelope inteiro dele. Os exemplos do few-shot entram pelos itens de origem.
- **Dois vetores removem:** o 13-grama de palavras de enunciado ou de solução, com a normalização congelada (`phifm.eval.g2.ngramas`, conferida a cada execução), e a forma canônica dos gabaritos de ≥8 fichas do tokenizer do Qwen3. O semântico só é relatado.
- **Duas interpretações minhas, que o dono pode trocar:** (1) a frase-feita "em ≥3 itens" conta **problemas**: subitens do mesmo contexto do OlympiadBench contam como um, senão o enunciado de um problema com três subitens nunca seria buscado. A leitura literal sai da MESMA passada (`--finalizar --leitura itens`), e o relatório traz as duas. (2) **Fronteira numérica** no gabarito: `1.5\times10^{-5}` não casa dentro de `21.5\times10^{-5}`. O relatório conta os documentos que só a fronteira poupou, isto é, quantos a leitura literal removeria a mais.
- **A cadeia:** antes de varrer, o hash de cada manifesto de etapa é conferido contra o MANIFESTO-RAIZ, e o BLAKE3 de cada parquet contra o manifesto da etapa. Um parcial por parquet, atômico e retomável.
- **O lacre:** `itens_atingidos.json`, `parcial/` e as linhas de `remocoes.parquet` não se abrem até o veredito. Publica-se a contagem por benchmark (`relatorio.json`).
- O `_remover_espacos` de `canonical.py` ficou **linear** (era quadrático: 1 s num segmento de 178 mil caracteres), com a saída idêntica, provada contra a versão anterior por teste de propriedade.

**O CPT** (`scripts/preparar_cpt.py`, `scripts/treinar_cpt.py`; `src/phifm/training/cpt/`), a receita do DOC-08:
- **Grava e retoma entre sessões:** checkpoint atômico; o prazo conta do início do script, e um passo só começa se cabem ele, a validação e a gravação. A retomada é **bit a bit** na CPU, quando não há pico; o detector do §6.1 volta ao último checkpoint.
- **Duas T4:** FSDP (testado com 2 processos gloo na CPU) e fp16 com GradScaler, porque a T4 não tem bf16. A retomada na mesma pasta nunca apaga o checkpoint de origem antes de haver um novo completo.
- **Dados:** mistura determinística por (semente, passo). A preparação só marca uma fonte como mensurável no G2 se a varredura cobriu **todas** as etapas dela, com a raiz da cadeia e o SHA-256 das remoções conferidos. As fichas adicionadas não especiais do Qwen3 (`<think>`, `<tool_call>`…) viram texto comum.
- **A config do piloto** (`configs/train/cpt/piloto_1.7b.json`: 0,5 B fichas na 1,7B) é **proposta**: só roda com `--aceitar-proposta`, que fica registrado.
- **Não testado aqui:** CUDA, NCCL, `adamw8bit` (bitsandbytes), memória e vazão reais. Só uma fumaça no Kaggle valida isso, e ela gasta cota: pede o OK do dono.

**Revisão:** dois revisores independentes acharam 16 problemas, 1 alto: a preparação marcava como mensurável no G2 uma etapa que a varredura nem tinha coberto. Todos foram corrigidos e conferidos por um terceiro revisor, que achou 2 novos, baixos, também corrigidos. Cada correção tem um teste que falha sem ela (mutação conferida).

**Testes:** 68 da varredura e 12 do `canonical.py` na venv rápida; 69 do CPT na venv de treino (mais 1 de FSDP, com `PHIFM_TESTE_FSDP=1`).

**Próximo:** a varredura no corpus real (CPU, 1,5–3 h com 8 trabalhadores) e o relatório por benchmark.

## Caminho B, primeira execução: o controle treinou inteiro, o tratado parou por três alarmes falsos — e o exportador teria envenenado a medida (2026-09-19)

Os dois braços terminaram em ERROR no Kaggle, por motivos diferentes, e nenhum dos dois
é um resultado. O que sai daqui é um encoder controle pronto, a vazão real em duas T4,
e três defeitos corrigidos antes de qualquer número.

| | controle (`p_equacao` 0,0) | tratado (`p_equacao` 0,6) |
|---|---|---|
| passos | **6.103 de 6.103** | **4.489 de 6.103** (73,5%) |
| treino | 441 min (7 h 21) | 5 h 09 até parar |
| vazão, mediana, duas T4 | **15.191 tok/s** (MFU 10,5%) | **15.932 tok/s** (MFU 11,0%) |
| spikes | 2, de **norma** (passos 297 e 633: 7,2 e 7,7 contra mediana 0,64) | 3, de **perda** (429, 1.699, 4.489), norma normal |
| rollbacks | 2 (48 + 134 lotes) | 2 (180 + 200 lotes), e a parada no terceiro |
| perda final | 0,9135 | — |
| por que ERROR | a exportação recusou o run com spike | a regra de três spikes em 5.000 passos |

A vazão projetada era ~15,6 mil tok/s (os 20.478 tok/s do proxy numa T4, ÷ 2,64 do
custo por passo do ModernBERT-base medido em CPU, × 2 placas): a medida caiu dos dois
lados dela, e a projeção por custo relativo em CPU acertou a 3%. A
diferença de ~5% entre os braços é de máquina, não de código — os dois rodaram o mesmo
SHA.

### 1. O controle: a lição que já estava paga e eu não levei

O braço A do T2a terminou em ERROR em 2026-09-11 exatamente assim — treino completo,
um spike com rollback, exportação recusada —, e as células do T2a e do §2.3 passaram a
levar `--mesmo-assim`, com o motivo escrito. **A célula do CPT nasceu sem a bandeira.**
Foram 7 h 21 de treino completo terminando em ERROR pelo mesmo motivo. Os pesos
estavam salvos, e a exportação foi feita localmente; agora um teste exige a bandeira
na célula.

### 2. O exportador tinha um defeito que teria envenenado a medida primária

Exportado localmente, o log dizia `mask_token=#`, `cls_token=!`, `pad_token=|||IP_ADDRESS|||`.
O exportador sempre nomeou os especiais pelos ids 0–4 do `ESPECIAIS`, a convenção dos
NOSSOS tokenizers — e no ModernBERT os ids 0–4 são tokens comuns; o `[MASK]` é o
50284. O `config.json` saía com `pad/cls/sep` = 0/2/3 em vez de 50283/50281/50282.

**Nada acusava.** Pesos idênticos, ida e volta com diferença de logits 0, `modelo(**tok(texto))`
funcionando: toda conferência comparava o artefato com ele mesmo. E a regra do caminho
B tem como primária a diferença das diferenças do **MLM por região** — que esconde
tokens com o `[MASK]` do tokenizer. Os dois braços seriam medidos escondendo tokens com
`#`, e a regra sairia com um número.

A exportação no Kaggle, se tivesse passado, teria gravado o mesmo tokenizer errado:
foi a trava do spike que fez a exportação acontecer aqui, onde o log foi lido.

Corrigido: num CPT (`modelo.nome` = `CPT:<base>`), a arquitetura sai de
`AutoConfig.from_pretrained(base)` (`construir_da_base`), os papéis dos especiais saem
do tokenizer da base, e — nos dois caminhos — o `[MASK]` exportado é **conferido
contra o `id_mask` com que o laço treinou**, e config e tokenizer têm de concordar em
`pad/cls/sep`. Três testes novos, e os três **reprovam no código antigo** — inclusive
um de arquitetura: com uma base cujo `global_rope_theta` difere do DOC-07, o caminho
antigo dá 4,9e-05 de diferença de logits com os mesmos pesos. No ModernBERT-base os
campos numéricos por acaso coincidem: o controle exportado pelo caminho antigo dava
logits **0,0** contra a base carregada com os pesos treinados. Era sorte da base, não
propriedade do caminho.

E um quarto defeito, achado ao ensaiar o avaliador no controle já exportado: o
`save_pretrained` REESCREVE o `tokenizer.json` na serialização do `tokenizers`
instalado — no ModernBERT-base os `merges` saem como listas onde o original tinha
texto, conteúdo idêntico e bytes outros. O `avaliar_phienc_mlm.py` compara o SHA-256
do arquivo do modelo com o `tokenizer_sha` da fatia e **recusava medir**. Afrouxar a
guarda seria a troca errada; o exportador passa a gravar o arquivo ORIGINAL da fatia,
byte a byte, depois de conferir que os dois codificam igual. O artefato leva o mesmo
arquivo com que a fatia foi tokenizada, o que também é proveniência melhor.

`models/phienc-cpt-controle`: exportado de novo, `[MASK]`=50284, tokenizer igual ao da
fatia, com a ressalva dos 2 spikes de norma no manifesto. O avaliador de MLM roda nele
de ponta a ponta (ensaio de 8 sequências, que não é medida).

### 3. O tratado: o detector confundiu a COMPOSIÇÃO do lote com instabilidade

Os três spikes do tratado foram pelo critério de perda, e por pouco: 1,6438 contra
limiar 1,6231; 1,5748 contra 1,5675; 1,6165 contra 1,5526 — com a norma do gradiente
normal nos três. O DOC-08 §6.1 manda, na parada, olhar os lotes; o fluxo é função de
`(semente, passo)`, então eles saem de novo sem GPU
(`scripts/diagnosticar_spikes_lotes.py`, 300 passos sorteados como referência):

| passo | alvos de equação inteira | fração dos alvos | z | referência ≥ ele |
|---|---|---|---|---|
| referência (300 passos) | μ 1.894,7 · σ 405,7 · máx 3.127 | 0,0965 | — | — |
| 429 | **3.407** | 0,1734 | **+3,73** | 0,000 |
| 1.699 | **3.110** | 0,1583 | **+3,00** | 0,007 |
| 4.489 | **3.553** | 0,1809 | **+4,09** | 0,000 |

Os três lotes que dispararam são os que mais esconderam equações inteiras — e dois
passam do máximo da amostra. Um alvo de equação inteira é muito mais difícil que um
uniforme, e a quantidade dele por lote varia com o sorteio do tratamento: a perda crua
do braço tratado oscila com a composição, e "μ + 4σ" lê isso como instabilidade.

O desvio da perda registrada confirma: **σ 0,077 no tratado contra 0,037 no
controle**, o dobro, sem cauda pesada (curtose 2,6).

Corrigido: o detector julga spike de perda **só nos alvos uniformes**
(`mascarar_com_origem` marca de onde veio cada alvo, e `Treinador._perda_uniforme`
calcula a entropia cruzada deles sem gradiente). A perda de treino não muda, e o
critério de norma continua sobre o gradiente inteiro. Testes: a conta com logits
densos e esparsos, a costura (o detector recebe a uniforme — o teste **reprova** se
ele voltar a receber a de treino) e a equivalência no controle.

⚠️ **O controle não precisa rodar de novo por isso.** No controle todo alvo é
uniforme, e os dois sinais são o mesmo número (a de treino é média por micro-passo, a
uniforme é ponderada por alvo; com as contagens iguais medidas — 19.643 ± 2 por passo
—, a diferença é de arredondamento). E os dois spikes dele foram de norma, que não
mudou.

⚠️ O spike do §2.3 a 48 M (passo 8.075) também foi pelo critério de perda — 2,0419
contra 1,9361 — no braço tratado. O mecanismo é provavelmente o mesmo; **não foi
verificado** pela composição do lote.

### O que isto custou

~7,4 h (controle) + ~5,2 h (tratado) de sessão T4 x2, de ~30 h semanais. O
controle está aproveitado inteiro. O tratado precisa de outra execução.

## O ASSISTENTE existe: perguntas respondidas com citações, num modelo local (2026-09-24)

`scripts/perguntar.py` junta a busca a um modelo de linguagem aberto rodando nesta
máquina — a geração ancorada do DOC-13 §6 na versão que cabe numa RX 7600:

| passo | o quê |
|---|---|
| consulta hipotética | o Qwen3-8B escreve o título e o resumo, em inglês, de um artigo que responderia à pergunta; a busca usa esse texto, que tem a forma do treino do encoder |
| busca | os 6 primeiros de 1,59 M, com o resumo inteiro — na CPU (~1,4 s), porque o modelo deixa ~1 GB livre de VRAM |
| resposta | só com as fontes numeradas; cita cada afirmação como [n]; diz quando as fontes não bastam; no idioma da pergunta |
| portão | citação a fonte inexistente SAI do texto; frase sem citação é listada como "não confie sem conferir" |

Modelo: Qwen3-8B Q4_K_M (5,03 GB) no `llama-server` b11159 com Vulkan — 802 tokens/s lendo,
44–48 gerando. **11–24 s por pergunta**; ~50–60 s para carregar tudo na primeira.

**Também na página local** (2026-09-29): `scripts/servir_busca.py --assistente` põe a aba
"Perguntar" ao lado da busca — a resposta aparece enquanto é escrita (streaming), com as citações [n] clicáveis, as fontes com o
resumo, e os avisos do portão (citação removida, frase sem fonte). O modelo **só sobe na
GPU na primeira pergunta e sai sozinho depois de 10 min sem uso** (`ModeloSobDemanda`);
a busca vai para a CPU (~1,4 s), porque o modelo e a matriz do índice não cabem juntos
nos 8 GB. Guardas contra outra origem no mesmo navegador: `Host` conferido e pergunta só
em `application/json`. Testado de ponta a ponta: uma pergunta sobre coerência de transmons,
124 s com a carga do modelo, 5 de 6 fontes citadas.

**Três perguntas de teste** (exploratório, não é medida): coerência de qubits
supercondutores (4 de 6 fontes pertinentes, 3 citadas, resposta correta no geral); tensão
de Hubble (5 citadas, incluindo duas revisões); receita de bolo (recusa correta, em
português depois de o idioma ser nomeado no prompt — sem isso, saía em inglês).

⚠️ **O Avast suspendia e depois pôs em quarentena o `llama-server.exe`** (`IDP.Generic`,
detecção por comportamento). O sintoma parecia defeito do servidor: `/health` respondia
e ~10 s depois nem ele, em GPU e em CPU. As threads estavam em `Wait: Suspended`. Resolvido
pelo dono com uma exceção para `ferramentas\llama.cpp\*` e a restauração da quarentena;
depois disso, 1 min seguido sem travar e as três perguntas acima. Ver SETUP.md §5.

**O que NÃO se sabe:** se as respostas são boas. O portão confere que a citação aponta
para uma fonte fornecida, não que a fonte sustente a frase. A próxima etapa é a medida,
com a regra escrita antes — e é ela que decide se o ΦGen (CPT de um modelo de 8 B) vale o
custo, ou se o modelo aberto com a nossa busca já basta.

**A medida, em andamento** (regra no DOC-13 §9.1, aceita antes de qualquer item):

| etapa | situação |
|---|---|
| I1 · as perguntas servem? | ✅ **40 de 40** válidas na revisão do dono (mínimo 32) |
| os itens | ✅ **500 do primário + 150 do pós-corte**, escritos pelo Claude só do resumo; 747 tentativas, 92 resumos sem fato verificável, 5 caídas nas guardas · sha256 em `avaliacao/assistente_itens_completa.json` |
| braços A/B/C | ✅ os 650 itens, ~7 h de GPU (43 s por item; retomado 3× sem perda) |
| o juiz | ✅ a v1 julgou tudo e foi **reprovada** em I3 (κ 0,52); a v2, consertada, julgou tudo de novo |
| I3 · o juiz concorda com um segundo julgador? | ✅ **κ 0,76** na rodada 2 (mínimo 0,6), com o Claude às cegas — o dono decidiu não julgar (2026-10-04); a rodada 1 reprovou o primeiro juiz (κ 0,52) |
| R · os erros de B são do modelo? | ✅ 28 de 500: 12 o modelo errou · 15 o juiz errou · 1 item inválido (Claude, com justificativa escrita) |
| **a regra** | ✅ **gerador BASTA** (0,976 [0,962; 0,988]) · **busca LIMITA** (lacuna 0,244 [0,206; 0,282]) · I2 válida (C = 0,168) |

Já se sabe, sem o juiz (`avaliacao/assistente_bracos.json`): **a busca traz o artigo certo
entre as 6 fontes em 68,6%** das perguntas do primário (72,7% no pós-corte); quando ele
vem, o modelo o cita em ~98%; uma citação inventada removida por braço e estrato.

**Diagnóstico da busca** (exploratório, não decide; `avaliacao/assistente_diagnostico_busca.json`,
`scripts/diagnosticar_busca_assistente.py`). A posição do artigo certo na ordem inteira
do índice, primário (500):

| consulta | @1 | @6 | @20 | @50 | @100 | @1000 | posição mediana |
|---|---|---|---|---|---|---|---|
| resumo hipotético (o produto) | 0,52 | **0,69** | 0,79 | **0,86** | 0,88 | 0,94 | 1 |
| a pergunta crua, em português | 0,02 | 0,05 | 0,08 | 0,14 | 0,18 | 0,36 | 3.781 |

- Das 157 falhas, **85 estão entre a 7ª e a 50ª posição**: um reranqueador sobre os 50
  primeiros tem até 17 pontos para ganhar (teto 0,86). 29 estão além da 1.000ª — essas
  são do encoder, não da ordem final.
- O passo hipotético é o que faz a busca funcionar: sem ele, 0,05. ⚠️ Mistura duas
  coisas — a pergunta está em português e o índice aprendeu inglês; a pergunta em inglês
  não foi medida.
- A consulta gravada reproduz o braço A em 650 de 650 itens. Pós-corte: 0,73 → 0,90 @50.

**Próximo passo da busca, preparado e parado** (2026-09-29): a proposta de regra no
DOC-13 §9.2 (**não aceita** — limiares do dono) e **200 perguntas de desenvolvimento**
(150 + 50), disjuntas do teste, para escolher o candidato sem tocar nas 650. Só roda se
a §9.1 não disser "busca NÃO LIMITA".

**No desenvolvimento, o candidato já apareceu** (exploratório): reordenar os 50 primeiros
com o **ΦRank-PhysBERT** leva o artigo certo às 6 fontes em **0,827 contra 0,733** no
primário (+9,3 pontos, IC [+4,7; +14,0]; 19 resgates, 1 perda) — os outros candidatos
(10 fontes, 3 resumos hipotéticos, GTE, fusão) ficam em +2 a +4. Custo: ~11 s na CPU por
pergunta.

**A §9.2 foi ACEITA pelo dono em 2026-10-01**, com o limiar de adoção mais exigente que o
proposto: adota o ΦRank só se o IC de acerto_A′ − acerto_A ficar inteiro acima de **0,03**
(era 0), com até 60 s por pergunta. O braço A′ roda já, por decisão dele (~5 h de GPU); a
comparação com A é pelo juiz e **só é lida depois de I3**.

**O braço A′ rodou nos 650 itens** (2026-10-01/02; `avaliacao/assistente_bracos_A2.json`).
O que se lê SEM o juiz, no primário: o artigo certo entre as 6 fontes em **0,818 contra
0,686** (+0,132, IC [+0,098; +0,166]; 73 resgatados, 7 perdidos), em primeiro lugar em
0,616 contra 0,522; tempo pela regra **49,8 s** (limite 60). No pós-corte, 0,853 contra
0,727. O ganho na busca é maior que o do desenvolvimento (+0,093).

**ΦRank ADOTADO em 2026-10-07** (`avaliacao/assistente_reordenado.json`), pela regra aceita
antes: o acerto da RESPOSTA vai de **0,700 para 0,806** no primário — **+0,106, IC
[+0,072; +0,142]**, inteiro acima dos 0,03 exigidos; 68 perguntas ganhas, 15 perdidas;
pós-corte +0,100. Passou a vir ligado por padrão no `perguntar.py` e na página
(`--sem-reordenar` desliga). **A busca ainda limita:** faltam ~14 pontos para os 0,944 do
braço com a fonte garantida — isso já não é ordem, é representação (trechos do texto
completo, DOC-13 §3).

**A ordem está esgotada (2026-10-09, DOC-13 §9.3, negativo):** nas perguntas de
desenvolvimento, reordenar mais fundo (100, 200), dar 10 fontes ou usar 3 consultas
hipotéticas rende de 0 a +2,7 pontos sobre o sistema adotado — abaixo da barra de 5, e
nada foi ao teste. Cortar os pares do ΦRank em 256 tokens custa 6 pontos. A decisão sobre
o ΦGen está no **ADR-0004, ACEITO pelo dono em 2026-10-09**: não se treina o ΦGen por causa do assistente.

**O próximo passo da busca: piloto autorizado em 2026-10-09** (barra de 5 pontos para construir)
(`docs/04-systems/PLANO-trechos-do-texto-completo.md`, proposto em 2026-10-09). Medido: o
texto completo em disco cobre **52%** do índice (quase nada de 2023 em diante); dos 91
erros de busca de hoje no teste, 49 têm texto → teto de **+9,8 pontos**; indexar tudo
seriam ~87 M de trechos, ~67 GB e ~52 h de GPU; só introdução e conclusão, ~5,8 M, 4,5 GB
e ~3,5 h. Recomendação: um piloto de ~2 h antes de construir, e um estrato de perguntas
tiradas do corpo do artigo — as 650 de hoje vêm do resumo e não enxergam o benefício.

**PASSAGENS SOB DEMANDA — MEDIDAS em 100 perguntas novas (2026-10-12, DOC-13 §9.6): o
assistente de hoje acerta 0 de 100; com as passagens, 50 — +0,500 [0,400; 0,600].** Dois
eixos da regra PASSAM (ganho > 0,15; tempo 46,5 s ≤ 60 s). ⚠️ **A decisão é PENDENTE: falta
o eixo "não piora" nas 500 perguntas do teste, que espera o dono aceitar a regra**
(`REGRA_9_6_ACEITA = False`). Guardas válidas (C 0,010; A′ com o resumo de P, 0 de 70); o
juiz concordou com o julgamento às cegas em 40 de 40. Com a passagem dada de graça o modelo
acerta 99 de 100: o que falta é a busca do ARTIGO (30 das 100 sem ele entre as fontes) e,
menos, a escolha da passagem (12 de 70). O dono autorizou a cópia do texto completo
(`data/processed/textos_por_artigo/`, 12,7 GB no HD: ler um artigo foi de 3,9 s a 24 ms) e
o custo de GPU.

⚠️ **O ensaio nas perguntas do RESUMO (desenvolvimento, 2026-10-13) mostrou o preço: com as
passagens, 0,833 → 0,800** (−0,033 [−0,073; +0,007]; 2 ganhos, 7 perdas — 6 delas `certo`
virando `parcial` por troca de palavras, 1 erro de verdade). Com A″ como definido, o eixo
"não piora" provavelmente não passaria no teste. **Emenda proposta à §9.6** (no git antes
de rodar): o candidato ao teste passa a ser A‴ = passagens + a instrução da §9.7. No
desenvolvimento do resumo ela dá 0,820 (−0,013 [−0,047; +0,020]); no corpo 2, **0,520**
[0,420; 0,620] — ganho e tempo passam de novo (segunda leitura do conjunto, declarada).
**O dono escolhe:** A‴ vai ao teste (recomendado) · A″ vai, como estava · o teste não é
tocado e as passagens ficam opcionais.

✅ **O dono ACEITOU a regra em 2026-10-13: "aceito a regra, opção 1, juiz sim".** A‴ vai
aos 500 do teste primário (`REGRA_9_6_ACEITA = True`, commit `e1bb21b`, antes de rodar), e
um **juiz independente** confere — Mistral Small 3.2 (24B), no Colab, com o mesmo prompt e
o mesmo leitor do juiz da regra. A regra dele está no DOC-13 §9.6, no git antes do teste:
vale com κ ≥ 0,6 contra os 180 veredictos que o Claude selou; a decisão continua a do juiz
da regra; desfecho diferente em algum eixo = FRÁGIL, e a adoção volta ao dono.
`scripts/conferencia_do_juiz.py` (empacota e apura) e `colab/juiz_independente.py`.

🔴 **O TESTE RODOU (2026-10-13): o eixo "não piora" NÃO PASSA — FICA O SISTEMA ATUAL.**
Nos 500 do teste primário, A′ 0,806 e A‴ 0,778: **−0,028 [−0,052; −0,004]**, 12 ganhos e
26 perdas. A estimativa cabe na margem de −0,03, o intervalo não (e fica inteiro abaixo de
zero). Ganho (+0,520 no corpo 2) e tempo (46,3 s) passam; a regra pede os três. **As
passagens e a instrução continuam fora do padrão; `--passagens` segue opcional.** A perda
está onde o passo funcionou: com um trecho do artigo certo anexado (250 itens), −0,048;
sem trecho dele, −0,013; com o artigo certo fora das fontes, zero. 15 das 26 perdas são
`certo` → `parcial`, 9 são `certo` → `errado`. Agregado em
`avaliacao/assistente_passagens.json`; tabelas no DOC-13 §9.6.
✅ **A opção "Ler também o texto completo" está na página (2026-10-14)**, desmarcada: marcada,
a resposta é a de A‴; desmarcada, a de sempre. `--sem-passagens` a tira.

✅ **No modo "texto completo", a ordem dos candidatos funde a busca, o ΦRank e o melhor trecho
do texto (2026-10-17, DOC-13 §9.11, regra aceita antes).** O artigo certo nas 6 fontes:
**corpo 2, 0,74 → 0,86** (+0,12 [+0,06; +0,19], 12 resgates, 0 perdas); **teste, 0,892 →
0,948** (+0,056 [+0,032; +0,082]). Conferido por recontagem independente e revisão
adversarial: sem vazamento, mas **a maior parte do ganho nos conjuntos de confirmação vem de
devolver a ordem da busca à fusão, não do texto** (no desenvolvimento foi o contrário), e a
ordem dá um bônus a quem tem texto. Só posição do artigo, sem juiz. `--sem-ordem-pelo-texto`
desliga. Em aberto: a fusão busca + ΦRank sem texto no modo padrão, com regra própria.

✅ **A BUSCA FUNDIDA COM O BM25 É ADOTADA (2026-10-15, DOC-13 §9.9, regra aceita antes).**
Nos 500 do teste primário: acerto **0,806 → 0,870, +0,064 [+0,034; +0,094]**, 46 ganhos e
14 perdas; o artigo certo nas 6 fontes 0,818 → 0,892; tempo pela regra 44,8 s. Pós-corte
+0,067; corpo 2, P nas fontes +0,04. ⚠️ Margem fina (o limite de baixo passa o 0,03 por
0,4 ponto), e as perguntas favorecem a busca por palavra. **Condição declarada antes do
resultado:** vira padrão depois de o produto rodar nesta máquina sem paginar (índice
lexical lido do disco sob demanda), com o tempo medido de novo.
✅ **Padrão desde 2026-10-15** (`--sem-busca-lexical` desliga): o índice lexical, lido do
disco sob demanda, ocupa 0,06 GB e não muda o tempo (76,1 s sem, 77,6 s com, nas mesmas 20
perguntas). ✅ **A paginação do produto foi resolvida (2026-10-16):** o llama-server segurava
o arquivo do modelo (4,7 GB) na memória mesmo com os pesos na GPU; com `-lm none` cai de
5,05 GB para 0,85 GB residentes, com a mesma resposta byte a byte. **Por pergunta: de ~77 s
para 34,0 s com a busca fundida (30,6 s sem ela)**; máximo de 54 s (DOC-13 §9.9).

🟢 **Item 2 do dono — a busca LEXICAL do artigo, no desenvolvimento (2026-10-14, DOC-13
§9.8, exploratório):** BM25 sobre título + resumo (910 MB, 2 min para construir), fundido
por posição com a busca de hoje, com a pergunta traduzida para inglês. Nas 6 fontes, com o
ΦRank: **corpo 1, 0,627 → 0,733** (+0,107 [+0,060; +0,160], 16 resgates, 0 perdas);
**primário dev, 0,827 → 0,913** (+0,087 [+0,040; +0,140], 14/1). ⚠️ As perguntas foram
escritas lendo o artigo (72% das palavras da pergunta estão no resumo de P), o que favorece
o BM25; o ganho aparece também no terço de menor sobreposição. A confirmação pede perguntas
novas e uma regra aceita pelo dono.

✅ **O juiz independente CONFIRMA (2026-10-14): ROBUSTO.** Mistral Small 3.2 (24B), no Colab:
vale (κ 0,914 contra os 180 veredictos selados do Claude) e dá o mesmo desfecho nos dois
eixos — ganho +0,530 passa; "não piora" −0,024 [−0,052; +0,004] não passa. Entre os dois
juízes, κ 0,886 em 1.300 textos. **A decisão está fechada: fica o sistema atual;
`--passagens` segue opcional.** Agregado em `avaliacao/assistente_juiz_independente.json`.

**Como foi construído (o dono mandou seguir com o item 1 do PLANO §9).**
`phifm.rag.passagens`: depois da busca, o texto completo das 6 fontes é cortado e os 9
melhores trechos para a PERGUNTA entram no prompt, debaixo do resumo do artigo. Desligado
por padrão — o produto não mudou; `--passagens` liga, no `perguntar.py` e na página.

- **A regra de seleção é lexical**: BM25 com a pergunta traduzida para inglês pelo modelo.
  A passagem de ouro fica entre os 12 primeiros de ~340 trechos em **0,85** das perguntas;
  com o encoder do índice, em 0,33 (treinado em resumos, não acha detalhe de método).
- **De ponta a ponta no desenvolvimento** (as 150 do corpo 1, exploratório): acerto de
  0,033 para **0,493** [0,413; 0,573]; **0,755** onde o artigo certo veio; 0,897 onde a
  passagem de ouro foi entregue (78 de 94). O que sobra é da busca do artigo (56 de 150
  sem o artigo certo).
- **A regra da medida está no DOC-13 §9.6, como PROPOSTA** — três eixos: ganho no corpo
  (IC inteiro > 0,15, em 100 perguntas novas), não piorar o teste primário (IC inteiro
  > −0,03, nos 500) e tempo (≤ 60 s). ⚠️ **O teste só é tocado depois do aceite do dono**
  (`REGRA_9_6_ACEITA = False`). Custo: ~5 h de GPU local.
- **O corpo 2 existe:** 100 perguntas novas (`assistente_itens_corpo2.json`), ordens 297 a
  474, 169 passagens lidas, fechadas depois de a regra estar no git.
- **A cópia do texto completo em grupos pequenos existe** (`scripts/indexar_textos.py`,
  6 min, 828.601 artigos). Derivada, fora do git, apagável.
- ⚠️ **A máquina tem 16 GB**: `llama-server` e outra rodada pesada em paralelo travam as
  duas (aconteceu duas vezes em 2026-10-12). Rodadas pesadas vão em fila;
  `medir_passagens.py` segura uma trava do sistema contra rodada em dobro.

**Quando as fontes não trazem a resposta, o assistente afirma em 51% das vezes
(2026-10-12, item 2 do dono).** As 150 respostas de A′ lidas pelo Claude sem veredicto nem
gabarito: nas 145 não certas, 71 abstenções, 62 afirmações, 12 ressalvas seguidas de valor.
Com o resumo do artigo certo no prompt afirma MAIS (58% contra 40%). **Ele não inventa
número** — 5 de 79 afirmações têm número fora das fontes: o erro é de atribuição (o valor é
de outra grandeza ou de outro artigo), e um portão mecânico não o pegaria.

**A instrução que nomeia esse erro existe e foi medida no desenvolvimento (DOC-13 §9.7,
`SISTEMA_RESPOSTA_V2`, fora do padrão):** corta entre um quarto e um terço das afirmações
erradas, com e sem passagens (no corpo: 0,560 → 0,373 sozinha; 0,300 → 0,227 com
passagens). ⚠️ Sozinha, custa nas perguntas do resumo — 0,833 → 0,813 (−0,020
[−0,053; +0,007]); com as passagens, devolve mais do que tira. Não resolve: com o artigo
errado na mão o modelo ainda afirma em um quinto a um terço das vezes. Instrumento: um
classificador de abstenção conferido contra as 150 classes do Claude (κ 0,81; otimista).

**O "corpo" MEDIDO (2026-10-11, DOC-13 §9.5, regra escrita antes): o assistente não
responde o que o resumo não diz — 0,033 [0,007; 0,067], 5 de 150 — e com a passagem certa
entre as fontes acerta 0,940 [0,900; 0,973].** As três guardas valeram (C 0,060; com o
resumo de P no prompt, 4 de 94; juiz contra o julgamento às cegas, κ 0,90). O gerador
BASTA também no corpo: o ADR-0004 não reabre. O artigo certo chega às fontes em 0,627. O
que falta não é índice de trechos nem modelo: é escolher a passagem dentro do artigo já
achado. Proposta para o dono no PLANO §9 (passagens sob demanda, sem nuvem). ⚠️ Bp é o
melhor caso — achar a passagem não foi medido; o juiz confunde abstenção com erro neste
estrato; 56 itens foram gerados duas vezes por um reinício do app (vale o primeiro registro).

**Etapa 0 CONCLUÍDA (2026-10-09) — o piloto dos trechos NÃO passou a barra (DOC-13 §9.4):**
nas 150 perguntas de desenvolvimento, a melhor de 36 combinações de resumo com trecho
rende **+0,7 ponto** (0,827 → 0,833), contra a barra de 5. Nada foi ao teste; o índice de
trechos não é construído para perguntas do resumo. Causa medida: o trecho levanta os
concorrentes (+0,029 sobre o resumo deles) mais do que o artigo certo (+0,004) — a
pergunta sai do resumo, e o resumo já é o texto mais parecido com a consulta. **Falta
medir o "corpo"**, que é o que trechos atenderiam; a decisão é do dono (PLANO §8).

- **O cortador de trechos existe** (`phifm.retrieval.trechos`, DOC-13 §3.1): equação
  indivisível, seção como fronteira, ~160 tokens. **M1:** 0 cortes em 10.000 trechos de
  artigos íntegros; 11 em 5 artigos que já chegam com equação sem par (macro de autor sem
  preâmbulo, ou caracteres que o RedPajama perdeu). A caixa da M1 fica aberta, com o dono.
- **O estrato "corpo" existe:** 150 perguntas cuja resposta está numa passagem do corpo e
  não no resumo (`assistente_itens_corpo.json`), escritas pelo Claude em 288 passagens de
  297 artigos disjuntos do teste e do desenvolvimento. ⚠️ Sem revisão humana; 112 das 150
  vêm da regra que escolhe a passagem de mais números — o estrato pende para medidas,
  parâmetros e detalhes de método; em 29 a guarda numérica não tinha o que conferir.
  **Medido em 2026-10-11** (acima): ~2 h de GPU para os braços, 18 min para o juiz.
- **O piloto rodou:** 28.743 artigos concorrentes das 150 perguntas de desenvolvimento,
  3.096.569 trechos, 1 h 50 de GPU para os vetores e ~10 min de ΦRank. ~2,7 GB
  temporários em `data/processed/assistente/piloto_trechos/`.
- **Página:** o servidor recusava um POST sem ler o corpo, e no Windows isso cortava a
  conexão antes de o cliente ler a recusa (1 ou 2 dos 12 testes falhavam, ao acaso).
  Consertado: o corpo é lido antes de qualquer recusa.

⚠️ Três interrupções na rodada, nenhuma com perda (a rodada é retomável por item): o
`llama-server` sumiu uma vez (o cliente agora o sobe de novo sozinho), e o app passou a
encerrar comandos em segundo plano depois de 30 min, ou 2 h quando se pede mais.

## A BUSCA existe: 1,59 M artigos indexados, página local, 28 ms por consulta (2026-09-24)

Até hoje o projeto media e escolhia o recuperador, e `src/phifm/retrieval` e
`src/phifm/serving` estavam **vazios** — não havia como digitar uma consulta e receber
artigos. Agora há:

| | |
|---|---|
| `scripts/indexar.py` | embute os **1.594.338** artigos de Física da tabela mestra com o ΦEmb do sistema · **57 min** na RX 7600 · 1,2 GB de vetores float16 + 94 MB de metadados em `data/processed/indice_busca/` · retomável |
| `scripts/buscar.py` | consulta no terminal, uma ou em laço |
| `scripts/servir_busca.py` | página em `http://127.0.0.1:8765`, só nesta máquina |

**O que o índice garante, cada coisa com teste:**
- **o texto** é o do treino — `textos_de_documentos` passou a ser a única definição de
  `título. resumo` no projeto, usada pelos pares e pelo índice; 88.807 de 88.807 idênticos
  aos pares de validação;
- **a conta** é a do G1 (`_codificar`, média mascarada normalizada);
- **o modelo** — o manifesto grava o blake3 dos pesos, e a busca recusa outro;
- a **retomada** dá um índice bit a bit igual ao de uma execução contínua;
- nenhum vetor zerado nas 1,59 M linhas (norma entre 0,9999 e 1,0001).

⚠️ **A GPU só ajudou com a conta escrita do jeito certo.** Na DirectML, `matriz @ q` com
a consulta 1-D levou **1.332 ms**; a mesma conta como `mm(matriz, q[:, None])`, **11 ms**
— e em float16, 7,7 s. A matriz fica em float32 na placa (2,4 GB) e a ordem é idêntica à
da CPU (300 de 300 consultas; e um teste). Consulta completa, com embutir: **28 ms**.

**Qualidade no índice inteiro, exploratória** (300 artigos de validação buscados pelo
próprio texto, sem eles mesmos, entre 1,59 M):

| | |
|---|---|
| um artigo citado específico no top-10 | 0,083 |
| **algum** dos artigos que ele cita no top-10 | **0,347** |
| citados no top-10, em média | 0,48 (de ~6,6 citados conhecidos) |

É um piso: os pares guardam até 8 citados por artigo, e um resultado relevante que não
está nessa lista conta como erro. Para comparar, o protocolo de sistema (88.807
documentos) dava recall@10 de 0,28 com um alvo só; aqui o universo é 18× maior.

⚠️ O encoder aprendeu com consultas que são `título + resumo`. Colar o resumo de um
artigo é o uso medido; uma pergunta curta funciona, e a qualidade dela **não foi medida**.
A página avisa.

## T1i — as pequenas a 1 M ficam ABAIXO do sistema: o volume ainda manda (2026-09-24)

A regra do T1h mandou subir `gte-small` e `bge-small` para 1 M de pares; a do T1i
(`colab/t1i_pequenas_1m.py`), escrita antes, compara cada uma com o ΦEmb do sistema com IC
de **97,5%** (Bonferroni sobre 2). Os mesmos pares do T1g (T1a 1,5 M limitado a 1 M, mesma
semente), treino no Colab (2,92 h cada, 95,8 pares/s), medição local na mesma sessão:

| | pares | nDCG@10 | recall@1 | custo | − sistema [IC 97,5%] |
|---|---|---|---|---|---|
| **ΦEmb do sistema** (MiniLM-L6) | 6 M | **0,6223** | 0,4315 | 1,00× | — |
| gte-small | 1 M | 0,6014 | 0,4255 | 1,77× | **−0,0209 [−0,0323; −0,0096] · ABAIXO** |
| bge-small | 1 M | 0,6012 | 0,4255 | 1,77× | **−0,0211 [−0,0323; −0,0100] · ABAIXO** |
| GTE-base (T1g, diagnóstico) | 1 M | 0,6211 | 0,4335 | 4,16× | — |

**Desfecho pela regra: ABAIXO, as duas.** O sistema segura o lugar. No recall@1 empatam
(147 × 135, p=0,51): a perda está abaixo do topo. E ficam ~0,020 abaixo do GTE-base no
mesmo volume — a base grande ainda vale algo que a pequena não tem.

⚠️ As duas deram recall@1 e discordantes idênticos contra o sistema. Conferido que não é
troca de arquivos: pesos distintos (`d6e82ff5…` e `772e8165…`), cada um da base certa, e
nDCG e posições por item diferentes. É coincidência.

**A curva, que é o que isto ensina:**

| base | 200 mil | 1 M | ganho |
|---|---|---|---|
| MiniLM-L6 | 0,5289 | ~0,57 (interpolado entre 400 mil e 1,5 M) | — |
| gte-small | 0,5706 | 0,6014 | +0,031 |
| bge-small | 0,5692 | 0,6012 | +0,032 |
| GTE-base | 0,5964 | 0,6211 | +0,025 |

A 1 M as pequenas estão ~+0,03 acima do que o MiniLM-L6 faria no mesmo volume, e crescem
~+0,013 por dobra de pares. Para alcançar os 0,6223 do sistema precisariam de mais ~1,5
dobra (~3 M); a 6 M, extrapolando, algo perto de 0,64. **Extrapolação não é medida.** O
teste direto — uma pequena a 6 M — custaria ~17 h de T4 a 96 pares/s: não cabe numa sessão
do Kaggle (sem retomada), cabe no Colab com retomada, e compraria no máximo ~+0,02 a um
custo de serviço permanente de 1,77×.

Artefato: `data/processed/avaliacao/t1i_comparacao.json`.

## T1h — duas bases PEQUENAS capturam o ganho de base a 1,75× do custo: `gte-small` e `bge-small` (2026-09-23)

A pergunta, com a regra escrita antes (`colab/t1h_bases_pequenas.py`): uma base moderna do
porte do MiniLM-L6 captura o ganho que o GTE-base mostrou, sem o custo de 4,4×? Cinco bases,
os mesmos 200 mil pares, a mesma receita, treinadas no Colab numa sessão; medidas local na
mesma sessão, protocolo do G1, cada uma contra o MiniLM-L6@200k com IC de **98,75%**
(Bonferroni, 4 comparações). O custo é o de embutir 2.000 textos depois de aquecer, na RX 7600.

| @200k | params | nDCG@10 | recall@1 | custo | candidata − MiniLM-L6 [IC 98,75%] | recall@1 pareado |
|---|---|---|---|---|---|---|
| MiniLM-L6 (referência) | 22,7 M | 0,5289 | 0,3550 | 1,00× | — | — |
| **gte-small** | 33,4 M | **0,5706** | 0,4025 | **1,76×** | **+0,0417 [+0,0284; +0,0550] · ACIMA** | 107 × 202, p=7e-8 |
| **bge-small** | 33,4 M | **0,5692** | 0,3975 | **1,75×** | **+0,0403 [+0,0275; +0,0538] · ACIMA** | 112 × 197, p=2e-6 |
| e5-small | 33,4 M | 0,5402 | 0,3605 | 1,76× | +0,0113 [−0,0006; +0,0237] · EMPATE | 120 × 131, p=0,53 |
| MiniLM-L12 | 33,4 M | 0,5404 | 0,3645 | 1,76× | +0,0115 [−0,0001; +0,0233] · EMPATE | 117 × 136, p=0,26 |

**Pela regra: `gte-small` e `bge-small` estão ACIMA com custo ≤ 2,5×, e são candidatas a
subir de volume** (1 M de pares, como o T1g) contra o ΦEmb do sistema.

- **A base pesa também no porte pequeno, mas não toda base:** o MiniLM-L12 — a mesma
  família com o dobro de camadas — mal se separa do L6, e o e5-small (sem o prefixo para o
  qual foi feito) também não. O ganho vem do pré-treino contrastivo das duas vencedoras, não
  da profundidade.
- **Quanto do efeito de base elas capturam:** o GTE-base@200k fez 0,5964 (medido em
  2026-09-22, contra o ModernBERT; o avaliador reproduz ao milésimo entre sessões, mas a
  diferença não é pareada). Contra o MiniLM-L6@200k de hoje, ~+0,068. As pequenas capturam
  ~+0,041 — cerca de 60% do efeito — a **1,75×** do custo em vez de 4,1–4,4×.
- **O instrumento de custo conferiu:** no ensaio, o GTE-base mediu 4,13× por este caminho,
  perto dos 4,4× do T1f por outro. Modelos idênticos deram 1,00–1,01×.
- **Referência:** o MiniLM-L6@200k (0,5289) fica abaixo do @400k (0,5462) na medida
  esperada — +0,017 por dobra de pares.
- ⚠️ O `bge-small` teve o melhor checkpoint no passo 800 de 1.562 (as outras, no 1.400):
  pico cedo no pool interno. Não muda a leitura; é o que ele tem de melhor.

**Custo do próximo passo:** as pequenas de 12 camadas treinam a ~100 pares/s numa T4
(MiniLM-L6: 165; GTE-base: 44). 1 M de pares ≈ **2,8 h por base**. A meta é o sistema:
0,6223. Extrapolar a curva não é medida.

Artefato: `data/processed/avaliacao/t1h_comparacao.json`. Custo: ~3 h de Colab; medição
local em ~7 min.

## A troca para `transformers` 5.0 achou um não-determinismo no treino em dois processos (2026-09-23)

A `.venv-treino` passou a ser a de `transformers` 5.0.0 (decisão do dono; a 4.48.3 ficou
em `.venv-treino-tf4`). A suíte inteira rodou nela: **1.090 passaram**, e das 9 falhas, 8
são as de ambiente já conhecidas (5 do parser de LaTeX sem `antlr4`, 2 do `reportlab`, 1
do `sklearn`). A nona era real: `test_laco_ddp`, o teste de que duas GPUs treinam igual a
uma, com os pesos divergindo por **5,774×10⁻⁴** contra a tolerância de 10⁻⁵.

Isolado, com os experimentos no rascunho da sessão:

| `transformers` 5.0, CPU, `gloo` | diferença nos pesos após 4 passos |
|---|---|
| 1 processo × 1 processo, em qualquer contexto | 0,0 |
| 2 processos × 2 processos, a mesma execução repetida | 0,0 **ou** 5,774×10⁻⁴ |
| idem, com `torch.use_deterministic_algorithms(True)` | 2 de 4 execuções no desvio |
| rank 0 × rank 1, dentro de cada execução | **0,0 nas quatro** |
| mesma coisa na 4.48.3 | 0,0 sempre |

**Leitura:** na 5.0 a execução em dois processos cai, como cara ou coroa, em um de dois
resultados — idêntico ao de um processo, ou sempre o mesmo desvio, concentrado nos pesos
de atenção. As perdas coincidem a 10⁻⁶ e as normas de gradiente a ~10⁻⁶; os processos
nunca dessincronizam. É um arredondamento por processo que o all-reduce espalha e o AdamW
amplifica, **não a lógica do DDP**. A causa exata dentro da 5.0 não foi identificada.

**O teste passou a provar o que importa**, em vez de exigir reprodutibilidade bit a bit:
contadores de máscara exatos, perda por passo a 10⁻⁵, **norma de gradiente por passo a
10⁻⁵ relativo** (nova), **ranks bit a bit iguais entre si** (nova), e pesos contra o de um
processo a 10⁻³. Os dentes foram conferidos com dois defeitos injetados: um erro de
normalização da perda (pego pela perda) e um que só escala o gradiente — o caso que o
AdamW esconde nos pesos —, pego só pela norma. Estável em 4 rodadas nas duas venvs.

⚠️ **Para o que já rodou no Kaggle:** o pré-treino continuado usou a 5.0 em duas T4 com
NCCL. A GPU nunca foi bit a bit reproduzível, e o que o teste valida é a lógica — que
está provada. Nada muda nos resultados publicados.

## T1g — o GTE-base com 1 M de pares EMPATA com o ΦEmb do sistema, e o sistema fica (2026-09-23)

A pergunta do produto, com a regra escrita antes (`kaggle/t1g_gte_1m.py`): o GTE-base
ajustado em 1 M de pares supera o MiniLM ajustado em 6 M? Os três medidos na mesma
sessão, protocolo do G1:

| | pares | recall@1 | recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| ΦEmb do sistema (MiniLM) | 6 M | 0,4315 | 0,8305 | 0,5636 | **0,6223** |
| **GTE-base** | **1 M** | 0,4335 | 0,8180 | 0,5663 | **0,6211** |
| MiniLM (diagnóstico) | 1,5 M | 0,3890 | 0,7850 | 0,5216 | 0,5780 |

nDCG@10 gte − sistema: **−0,0012 [−0,011; +0,008]**; recall@1 pareado 148 × 144, p=0,861.

**Desfecho pela regra: EMPATE.** O GTE a 1/6 do volume alcança o sistema e não o passa,
e custa 4,4× para embutir. O sistema fica como está.

- **A régua conferiu de novo:** o sistema e o MiniLM@1,5M reproduziram 0,6223 e 0,5780
  ao milésimo, como no ensaio da madrugada e nos registros originais.
- **A curva do GTE cresce devagar:** 0,5964 (200 mil) → 0,6094 (400 mil) → 0,6211 (1 M),
  cerca de +0,01 por dobra de pares. O MiniLM ganhou ~+0,02 por dobra entre 1,5 M e 6 M.
  Extrapolar a 6 M não é medida, e o GTE@6M (~39 h de T4) segue sem sinal que o pague.
- **O diagnóstico confirma a base de novo:** GTE@1M supera o MiniLM@1,5M por +0,043
  [+0,033; +0,054], com 2/3 dos pares.

Custo: 6 h 23 de T4 (43,6 pares/s, a mesma vazão do `t2eq_emb_gte`). Artefato:
`data/processed/avaliacao/t1g_comparacao.json`.

## Caminho B, a SECUNDÁRIA: o §2.3 se repete a 150 M, 11× menor — e a base vale 7× o pré-treino (2026-09-23)

Os quatro encoders ajustados nos mesmos 200 mil pares, medidos na mesma sessão no
protocolo do G1, com as regras escritas antes:

| @200k | recall@1 | recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| ModernBERT-base cru (a barra) | 0,3540 | 0,7200 | 0,4774 | 0,5270 |
| CPT controle (`p_equacao` 0,0) | 0,3635 | 0,7175 | 0,4823 | 0,5297 |
| CPT tratado (`p_equacao` 0,6) | 0,3620 | 0,7290 | 0,4876 | 0,5373 |
| **GTE-base cru** | **0,4170** | **0,7880** | **0,5443** | **0,5964** |

- **Entre os braços:** +0,0076 [+0,0013; +0,0139] → **TRATADO À FRENTE**. O ganho de
  recuperação do §2.3 se repete a 150 M, **11× menor** que a 48 M (+0,084), com o IC
  encostando no zero. recall@1 empata (63 × 60, p=0,86).
- **Contra a barra:** tratado − ModernBERT cru +0,0103 [+0,0032; +0,0176] → **CPT ACIMA
  DA BARRA**.
- **A base:** GTE − ModernBERT +0,0694 → **GTE À FRENTE** (seção de 2026-09-22).

**A leitura conjunta:** 0,4 B tokens de Física com o objetivo do §2.3 compraram +0,010;
trocar de base, sem pré-treino nenhum, compra +0,069. O GTE cru fica +0,059 acima do
melhor braço do CPT. A frase da regra "o encoder do sistema passa a ser candidato a
trocar" foi escrita antes de o GTE entrar na régua — com ele dentro, o CPT sobre o
ModernBERT não é candidato a nada no produto.

⚠️ **A assimetria de spike favorece o tratado** (o controle perdeu 182 lotes em dois
rollbacks e rodou 500 passos com LR pela metade), e com um efeito de +0,0076 ela é do
tamanho que poderia explicar parte dele. Não foi medida. E a primária de MLM deu NÃO
DECIDIDO. O §2.3 chega a 150 M com uma secundária positiva marginal e uma primária nula:
**o efeito encolhe quando a base é forte**, que é o padrão de uma lacuna que a base boa
já fecha.

O que fica para o dono, no [ADR-0003 §9](docs/adr/ADR-0003-phienc-do-zero-ou-cpt.md):
o ΦEnc próprio fecha para o produto; o §2.3 fica publicável com evidência fraca e
positiva; e a pergunta do encoder do sistema segue no T1g (GTE@1M, rodando).

Artefato: `data/processed/avaliacao/t2eq_cpt_emb_comparacao.json`.

## A base do caminho B estava errada: o GTE-base supera o ModernBERT-base por +0,069 a 200 mil pares (2026-09-22)

A pergunta do braço `t2eq_emb_gte`, com a regra escrita antes (`kaggle/t2eq_emb.py` ·
REGRA_GTE): o ModernBERT-base é a base certa para o pré-treino continuado? O T1f só
tinha medido o GTE a 400 mil pares, e a barra do caminho B é a 200 mil. Uma variável,
a base — mesmos bytes de pares, lote 128, 192 tokens, semente 17. Os dois medidos na
mesma sessão, no protocolo do G1:

| @200k pares | recall@1 | recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| ModernBERT-base (a barra) | 0,3540 | 0,7200 | 0,4774 | 0,5270 |
| **GTE-base** | **0,4170** | **0,7880** | **0,5443** | **0,5964** |

nDCG@10 gte − modernbert: **+0,0694 [+0,0580; +0,0812]**; recall@1 pareado, p < 1e-4.

**Desfecho pela regra: GTE À FRENTE.** Os dois braços do CPT, que estão sendo
ajustados agora no Colab, partiram da base errada para o produto. O que o CPT mede
sobre o §2.3 — mascarar equações inteiras ajuda ou não — continua valendo, porque
essa é uma comparação entre os dois braços. O que muda é qual encoder vai para o
sistema.

**A régua conferiu:** a barra, remedida nesta sessão, deu **0,5270** — o mesmo número
do passo 1, medido em 2026-09-17. O avaliador não derivou.

**E bate com o T1f:** o GTE-base@400k fez 0,6094, e aqui, com metade dos pares, 0,5964.
A base explica a maior parte; o volume de pares, pouco.

⚠️ A regra da secundária do CPT (`colab/t2eq_cpt_emb.py`) compara os braços com a barra
de 0,5270, e fica assim — foi escrita antes e não se mexe depois. Mas para o produto a
régua passa a ser 0,5964: para o CPT valer a troca, o melhor braço teria de ganhar
**+0,07** sobre a própria base só com 0,4 B tokens de Física.

⚠️ O GTE-base tem 110 M contra 150 M e contexto de **512 contra 8.192**. Com a
truncagem de 192 tokens do protocolo, o contexto não entra nesta medida — e a
truncagem 192 já foi medida como sem custo (2026-09-10). Entra no produto só se o
sistema passar a ler documentos longos.

Custo: 1 h 17 de T4 no Kaggle; medição local em ~10 min.

## Caminho B, a PRIMÁRIA medida: NÃO DECIDIDO a 0,4 B, e o tratamento pegou mais forte que a 48 M (2026-09-22)

Os dois braços do CPT do ModernBERT-base, medidos pela regra escrita antes
(`kaggle/t2eq_cpt.py`), na fatia disjunta `part-00003`, 2.000 sequências sorteadas,
contexto 1.024, máscara uniforme de 15% nas MESMAS posições, bootstrap pareado por
sequência:

| checagem de manipulação | valor | |
|---|---|---|
| 1 · fração tratada (≥ 0,50) | **0,5490** | ✅ |
| 2 · equação inteira escondida, tratado − controle | **+0,1733** [0,1675; 0,1793] — 0,0266 → **0,1999** | ✅ |

| prova uniforme | equação | prosa | vantagem |
|---|---|---|---|
| controle | 0,9032 | 0,7783 | +0,1249 |
| tratado | 0,9030 | 0,7784 | +0,1245 |
| **primária · diferença das diferenças** | | | **−0,00039 [−0,00161; +0,00087]** |

**Desfecho pela regra: NÃO DECIDIDO.** O IC cruza zero. Não é o negativo do DOC-07;
é "a 0,4 B não dá para ver".

### O que muda em relação ao §2.3 a 48 M

| | proxies de 48 M, 0,6 B | CPT do ModernBERT-base, 0,4 B |
|---|---|---|
| o tratamento pegou? | +0,128 na equação inteira | **+0,173** — mais forte |
| primária (DiD) | **−0,0040** [−0,0058; −0,0022] · CONTROLE À FRENTE | **−0,00039** [−0,0016; +0,0009] · NÃO DECIDIDO |
| assimetria de spike | 1 no tratado, 0 no controle — CONTRA o tratado | 2 no controle, 0 no tratado — **a favor do tratado** |

O efeito negativo de 48 M **não se repetiu**: a 150 M ele encolheu 10× e o IC passou a
cobrir zero. E não é falta de tratamento — reconstruir uma equação inteira escondida
foi de 2,7% para 20,0%, um salto maior que o do proxy. O que não aparece é
transferência para a máscara pontual: com ela, a vantagem em equação sobre prosa é a
MESMA nos dois braços, na terceira casa decimal.

⚠️ E a assimetria desta vez é **a favor** do tratado (o controle perdeu 182 lotes em
dois rollbacks e teve a LR pela metade por 500 passos; o tratado rodou limpo). Mesmo
assim a diferença é ~0 — o que torna o "não decidido" mais forte, não mais fraco.

⚠️ A escala é 0,4 B, contra os 2 B para os quais a ablação foi desenhada, e uma
semente por braço.

### O defeito do comparador, achado ao publicar o número

O `comparar_ablacao_phienc.py` carregava três constantes do §2.3 a 48 M: a escala
("0,6 B"), a regra (`kaggle/t2eq_tratado.py`) e uma ressalva de spike — *"O tratado
teve 1 spike (passo 8.075, rollback de 76 lotes…) e o controle nenhum — assimetria
CONTRA o tratado"*. O artefato do caminho B saiu com as três, e a terceira **inverte o
lado da assimetria real** deste run.

Uma ressalva falsa é pior que ressalva nenhuma: ela tem a forma da honestidade e o
conteúdo errado, e ninguém a confere porque ela já parece o cuidado. Agora escala,
regra e ressalvas saem dos manifestos dos DOIS braços, e um teste reprova a volta das
constantes.

### O que falta para o ADR-0003

A **secundária** é a que interessa ao sistema, e é onde o §2.3 deu positivo a 48 M
(+0,084 de nDCG@10 depois do ajuste contrastivo): os dois encoders do CPT ajustados
nos mesmos 200 mil pares, contra a barra de **0,5270** do passo 1 (o ModernBERT-base
CRU ajustado do mesmo jeito). Sem ela, o caminho B não decide nada sobre o
recuperador.

## Caminho B, 2ª execução do tratado: 0 spikes, e a exportação no Kaggle caiu por um CAMINHO (2026-09-22)

Com o detector corrigido, o braço tratado treinou **os 6.103 passos, com 0 spikes e 0
rollbacks** — contra 3 spikes e a parada no passo 4.489 na primeira tentativa, com o
mesmo dado, a mesma semente e o mesmo orçamento. É a confirmação prática de que os
três alarmes eram composição de lote.

| | controle | tratado (2ª) |
|---|---|---|
| passos | 6.103 | **6.103** |
| spikes · rollbacks | 2 (norma) · 2 | **0 · 0** |
| perda final | 0,9135 | 1,2266 (⚠️ NÃO compara: o tratado resolve tarefa mais difícil) |
| vazão, duas T4 | 15.191 tok/s | 14.617 tok/s (máquina ~8% mais lenta) |
| fração tratada | — | **0,549** ✅ (checagem 1 da regra: ≥ 0,50) |
| passos pulados pelo scaler | 2 | 4 |

⚠️ **E o notebook terminou em ERROR de novo, na exportação, por um motivo novo.** O
manifesto do run guarda o **caminho** do `tokenizer.json`, e num CPT ele aponta para o
cache do HuggingFace **da máquina que preparou a fatia**
(`cache/huggingface/hub/models--answerdotai--ModernBERT-base/snapshots/8949b909…`).
No contêiner do Kaggle esse caminho não existe. No controle isso ficou escondido atrás
da trava do spike: são dois defeitos no mesmo passo, e o primeiro mascarava o segundo.

Custo: a viagem, não o treino — os pesos estavam salvos e a exportação foi refeita
aqui. `models/phienc-cpt-tratado`, do passo 6.103, sem ressalva nenhuma.

Corrigido no exportador: quando o caminho não existe, o arquivo é baixado do Hub **na
revisão embutida no próprio caminho** (`snapshots/<sha1>/`). Resolver pelo NOME da base
seria resolver por nome e não por identidade — a mesma base pode ter outro tokenizer em
outra revisão, e os ids passariam a significar outra coisa sem nada reclamar. Sem
revisão no caminho, a recusa continua.

⚠️ **A lição, que é a mesma três vezes seguidas:** o passo de exportação da célula
nunca tinha rodado até o fim no Kaggle, e cada execução de 7 h revelou um defeito dele
— a trava do spike (19/09), os especiais do tokenizer (19/09, achado aqui) e agora o
caminho do tokenizer (22/09). Os três são baratos de testar e caros de descobrir.

## PB-Formula medido: o denso VENCE o BM25, e a premissa do DOC-11 §6.3 cai (2026-09-18)

O §6.3 diz que este benchmark "mede diretamente a capacidade que recuperação densa
costuma perder: casamento simbólico exato". Medido, com a regra escrita antes
(`scripts/avaliar_pb_formula.py`), no estrato que EXIGE variação notacional — 2.000
itens sorteados dos 24.508, pool de 20.000 documentos, 838.198 equações indexadas,
teto 1,0:

| sistema | r@1 | r@10 | r@50 | MRR | custo |
|---|---|---|---|---|---|
| **BM25** (controle lexical) | 0,7115 | 0,9300 | 0,9790 | 0,7902 | 38 s |
| **ΦEmb do sistema** (MiniLM, 6 M pares) | **0,8595** | **0,9550** | 0,9765 | **0,8966** | 31 min |
| ModernBERT@200k | 0,8295 | 0,9500 | 0,9695 | 0,8760 | 3 h 25 |
| GTE-base@400k | 0,8005 | 0,9200 | 0,9545 | 0,8450 | 2 h 09 |

Pareado por item em recall@10 contra o BM25: ΦEmb **+0,0250** [0,0115; 0,039];
ModernBERT **+0,0200** [0,0065; 0,034]; GTE **−0,0100** [−0,0245; 0,005].

**Desfecho pela regra: DENSO ACIMA DO BM25.** A premissa do §6.3 não vale para estes
modelos, e no recall@1 a distância é bem maior — 0,8595 contra 0,7115, quase 15 pontos.
O benchmark, como especificado, mede algo que o recuperador dense já faz.

⚠️ **O BM25 lê a equação inteira e os densos leem 192 tokens** (a mediana é 81, mas 10%
passam de 238). A assimetria é a favor do BM25, e o denso venceu assim mesmo.

### ⚠️ O defeito que anulou a primeira execução, e o que ele ensina

A primeira rodada (5 h) morreu sem memória de vídeo no terceiro modelo. O conserto —
**um processo por modelo**, porque a DirectML não devolve a memória do anterior —
expôs um defeito maior: cada processo montava um **pool diferente**, com 841.101,
843.127, 836.422 e 831.048 equações. A lista de documentos vem de um `unique()` em
streaming, cuja ORDEM muda entre execuções, e o sorteio dos distratores andava em cima
dela. Os sistemas eram comparados por bootstrap **pareado** sem terem visto os mesmos
distratores.

**Nada acusava:** cada execução, sozinha, imprimia "teto 1,0" e números plausíveis. É a
mesma família das ocorrências de amostragem catalogadas no artigo — invisível por
construção, e dentro da faixa esperada.

E há uma ironia útil: com tudo num processo só, os três primeiros teriam compartilhado
o pool por acidente e o número sairia certo pelo motivo errado. Foi o conserto do
estouro de memória que revelou o problema.

O que ficou: `montar_pool` ordena antes de sortear, `equacoes_do_pool` ordena a saída
do `unique()`, a assinatura do cache carrega `pool_sha` e o número de equações (um
sistema medido contra outro pool é RECUSADO), e um teste monta o pool com a lista em
duas ordens e exige o mesmo resultado. Mais o cache por sistema, que grava cada um no
disco assim que termina — sem ele, a falha teria custado as 5 h de novo.

⚠️ E dois erros meus de operação, no mesmo comando: mandei a saída por `grep | tail`,
que **engoliu os números dos dois primeiros modelos** e ainda mascarou o código de saída
do script (o `0` era do `tail`). A lição do `tail -1` já estava catalogada no projeto
desde 2026-09-12; repeti.

## Passo 1 do caminho B: o ModernBERT-base CRU supera o nosso tratado (2026-09-17)

Antes de gastar ~7 h de acelerador por braço, a pergunta que faltava: quanto uma base
geral de 150 M faz **sem pré-treino nenhum em Física**, nos mesmos 200 mil pares e com
os mesmos hiperparâmetros? Rodou no **Colab** (T4, 2,56 h), fora da cota do Kaggle.

Os três braços medidos LOCAL, na mesma sessão, na mesma GPU, pelo protocolo do G1
(pool de 2.000 desduplicado):

| braço | parâmetros | recall@1 | recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| controle (do zero, `p_equacao` 0,0) | 48 M | 0,2215 | 0,5890 | 0,3391 | 0,3872 |
| tratado (do zero, `p_equacao` 0,6) | 48 M | 0,2985 | 0,6740 | 0,4203 | 0,4712 |
| **ModernBERT-base, sem Física** | **150 M** | **0,3540** | **0,7200** | **0,4774** | **0,5270** |

Dois desfechos, os dois pela regra escrita antes (`kaggle/t2eq_emb.py`):

- **TRATADO À FRENTE** do controle: **+0,084** [+0,071; +0,097]. O ganho do §2.3
  sobrevive ao ajuste — confirmado, e idêntico ao de ontem.
- **MODERNBERT À FRENTE** do tratado: **+0,056** [+0,043; +0,069], bootstrap pareado por
  item.

### O que isso muda

- **Não desfaz o §2.3.** O mascaramento de equações ajuda; só não basta para um 48 M a
  0,6 B alcançar um 150 M treinado em 2 T.
- **Fecha o caminho A na prática.** Um ΦEnc-150M do zero teria de cobrir três ordens de
  desvantagem — tokens, parâmetros e agora +0,056 medidos.
- **Dá ao caminho B um alvo: 0,5270**, e uma pergunta mais limpa, porque os dois braços
  do CPT partem DESTA base — uma variável (`p_equacao`) em vez de atravessar tamanho,
  tokenizer e volume de pré-treino.
- ⚠️ A comparação com o ModernBERT **não é ablação de uma variável**, e a regra dizia
  isso antes. É a barra do produto.
- ⚠️ E é de recuperação, a secundária. A primária do §2.3 — previsão de token de equação
  — segue negativa a 0,6 B (−0,0040).

### Dois brindes da execução

- **O checkpoint do Colab veio em `transformers` 5.16 e NÃO abre na 4.48.** Só pôde ser
  medido porque o venv paralelo com 5.0 existia. É um caso concreto a favor da troca.
- **Os braços de 48 M reproduziram 0,3872 e 0,4712 ao milésimo**, e ontem eles foram
  medidos na 4.48. Confirmação, no nível da MÉTRICA, de que a versão não muda resultado.

### A decisão do dono, agora com número

1. **Seguir com B**: os dois braços de CPT (~7 h de T4 cada, em duas placas), para ver se
   `p_equacao` 0,6 tira o encoder de 0,5270 para cima. Pacote e célula prontos.
2. **Parar aqui** e usar o ModernBERT-base ajustado como recuperador: 0,5270, de graça.
3. **Ir para base ainda mais forte**, na direção do T1f (GTE-base@400k dá 0,6094).
   ⚠️ Esse número **não se compara** com esta tabela: 400 mil pares contra 200 mil.

Artefato: `data/processed/avaliacao/t2eq_emb_comparacao.json`. Detalhe no
[ADR-0003 §8](docs/adr/ADR-0003-phienc-do-zero-ou-cpt.md).

## Caminho B: o laço aprendeu CPT, e as duas fatias estão empacotadas (2026-09-17)

O ADR-0003 aponta para pré-treino continuado do ModernBERT-base com `p_equacao` 0,6, e
faltavam três coisas: o laço só sabia construir modelo do zero, não havia fatia com o
tokenizer da base, e a célula não existia. As três estão feitas; falta publicar e
esperar cota.

### O que o laço ganhou

- `modelo.carregar_base()`: pesos e arquitetura de uma base pronta, em fp32 explícito
  (a armadilha do `GradScaler` que já custou um braço do T1c e dois minutos do T1f), e
  `config_de()` para o laço ter vocabulário, contexto e os FLOPs da MFU. A conferência
  analítica do DOC-07 NÃO se aplica a uma base de fora, e isso está escrito.
- `train_phienc.py --base`: `conferir_base_contra_fatia()` **recusa** se o id de máscara
  da fatia não for o do tokenizer da base, ou se faltar um especial na lista.
- ⚠️ **E o preparador NUNCA gravava `id_mascara`**, que o `especiais_da_fatia` exige
  desde 2026-09-10: **nenhuma fatia tokenizada com um tokenizer de fora podia treinar**.
  O caminho estava fechado por uma incompatibilidade entre dois arquivos, e ninguém
  tinha passado por ele. Agora o preparador deriva e grava.
- Fumaça de ponta a ponta: 10 passos de CPT do ModernBERT-base, perda inicial **1,4005**
  — e não os ~10,8 de um modelo do zero, que é o sinal de que os pesos vieram mesmo.

### As duas fatias, e por que a de avaliação é a parte 3

| | tokens | partes | tamanho |
|---|---|---|---|
| treino | **422.981.018** | 35 e 14 | 1,2 GB |
| avaliação | **62.475.395** | **3** | 179 MB |

As duas com o tokenizer do ModernBERT (`id_mascara` 50284) e a de avaliação declarando
disjunção **por documento**, não só por parte.

⚠️ A de avaliação saiu no sorteio e caiu na `part-00002` — que os braços de 48 M do §2.3
usaram no TREINO. Não contaminaria o caminho B, mas mediria as duas famílias em textos
DIFERENTES, e a diferença entre elas carregaria a diferença entre as fatias. Daí o
`--partes`, que torna a escolha explícita e a grava no manifesto (`partes_escolhidas`):
a parte 3 é a mesma que o §2.3 já usa, e é livre para as duas famílias.

### O pacote

`data/processed/kaggle_t2eq_cpt`, 1.268,9 MB: `tokens_MB.u16.bin` (846,0 MB),
`marcas_MB.u8.bin` (423,0 MB) e o manifesto da fatia. Experimentos
`t2eq_cpt_controle` (dono do dataset) e `t2eq_cpt_tratado` (reusa), com
`tokens_minimos=400_000_000` na identidade — o montador recusa fatia menor, porque
treinar com menos daria mais de uma época sobre o mesmo texto e nada no log diria isso.
Os binários entram por hardlink, então o pacote não custa 1,2 GB a mais no disco.

### A célula, com a regra escrita antes

`kaggle/t2eq_cpt.py`, uma célula para os dois braços (`VARIANTE`), 9 testes pela AST:

- `torchrun --nproc_per_node 2`, e **aborta se não houver duas placas**: um braço em
  duas e o outro em uma daria uma diferença não declarada entre eles;
- `SEQUENCIAS × ACUMULACAO` = 64 sequências por passo, o lote lógico dos proxies;
- **0,4 B tokens** (~7,1 h nas duas placas) porque 0,6 B projeta ~10,7 h contra o teto
  de 9 h da sessão, e `--limite-horas 8.0` confere contra a vazão MEDIDA;
- **LR 1e-4**, de pré-treino continuado: 1e-3 apagaria o que a base sabe;
- primária = diferença das diferenças de `mlm_regiao`, com a linha de base de +0,1286 ao
  lado, e checagens de manipulação que INVALIDAM o run se falharem.

### Falta

1. **Publicar** o dataset (1,2 GB) e os dois notebooks — conta do dono.
2. **Cota**: ~7 h por braço, e o passo 1 decide antes se vale gastá-la.
3. **Medir a vazão real em duas T4** na primeira janela de log do primeiro braço.

## Pré-treino em duas GPUs: pronto, e igual a uma pelos pesos (2026-09-17)

A cota do Kaggle conta horas de SESSÃO, e o laço do ΦEnc usava uma placa só. Com
`torchrun --standalone --nproc_per_node 2 scripts/train_phienc.py` e **os mesmos
argumentos** de antes, o experimento é o mesmo e a vazão quase dobra — o caminho B do
ADR-0003 cairia de ~21,5 h para perto de ~12 h de T4 por braço (estimativa: falta medir
a vazão real em duas T4).

O que foi preciso para "o mesmo experimento" ser verdade, e não aproximação:

- `--acumulacao` é a do passo inteiro; cada processo faz a sua fração dos micro-passos,
  e juntos cobrem exatamente os índices que um processo cobriria.
- ⚠️ **A máscara passou a sair de `(semente, índice do micro-passo)`.** Antes era um
  gerador único cujo estado dependia de quantas máscaras já tinham sido sorteadas: dois
  processos sorteariam a MESMA sequência, e uma retomada de checkpoint já não reproduzia
  a execução contínua. A distribuição das máscaras não muda; a realização muda, então o
  T2a e o §2.3 não se reproduzem sorteio a sorteio com o código novo.
- Perda, norma do gradiente e vazão são a MÉDIA entre processos — o detector de spike e
  o aborto por tempo decidem igual em todos, senão um processo espera o outro para
  sempre. Os contadores do mascaramento são SOMADOS antes do JSON. Só o processo 0
  grava, com barreira, e o checkpoint não leva o prefixo `module.`.

**Provado por equivalência** (`tests/regression/test_laco_ddp.py`, 3 testes): dois
processos `gloo` em CPU terminam com os mesmos pesos que um (< 10⁻⁵), contadores de
máscara idênticos e as mesmas perdas. Uma mutação — os dois processos pegando os mesmos
micro-passos — faz os pesos divergirem 3,9×10⁻³ e o teste reprova. E o script inteiro
por `torchrun`, `proxy-bakeoff` de 48 M, 10 passos: pesos iguais a 1,2×10⁻⁷, perdas
idênticas passo a passo.

Duas armadilhas desta máquina, registradas no teste:
- o `init_process_group` do gloo **trava sem erro**: o nome do host resolve primeiro
  para um IPv6 link-local e para o IP do adaptador **"Topaz Loopback"** (módulo de
  segurança de banco). `GLOO_SOCKET_IFNAME="Loopback Pseudo-Interface 1"` resolve, só
  no processo. No Kaggle (Linux, NCCL) isto não se aplica;
- o `FileStore` não decodifica a URI, e `LLMFísica` vira `%C3%AD`.

### ⚠️ O que falta, e é barato

- ✅ **CONFERIDO pelo dono em 2026-09-17: os notebooks estão todos em "GPU T4 x2".** O
  SDK só documenta `machine_shape: NvidiaTeslaT4` e na interface a única T4 hoje é a de
  duas placas — então **todo run do projeto até aqui recebeu duas T4 e usou uma**. A
  outra placa estava parada dentro da mesma hora de cota. Os logs não pegavam isso
  porque as células imprimem só `get_device_name(0)`; a próxima célula deve imprimir
  `torch.cuda.device_count()`.
- **Medir a vazão real em duas T4** antes de refazer contas de cota — o "quase o dobro"
  é expectativa, não medida.
- O ajuste contrastivo do ΦEmb (`train_embedding.py`) **não** ganhou isto: lá os
  negativos são do lote, e dividir o lote entre GPUs muda a tarefa a menos de juntar os
  vetores entre processos. O passo 1 do caminho B (~1,2–1,8 h) cabe numa placa.

## PB-Formula montado no corpus inteiro — e só 7,8% dos itens exigem variação notacional (2026-09-17)

`scripts/montar_pb_formula.py` nas 44 partes do RedPajama de Física, 4 processos, ~1 h
de extração e segundos de montagem:

| | |
|---|---|
| linhas · `arxiv_id` distintos | 835.379 · **828.601** |
| equações extraídas | 202.365.265 |
| formas canônicas de conteúdo | 27.185.523 (26.389.057 em um documento só) |
| descartadas: comuns demais (> 20 docs) · teto de 3 por documento | 513 · 421.214 |
| **itens** | **374.739**, de 198.301 documentos de consulta |
| pool | 314.161 documentos, teto **1,0** |

Remontado do disco com `--so-montar`: `itens.parquet` **byte a byte idêntico** (sha256
`adb9aec6…`). Resumo versionado em `data/processed/avaliacao/pb_formula_montagem.json`.

### ⚠️ O que os itens exigem de fato

O nome promete "sob variação notacional". `scripts/diagnosticar_pb_formula.py`
(exploratório, não muda itens) classificou cada item pela grafia dos alvos contra a da
consulta, e pelo quanto o documento da consulta se parece com o alvo:

| grafia | itens | | com alvo quase igual (≥ 5 equações em comum) |
|---|---|---|---|
| idêntica, byte a byte | 198.873 | 53,1% | 84.384 |
| superficial — espaço, `\label`/`\tag`, `\nonumber`, `&`, `\,`, ponto final | 138.571 | 37,0% | 45.785 |
| mista | 7.948 | 2,1% | 1.136 |
| **notacional** | **29.347** | **7,8%** | 4.839 |

**Nove de cada dez itens se resolvem casando a string** a menos de marcação. E **36,3%**
ligam a consulta a um documento com quem ela divide 5+ equações; 1.490 pares de
documentos dividem 50+ (a mesma obra duas vezes, ou trabalhos companheiros).

O estrato "superficial" não nasceu pronto: a primeira versão só tirava espaço, e uma
amostra do que sobrava como "notacional" era `\label{eq:x}` contra `\label{eq:y}`, `&=`
contra `=` e ponto final. Os notacionais de agora são `\le`/`\leq`,
`\gamma_{\mu}`/`\gamma_\mu`, `\left\Vert`/`\Vert`.

**Proposta, NÃO decidida, escrita antes de qualquer modelo medido:** o conjunto primário
passa a ser `notacional` sem alvo quase igual — **24.508 itens** —, com
`identica`+`superficial` ao lado como controle de casamento de string. O limiar de 5 é
arbitrário e a distribuição inteira está em `pb_formula_diagnostico.json`. Registrado no
DOC-11 §6.3-medido.

### ⚠️ Dois defeitos que a montagem expôs

- **O contador de "falhas de canonização" deu 0 por construção.** `canonicalizar` é
  total — nenhum `raise`. A docstring dizia que ele media as equações que o RedPajama
  perde (S3b); não mede, e o teste que "provava" a contagem forçava a exceção com
  monkeypatch. Docstring e resumo corrigidos; o contador fica só para exceção inesperada.
- **O corpus de Física tem 6.778 `arxiv_id` em duas linhas**, cópias byte a byte, TODAS em
  partes diferentes: 6.161 entre `part-00033` e `part-00034`, 617 entre `part-00032` e
  `part-00034` — um terço da 34. Provável retomada de coleta. Consequências:
  - os "835.379 documentos" da S3 são linhas; distintos são **828.601**, e os 10,54 B
    tokens estão inflados em 0,8%;
  - **nenhum vazamento no ΦEnc**: os treinos do T2a e do §2.3 usaram as partes 02, 09, 14
    e 35, e as fatias de avaliação a 03 e a 22 — nenhuma de 32, 33, 34;
  - mas o preparador de fatias excluía só PARTES do treino. Guarda nova:
    `dados.recusar_documentos_do_treino` confere o `arxiv_id` de cada parte contra os do
    treino antes de ler o texto, e **recusa** (não filtra em silêncio); o manifesto ganha
    `disjunto_por_documento`. 4 testes, um pela AST.
  - o diagnóstico do PB-Formula tropeçou nelas primeiro: filtrava formas por LINHAS até
    20, e 5 itens ficaram sem ocorrência — a guarda dele pegou.

## Alinhar o `transformers` local ao do Kaggle é viável — medido, NÃO trocado (2026-09-17)

Duas vezes a diferença de versão custou trabalho: o Kaggle roda `transformers` 5.0.0 e a
`.venv-treino` local 4.48.3, então checkpoint gravado lá não abria aqui (`TokenizersBackend`,
`config.json` da 5.x) e teve de ser recomposto. O bloqueio suposto era o
`torch-directml`, que prende o torch em 2.4.1 — e a 5.0 aceita torch ≥ 2.2.

Montada uma venv PARALELA, `.venv-treino-tf5` (a original não foi tocada), e medido:

| | 4.48.3 (`.venv-treino`) | 5.0.0 (`.venv-treino-tf5`) |
|---|---|---|
| torch · DirectML | 2.4.1 · RX 7600 | 2.4.1 · RX 7600 |
| suíte inteira (menos 3 arquivos que pedem `sklearn`) | 1.007 ✅ · 11 saltados · 8 ❌ | **idêntica**: as mesmas 8 falhas |
| checkpoint do Kaggle (`phiemb-t2eq-tratado-200k-melhor`) | **não abre** (`TokenizersBackend`) | abre direto, 0 chaves faltando, 0 inesperadas |

As 8 falhas são de AMBIENTE e iguais nas duas: a venv de treino não tem `reportlab` (2),
`sklearn` (1) nem o `antlr4` do parser de LaTeX do sympy (5). Nenhuma toca o `transformers`.

E o teste que decide — 256 âncoras sorteadas do pool, embutidas por média, fp32:

| modelo | comparação | max \|diferença\| |
|---|---|---|
| ΦEmb tratado (ModernBERT) | pesos do Kaggle na 5.0 × recomposto na 4.48, CPU | **0,0** |
| idem | recomposto (formato 4.48) aberto na 5.0 × na 4.48, CPU | **0,0** |
| idem | 5.0 × 4.48 na DirectML | **0,0** (e 4,6×10⁻⁷ da CPU, nas duas) |
| `phiemb-do-sistema` (MiniLM) | 5.0 × 4.48, CPU | **0,0** |
| `phiemb-gte-base-400k-melhor` | 5.0 × 4.48, CPU | **0,0** |

**Bit a bit.** Os números já medidos na 4.48 valem na 5.0 para as três famílias do projeto, e
a 5.0 lê os dois formatos de checkpoint. Trocar eliminaria a recomposição.

### O que faltava foi medido (2026-09-17)

**Exportação do ΦEnc pela 5.0**, do mesmo checkpoint (`t2a_run_E`, passo 9.155):

| | |
|---|---|
| `model.safetensors` | **idêntico byte a byte** ao da 4.48 |
| ida e volta de logits, na própria exportação | 0,0 nas duas |
| tokenização de textos de teste, 4.48 × 5.0 | **idêntica** |
| logits das duas exportações, lidas pela 5.0 | **0,0** |
| `config.json` | difere: `rope_parameters` × `global/local_rope_theta`, `dtype` × `torch_dtype`, `layer_types`, `tie_word_embeddings`, `reference_compile` |
| `tokenizer_config.json` + `tokenizer.json` | diferem; a 5.0 não grava `special_tokens_map.json` |
| a 4.48 abrindo a exportação da 5.0 | **modelo sim, tokenizer NÃO** (`TokenizersBackend`) |

**Um passo de treino na DirectML** (`train_embedding.py`, base MiniLM do sistema, 20
passos, mesma semente, mesmos pares): os pesos batem dentro de **2,2×10⁻⁵** — não é bit a
bit como na inferência, e não deveria ser: na GPU a ordem de redução varia.

⚠️ **E um susto que não era**: a 5.0 grava LayerNorm de modelos BERT como
`gamma`/`beta` em vez de `weight`/`bias`. Se a 4.48 ignorasse essas chaves, o modelo
carregaria com a normalização NÃO treinada e nada acusaria. Medido: ela renomeia na
carga — **0 faltando, 0 inesperadas**, e a LayerNorm vem com os valores treinados (média
0,61, contra 1,0 de não treinada).

**O veredito:** a 5.0 lê os artefatos da 4.48 e a 4.48 lê os PESOS da 5.0. O que não
volta é o tokenizer (e o `config.json` do ModernBERT, que a 4.48 aceitaria ignorando
chaves — a armadilha já conhecida). Trocar é seguro e elimina a recomposição; voltar
exigiria reexportar tokenizers.

⚠️ **O que continua NÃO medido**: vazão. Os tempos das duas suítes (10 contra 23 min)
rodaram disputando CPU com a montagem do PB-Formula e não comparam nada.

**A troca da venv padrão é decisão do dono.** Se aceita: apontar os comandos do SETUP e do
ESTADO para `.venv-treino-tf5` (ou recriar `.venv-treino` com 5.0), e rodar um passo de
treino na DirectML antes de apagar a 4.48. Sonda em `scratchpad`, não versionada; nada no
repositório mudou por isto.

## Caminho B do ADR-0003: o custo medido, e o passo 1 montado (2026-09-17)

O ADR-0003 aponta para um pré-treino continuado do ModernBERT-base com `p_equacao` 0,6.
Antes de construir, o custo foi medido — e ele não é o do ADR:

| | medido / estimado |
|---|---|
| custo por passo, ModernBERT-base (149,7 M) contra o proxy de 48 M | **2,64×** (CPU, contexto 1.024) |
| vazão estimada na T4 | ~7.800 tok/s |
| 0,6 B tokens (o orçamento da ablação) | **~21,5 h de T4 por braço**, ~0,7 semana de cota |
| 3 B tokens (a conta do ADR, em US$ 3–9) | ~107 h — só com GPU alugada, que é decisão do dono |

E o laço não está pronto para isso: ele constrói o modelo do zero (`construir`), e a
guarda de horas ABORTA um run que não cabe numa sessão de 9 h em vez de gravar e parar
— sessões encadeadas precisariam de outra política. **Decisão do dono: só o passo 1
primeiro.**

**Passo 1, montado e NÃO lançado**: o ModernBERT-base SEM pré-treino, ajustado como
ΦEmb nos mesmos 200 mil pares e hiperparâmetros dos braços do §2.3 — a barra que um
pré-treino continuado teria de superar. Terceira variante de `kaggle/t2eq_emb.py`,
notebook `phifm-t2eq-emb-modernbert` preparado sobre o mesmo dataset (assinatura
`f8d965b66ff9cb62`). Estimativa de ~1,2–1,8 h de T4; restavam ~40 min de cota, então
ele espera a renovação. Regra escrita antes, na célula.

### ⚠️ O "cache no SSD" era uma junction — diagnóstico errado, corrigido antes do estrago

Eu reportei 6,8 GB de modelos do HuggingFace no SSD, "quase todos duplicatas do HD",
e pedi para apagá-los. **Era falso.** `C:\Users\User\.cache\huggingface` é uma
JUNCTION para `D:\LLMFísica\cache\huggingface`: os mesmos arquivos vistos por dois
caminhos, com o mesmo ID. Descoberto ao conferir modelo a modelo antes de apagar — os
"duplicados" batiam com o HD até nos dois modelos que eu tinha acabado de mover para lá.
Apagar teria destruído os únicos exemplares.

O que já tinha sido apagado: uma cópia de 1,2 GB do ModernBERT-base, pelo caminho do C:
— ela estava no HD. Sem perda de função: o ModernBERT-base carrega offline da cópia que
veio de `.hf_cache` (149,7 M, config, pesos e tokenizer completos). **O SSD não tinha
nada a liberar.**

O código fica: `phifm/__init__.py` lê o `HF_HOME` do `.env`, e os nove scripts chamam
`cache_hf_no_hd()` antes do `transformers`. Aponta para o mesmo lugar que a junction, e
deixa de depender dela. A lição sobre o `ruff --fix` desfazer a ordem dos imports
continua valendo.

**A lição deste erro:** um tamanho igual nos dois lados é o sintoma de um link, não de
uma duplicata. Antes de apagar "cópias", conferir se são arquivos diferentes.

## §2.3 — o ganho de recuperação SOBREVIVE ao ajuste: tratado à frente (2026-09-16)

ADR-0003, opção C. Os dois braços de 48 M do §2.3 ajustados como ΦEmb no Kaggle, em
paralelo (controle 47,6 min, tratado 40,5 min), com os hiperparâmetros do T1f
conferidos por AST e 200 mil pares sorteados dos MESMOS bytes do T1a — o mesmo
sorteio nos dois (120.002 documentos citados). Medidos LOCAL, na mesma sessão, pelo
protocolo do G1 (pool de 2.000). Regra escrita antes, em `kaggle/t2eq_emb.py`.

| | controle (`p_equacao` 0,0) | tratado (`p_equacao` 0,6) | tratado − controle |
|---|---|---|---|
| nDCG@10 **antes** do ajuste (MLM cru) | 0,0171 | 0,1391 | +0,122 |
| **nDCG@10 depois** do ajuste | 0,3872 | **0,4712** | **+0,084 [+0,071; +0,097]** |
| recall@1 depois | 0,2215 | 0,2985 | 106 × 260 discordantes, McNemar p = 4,7×10⁻¹⁶ |
| recall@10 depois | 0,5890 | 0,6740 | |

**Desfecho pela regra: TRATADO À FRENTE.** O ganho encolhe com o ajuste, mas fica
grande — +22% em nDCG@10. Pelo ADR-0003, o caminho é B: pré-treino continuado do
ModernBERT-base com `p_equacao` 0,6. A decisão continua sendo do dono do projeto.

### O que acompanha o número

- **Uma semente por braço**, bases de 48 M a 0,6 B, 200 mil pares — metade da receita.
  O absoluto não se compara com o MiniLM@400k (0,5462) nem com o GTE-base@400k
  (0,6094) do T1f.
- **O spike foi contra o tratado** no pré-treino, e ele venceu mesmo assim.
- **O §2.3 fica assim**: o tratamento não melhora a previsão de token de equação
  (primária negativa) e melhora a base de recuperação antes E depois do ajuste.

### ⚠️ Dois defeitos do caminho, os dois consertados antes de medir

- **O conserto do fp16 só valia no Kaggle.** `dtype=` é o nome do argumento no
  `transformers` 5.0; a 4.48.3 local só conhece `torch_dtype`, e o ModernBERT recusava
  o nome desconhecido. `versao_transformers.kwargs_fp32()` escolhe pela versão.
- **Checkpoint gravado no Kaggle não abre na 4.48 local**: `tokenizer_config` com a
  classe `TokenizersBackend` e `config.json` no formato da 5.x. Os checkpoints foram
  recompostos em `models/phiemb-t2eq-{controle,tratado}-200k-melhor` — pesos do
  Kaggle, config e tokenizer da exportação local da base — depois de conferir: config
  com os mesmos valores, vocabulário igual, e 0 de 4.000 textos do pool tokenizados
  diferente (o `tokenizer.json` regravado só carrega padding e truncagem fixos em 192).
  Cada diretório leva um `proveniencia.json`. É a segunda vez que a diferença de versão
  entre o Kaggle e a máquina local custa trabalho; alinhar as duas é uma decisão em
  aberto.

Artefatos: `data/processed/avaliacao/t2eq_emb_comparacao.json`.

## §2.3 — negativo pela regra, 8× na recuperação: o resultado é a discordância (2026-09-16)

A ablação do mascaramento de equações inteiras, a 0,6 B, lida pela regra de
`kaggle/t2eq_tratado.py` (corrigida antes de qualquer número). Fatia `phienc_aval_E`
(parte 3, disjunta do T2a), 2.000 sequências sorteadas, contexto 1.024, as MESMAS
sequências, posições e regiões nos dois braços — conferido nos artefatos.

| | controle (E) | tratado (E, `p_equacao` 0,6) | tratado − controle |
|---|---|---|---|
| checagem 1 · fração tratada | — | 0,5381 | ✅ ≥ 0,50 |
| checagem 2 · equação INTEIRA escondida (104.141 tokens, 1.091 seq.) | 0,0704 | **0,1984** | **+0,128** [+0,122; +0,134] ✅ |
| prova uniforme · acurácia em equação (108.388 tokens) | 0,8694 | 0,8643 | −0,0051 |
| prova uniforme · acurácia em prosa (199.474 tokens) | 0,6944 | 0,6933 | −0,0011 |
| **primária · diferença das diferenças** | vantagem +0,1750 | vantagem +0,1710 | **−0,0040 [−0,0058; −0,0022]** |

**Desfecho pela regra: CONTROLE À FRENTE — o negativo que o DOC-07 manda publicar**, com
a escala de 0,6 B declarada ao lado.

### O que o número diz

**O tratamento pegou.** Reconstruir uma equação inteira escondida vai de 7% para 20% —
quase o triplo. **E não transferiu**: com a máscara pontual, o tratado acerta MENOS
tokens de equação que o controle, e a perda em equação é maior que a em prosa. O
modelo aprendeu a tarefa em que foi treinado, e isso não virou compreensão melhor da
notação.

### O que acompanha o número, e uma ressalva que a própria regra nomeou

- ⚠️ **O resultado cai na direção de um viés declarado antes.** A regra diz: *"O viés
  da prova aponta para o CONTROLE (…) a diferença das diferenças cancela o custo geral
  de distribuição, mas não prova que ele é igual nas duas regiões."* E há um mecanismo
  concreto para ele não ser: o tratado viu token de equação mascarado sobretudo em
  blocos inteiros, e a prova uniforme esconde token de equação isolado, com os
  vizinhos à mostra — o regime que o controle praticou o treino todo. Esse custo
  mora justamente na região de equação. A regra mapeia o resultado para o negativo,
  e ele fica registrado assim; a ressalva vai ao lado, não por cima.
- **O efeito é pequeno**: −0,4 ponto, contra +12,8 pontos da checagem 2.
- **0,6 B, 3,3× abaixo dos 2 B** para os quais a ablação foi preparada; uma semente por
  braço.
- **O spike foi CONTRA o tratado** (rollback de 76 lotes, LR pela metade na entrada do
  decaimento). A diferença das diferenças cancela uma degradação geral, não uma
  regional.
- **A região "equação" é `BIT_MATH`**, inline e display juntos; o tratamento só usou
  display. Separar as duas seria análise EXPLORATÓRIA, feita depois do número, e não
  mudaria o desfecho.
- **As secundárias não rodaram** (recuperação e sonda tensorial). Pela regra, não
  derrubam a primária.

### ⚠️ As secundárias DISCORDAM, e a discordância é o resultado

| secundária | controle | tratado | pareado |
|---|---|---|---|
| recuperação · nDCG@10 (pool do G1, 2.000) | 0,0171 | **0,1391** | +0,122 [+0,109; +0,135] |
| recuperação · recall@1 | 0,0055 | 0,0785 | McNemar p = 3,6×10⁻³⁶ |
| sonda tensorial (72 itens) | 0,333 | 0,375 | 12 × 15, p = 0,70 |

Um fator de 8 entre dois modelos que diferem só em `p_equacao` pedia que a explicação
barata caísse primeiro. **Não é geometria** (diagnóstico exploratório): a anisotropia
dos dois braços é igual — cosseno médio 0,972 e 0,971 —, centrar os vetores não fecha a
diferença (0,021 contra 0,143), e o braço A do T2a, também com `p_equacao` 0, fica em
0,030. **O tratamento não ensina a prever melhor token de equação, e muda muito o que
a representação agregada codifica.** Se isso sobrevive ao ajuste contrastivo do ΦEmb
não foi medido — e é o que decide se importa para a busca.

Exploratória: o negativo da primária mora nas equações em display (−0,0055) e não nas
inline (−0,0015, IC cruza zero).

### Consequência

O DOC-07 §2.3 diz: *"Se não ajudar, é descartado e o negativo é publicado."* O
docstring de `mascaramento.py` chama esta adição de *"a razão científica de treinar o
ΦEnc do zero em vez de ajustar um modelo existente"*. A 0,6 B o resultado é
dividido, e ele não favorece treinar do zero: as marcas de equação saem de offsets de
caractere e servem a um pré-treino continuado de qualquer base. Reavaliação proposta,
**não decidida**: [ADR-0003](docs/adr/ADR-0003-phienc-do-zero-ou-cpt.md) — primeiro ajustar
os dois braços como ΦEmb e ver se o ganho de recuperação sobrevive.

Artefatos: `data/processed/avaliacao/t2eq_*.json` e `t2eq_ablacao.json`.

## A junção do branch do Mac foi SELETIVA, e ela mesma achou quatro defeitos (2026-09-16)

O branch `claude/artigo-modelo-ia-fisica-ey4lbe` — 6 commits de 2026-09-07 e
2026-09-14, feitos numa sessão no Mac — saiu de `8cc7a48` (2026-09-06), **74 commits
atrás de `main`**. Ele foi registrado como juntado, mas não entrou inteiro.

| | o quê | por quê |
|---|---|---|
| ✅ entrou | artigo do programa v0.2 (`docs/papers/rascunho-artigo-recuperacao-fisica.md`), `scripts/artigo_pdf.py` e 11 testes | é único: `main` tem outro artigo, o das armadilhas da recuperação por citação |
| ✅ entrou | `binomial_exata_bicaudal` em `eval/statistics/proporcao.py`, e o `mcnemar_em` passa a usá-la | havia duas cópias da mesma conta |
| ❌ não entrou | `eval/mlm.py`, `eval/phienc.py`, `eval/tensorial.py`, os três scripts e 49 testes | **duplicavam** as três avaliações do §11.2 que `main` já tinha — `mlm_regiao` (2026-09-10), `sonda_tensorial` (2026-09-08) e a corrente exportador → avaliador do G1 (2026-09-08) —, que já rodaram em modelos reais e estão calibradas. O Mac as escreveu a partir de uma base em que `eval/` estava vazio. Tudo continua no branch remoto |

### Os quatro defeitos que a junção expôs

1. **A regressão do `--dispositivo dml` voltou em CINCO lugares** — `avaliar_carregado`,
   `avaliar_um`, `mlm.medir`, `phienc` e `tensorial` —, porque o código do Mac nasceu
   antes de `c35eebb`. **O teste de `main` passaria**: ele fixava o NOME `avaliar_um`.
   Teste novo, sobre comportamento: nenhum `torch.device(<variável>)` em `eval/`.
2. **`--excluir-de` existia duas vezes, com semânticas diferentes** — diretório em
   `main`, arquivo de manifesto no Mac. O bloco do Mac entrou **sem marcar conflito** e
   rodava ANTES do de `main`: toda preparação com a bandeira quebraria. Um merge
   "limpo" que quebra.
3. **A binomial exata ficou duplicada** porque os dois lados fizeram a MESMA limpeza em
   lugares diferentes, os dois com o comentário "não duplicar". Teste novo:
   `math.comb` só em `proporcao.py`.
4. **A regra do braço tratado do §2.3, escrita hoje de manhã, seguia o desenho do
   `mlm.py` do Mac**, e não o de `mlm_regiao` — que já tinha medido que token de
   equação é muito mais fácil que prosa SEM tratamento. Corrigida antes de qualquer
   número do tratado; ver a seção do §2.3.

⚠️ **O artigo v0.2 está defasado**: cita a cadeia de hashes sobre 21,79 GB (hoje 52,40
GB), diz que a remedição do G1 "está em curso" (foi concluída), e não conhece T1f,
T2a, a fatia `math`+`cs` nem o PB-Formula.

**Uma ideia do Mac que fica para depois:** a checagem no regime de EQUAÇÃO — o tratado
tem de vencer quando a própria política de treino dele é a da prova. Não testa a
hipótese; testa se o tratamento pegou. `mlm_regiao` só mede o regime neutro.

## §2.3 — o braço tratado está montado, e é o controle com UMA troca (2026-09-16)

A ablação do mascaramento de equações (DOC-07 §2.3) cabe na cota porque o
**controle já treinou**: é o braço E do T2a, `p_equacao` 0,0, no tokenizer que
venceu. Falta só o tratado — `kaggle/t2eq_tratado.py`, experimento `t2eq_tratado`,
notebook `phifm-t2-equacoes-tratado`. **Lançado em 2026-09-16 às 10:04** (código `9a5956e`); a primeira tentativa de envio caiu ANTES de chegar ao Kaggle, por um travessão decodificado em cp1252 no publicador.

**A célula não é escrita: é `derivar(célula do T2a)`**, com as trocas declaradas no
módulo e cada âncora exigida exatamente uma vez. 14 testes, os centrais pela AST: a
chamada ao `train_phienc.py` difere SÓ em `("0.0", "P_EQUACAO")`, as seis constantes
de orçamento são idênticas, e nenhum texto removido pelas trocas contém orçamento,
semente, fatia, blake3, assinatura ou SHA.

Conferido no notebook preparado, contra o do controle:

| | controle (`t2a_e`) | tratado |
|---|---|---|
| assinatura dos dados | `2ac16870cd62372d` | `2ac16870cd62372d` |
| variante | E | E (travada) |
| `p_equacao` | 0,0 | **0,6** |
| código | `fc1523a` | `fd485b3` — o caminho de treino difere só na correção do corte no fim, que não muda o controle (há teste) |
| metadado do kernel | — | difere só em id, título e arquivo |

⚠️ **Resíduos que não dá para controlar, declarados antes:**
- a imagem Docker é `latest` nos dois, e pode ter mudado desde 2026-09-11. O
  controle não registrou a versão do torch; registrou `transformers` 5.0.0 no config
  exportado. Conferir a do tratado quando ele voltar;
- 0,6 B contra os 2 B para os quais a ablação foi preparada.

### O braço tratado TREINOU (2026-09-16: lançado às 10:04, COMPLETE às 18:24)

| | controle (E, `p_equacao` 0,0) | tratado (E, `p_equacao` 0,6) |
|---|---|---|
| treino | 8 h 08 min | 8 h 11 min (29.435 s) |
| vazão | 20.478 tok/s | 20.972 tok/s |
| fração tratada | — | **0,5381** (sonda previu 0,549) → checagem 1 ✅ |
| exemplos com equação inteira | 0 | 189.413 de 585.920 (32,3%) |
| tokens de equação nos mascarados | 0 | 9,7% |
| spikes | 0 | **1**, no passo 8.075 |
| `transformers` da imagem | 5.0.0 | 5.0.0 |
| exportação local | `models/phienc-t2a-E` | `models/phienc-t2eq-E-tratado` — logits 0, config e tokenizer idênticos ao controle |

⚠️ **A perda final (1,4005 contra 1,2613) NÃO compara os braços**: o tratado resolve
uma tarefa mais difícil em um terço dos exemplos. Quem compara é a regra abaixo.

⚠️ **Assimetria, desta vez CONTRA o tratado**: o spike no passo 8.075 voltou ao
checkpoint 8.000, descartou 76 lotes (~0,8% do orçamento) e reduziu a LR pela metade
até o passo 8.575 — em cima do início do decaimento (passo ~8.240). O controle rodou
limpo. Entra na leitura como ressalva nomeada, junto do número.

**A regra está na célula, e foi CORRIGIDA antes de qualquer número do tratado.** A
primeira versão, publicada com o braço, usava como primária a perda nos tokens de
equação e deixava a diferença das diferenças só para desempate. Ela seguia o desenho
do `eval/mlm.py` do branch do Mac, e não o de `eval/mlm_regiao.py`, que desde
2026-09-10 diz por que isso está errado: token de equação é muito mais fácil que prosa
SEM tratamento (+0,1286 no ModernBERT-base), e um tratado que melhorasse tudo por
igual sairia lido como evidência. Achado na junção do branch do Mac.

Primária corrigida: a **diferença das diferenças** de `mlm_regiao` — (equação − prosa)
do tratado menos (equação − prosa) do controle —, máscara UNIFORME de 15% nas mesmas
posições, fatia disjunta tokenizada com E, 2.000 sequências, contexto 1.024, IC por
bootstrap pareado por SEQUÊNCIA. Positiva → §2.3 sustentado a 0,6 B; negativa → o
negativo que o DOC-07 manda publicar; IC cruzando zero → não decidido, e NÃO é o
negativo. Checagens de manipulação: fração tratada ≥ 0,50, e o tratado vencer com
máscara de equação inteira na prova.

⚠️ **Antes de MEDIR (não antes de treinar)** faltam quatro coisas: o comparador dos
dois braços com o bootstrap por sequência (o script mede um braço por vez), a fatia
de avaliação da parte 22 tokenizada com E (`phienc_aval` é A), a prova com máscara de
equação inteira, e passar 2.000 e 1.024 explicitamente (os defaults são 200 e 512).

**Custo para lançar:** ~8 h 10 min de T4 (o controle levou 8 h 08), das 10 h 25 que
restam.

## T2a — E vence, e só o terceiro instrumento podia dizer isso (2026-09-15)

O braço E terminou no Kaggle (8 h 08 min, 0 rollbacks), foi baixado e **reexportado
localmente**: o Kaggle exporta com `transformers` 5.0, a medida roda na 4.48.3, que
ignora chave desconhecida do config e usaria defaults. Pelo mesmo exportador de A:
78 tensores idênticos, diferença de logits 0, configs A e E idênticos byte a byte.

Três instrumentos, todos sobre partes que nenhum braço viu (40 de 44), cada um com
a regra commitada ANTES do próprio número:

| instrumento | docs | viés favorece | A | E | A − E |
|---|---|---|---|---|---|
| 1 · 15% dos tokens | 2.000 | E (tokens curtos) | 0,66534 | 0,58780 | **+0,078** [+0,074; +0,083] |
| 2 · unidades comuns inteiras | 2.000 | A (marginais ≥ conjunta) | 1,30962 | 1,36795 | **−0,051** [−0,056; −0,046] |
| 3 · PLL-word-l2r nas mesmas unidades | 1.000 | resíduo leve para A | 0,89688 | 0,85004 | **+0,047** [+0,043; +0,050] |

Bits por byte, menor é melhor. **Pela regra (`9d08f32`): E à frente na l2r é robusto,
e a §8 do DOC-05 cai** — o regex de LaTeX custa, a 0,6 B.

### Por que foram três, e não um

- **O instrumento 1 era o pré-registrado, e a regra dele já dizia que "E vence" é
  ambíguo**: 15% dos tokens de E escondem pedaços menores, cercados de fragmentos
  visíveis da mesma palavra. O resultado caiu no lado para onde ele empurra.
- ⚠️ **O desempate escrito na docstring era o instrumento errado.** Ela mandava rodar
  a pseudo-verossimilhança original (um token por vez), que tem o MESMO viés, mais
  forte — Kauf & Ivanova (ACL 2023) mediram. Corrigido antes de rodar. Terceira vez
  que o instrumento nomeado de antemão é o errado, depois de acurácia de MLM aqui e
  McNemar sobre top-k no T1b2.
- **Os instrumentos 1 e 2 se anularam**, cada um a favor do braço que favorece. Dois
  ICs estreitos, de sinais opostos: um instrumento enviesado com poder de sobra acha
  o viés com a mesma confiança com que acharia o efeito.
- **O 3 cai DENTRO do intervalo que 1 e 2 cercam** (+0,078 > +0,047 > −0,051), como
  a teoria prevê. E a queda de 2 para 3 é maior em E (−0,52) que em A (−0,41): E
  pagava mais a folga entre marginais e conjunta, que é o mecanismo nomeado. (2 foi
  medido em 2.000 documentos e 3 nos primeiros 1.000 deles; a comparação é
  aproximada.)

Medido antes de desenhar o 2: unidades de mais de 8 tokens são 6% das unidades e
**53% dos bytes**. A diferença entre os tokenizers mora no LaTeX longo sem espaço.

### O que acompanha o número

- ⚠️ **Assimetria não controlada, a favor de E.** A teve um spike no passo 3.798:
  voltou ao checkpoint 3.500, descartou 299 lotes (~3,3% do orçamento) e fez 500
  passos com LR pela metade. E rodou limpo. Estimativa de ordem de grandeza, NÃO
  medida: 3% a menos de atualizações no platô, seguidas do decaimento final, move
  bem menos que os ~5% de diferença. Só uma segunda semente de A resolveria.
- **0,6 B, 8,3× abaixo do protocolo do §11.2**, uma semente por braço.
- **O resíduo do 3 favorece A**, e E venceu apesar dele.

### O que isto muda

- **O controle da ablação do §2.3 passa a ser o braço E**, e o braço tratado tem de
  usar o tokenizer E. A célula do T2a avisava que com E `\frac` fica estilhaçado e o
  mascaramento por span "se comportaria de outro jeito". **Medido, e não se comporta**
  (`scripts/sondar_tratamento_equacoes.py`, 20.000 janelas de 1.024 por fatia,
  `p_equacao=1`):

  | | fração tratada | sem display | só curtas | só grandes | equação escolhida (tokens / caracteres, p50) | cortadas no fim |
  |---|---|---|---|---|---|---|
  | E | 0,5645 | 8.354 | 111 | 244 | 75 / 160 | 9,5% |
  | A | 0,5815 | 7.994 | 116 | 260 | 73 / 156 | 9,6% |

  Dentro das equações em display, A e E gastam praticamente os mesmos tokens. As
  fatias diferem em documentos (E usou 3 partes, A 4), então a diferença de 0,017 não
  é atribuível ao tokenizer.
- ⚠️ **O que a sonda achou vale para os DOIS tokenizers, e é sobre o contexto.** A
  fração tratada documentada, 0,883, foi medida a 8.192. A 1.024 ela cai para
  **~0,56**, porque 42% das janelas não têm nenhuma display começando nelas. Mas a
  intensidade SOBE: uma equação de ~75 tokens num orçamento de 307 é ~17% dos
  mascarados, contra ~3% a 8.192 (estimado pela mediana de 79 tokens num orçamento de 2.457). Com o `--p-equacao 0.5` planejado, ~28% dos
  exemplos mascaram uma equação inteira. `train_phienc.py` avisa abaixo de 0,5 de
  fração tratada; 0,56 passa, perto.
- ⚠️ **Inconsistência no código, a decidir antes do braço tratado.** `desempacotar`
  descarta a equação que a janela corta no COMEÇO ("truncada, não pode ser tratada
  como inteira"), mas a cortada no FIM mantém o id e é mascarada como se estivesse
  inteira: **9,5% das escolhidas**.

  ✅ **Corrigido em 2026-09-16** (`dados.desempacotar(continua_depois=)`, que o
  `Fluxo` preenche olhando a marca do token seguinte). Nas mesmas 20.000 janelas de
  E: atravessam o fim **0**, e a fração tratada vai de 0,5645 para **0,5489** — caiu
  1,6 ponto, não os ~5 que eu estimei, porque sem a cortada a seleção escolhe outra
  equação inteira da mesma janela quando há. Um teste trava que o CONTROLE já
  treinado não muda: com `p_equacao=0`, a mesma janela dá a mesma máscara byte a
  byte com e sem a correção.

  **Braço tratado: `--p-equacao 0.6`**, decidido antes de ele existir. Com a fração
  medida, dá ~33% dos exemplos com equação inteira — a estimativa errada acima
  apontava ~30%. 0,5 daria ~27%, a intensidade original.
- **O caminho de treino não mudou** desde `fc1523a`, o commit que treinou E: o braço
  tratado pode rodar sobre o mesmo código e diferir só no `--p-equacao`.
- A §8 e a §11 do DOC-05 foram reescritas com este resultado (§8-medido, §11.2-medido), e o critério E1 de fertilidade ficou marcado em tensão com ele.
- Pausa no meio da l2r: o processo foi suspenso (`NtSuspendProcess`) para liberar a
  GPU e retomado 38 min depois, sem erro — a conferência do atalho da cabeça e a de
  bytes idênticos passaram no fim.

## A sonda de domínios: `math` e `cs` dobrariam o LaTeX (2026-09-12)

A pergunta era "dá para aumentar o corpus para o modelo ser mais preciso?". O
projeto já tinha respondido **não** por três caminhos — o corpus tem 27,75 B contra
os 15–30 B que o DOC-07 §2 pede; o T1a mediu platô de volume; e o T1f mostrou que a
base entrega com 400 mil pares o que 6 M entregaram. Mas a resposta certa não era
"não": era **"volume não, integridade matemática sim"**.

De 27,75 B tokens, só ~10,5 B são LaTeX íntegro. O peS2o é 14,60 B e tem ambiente
de equação em **0,0%** dos documentos. Então a pergunta útil virou: quanto LaTeX
existe no RedPajama que o filtro de Física **descartou**?

    5 de 100 shards sorteados · 4,62 GB · 1,8 min

    classe                  docs       %    G chars   chars/doc
    fisica_ja_no_corpus   39.705   52,2%     2,031      51.154
    math                  18.977   25,0%     1,370      72.211
    cs                    15.283   20,1%     0,862      56.395
    stat                   1.061    1,4%     0,067
    desconhecido             511    0,7%     0,029

    extrapolando ×20:  math + cs = 685.200 docs · 44,6 G chars
                       +106% sobre os 42,15 G chars da Física

### ⚠️ A régua da sonda, e por que ela é a parte que faz o número valer

A Física extrapolada dá **794.100** documentos contra **828.601** em disco: erro de
**−4,2%**. Uma extrapolação sem conferência é afirmação; com ela é medida com viés
conhecido, e o ganho real fica ~4% acima do estimado.

E `desconhecido` ficou em **0,7%**, então os metadados dos negativos cobrem quase
tudo que o RedPajama traz — o piso de erro da classificação é baixo.

### Três coisas que a sonda mostrou e eu não esperava

**`math` tem papers 1,41× mais longos que Física** — 72.211 contra 51.154
caracteres. Ele é 25,0% dos documentos e **30,5% dos caracteres**.

**Os cross-list já estavam cobertos.** 123.418 ids de `math` e 56.023 de `cs`
também estão na tabela mestra de Física; o filtro atual já os guardou, então saem
da conta do ganho. Contá-los infliaria o resultado com o que está no disco.

**A Física é 52,2% do RedPajama-arXiv**, não os ~43% que a docstring do módulo
estimava a partir de UM shard.

### ⚠️ O que a sonda NÃO responde, e é a decisão de verdade

Ela mede **volume de LaTeX**. Composição é outra coisa: acrescentar `math`+`cs`
põe **45% de não-Física** no corpus de um modelo de Física.

E há evidência deste projeto de que domínio importa: o T1c mediu que o PhysBERT
vence o `gte-base` **do mesmo tamanho** (p=0,0062) e concluiu "não é diversidade de
base nem capacidade — é **pré-treino em Física**". Diluir o corpus em 45% de
matemática e computação vai na direção oposta dessa medição.

**Nenhum número deste projeto mediu esse trade-off.** O caminho honesto é treinar o
ΦEnc uma vez com os 27,75 B que existem, ver onde ele perde, e só então decidir —
porque hoje não há treino de referência contra o qual medir ganho nenhum.

Custo se a decisão for coletar: **92 GB de download, ~45 min, US$ 0**. O bruto
não aterra — a saída são ~13 GB de parquet.

### Dois defeitos que a sonda expôs no caminho

**1. Dois ESCOPOS no mesmo artefato, e eu li o total da fonte 5× menor.** O
`_progresso.json` da coleta dizia `shards_lidos: 100` com
`registros_vistos: 350.451`, e a primeira estimativa que dei saiu daí: "a fonte tem
350 mil documentos". Ela tem ~1,4 M. A causa é uma assimetria no laço — o shard
pulado por retomada incrementa o contador de shards e **não passa por `processar`**,
então registros e bytes não crescem com ele.

⚠️ E o `filtrar_hf.py` já gravava `escopo_dos_numeros: "esta execução, não o
acumulado"` pela MESMA razão, num artefato irmão. **Quarto caso em dois dias** de
lição paga e aplicada num arquivo só — depois do `dtype=float32` (rerank tinha,
embedding não), do `console.utf8()` (dez scripts tinham, o verificador do corpus
não) e do `--dispositivo dml`.

Agora os nomes dizem o escopo, `como_dict()` separa os dois blocos, e o artefato
carrega a conta certa: **documentos em disco ÷ taxa**.

**2. O artefato não serializava, e o erro esperou o download terminar.** A primeira
execução leu os 5 shards, contou tudo, e morreu em `TypeError: Object of type int64
is not JSON serializable` na gravação — `permutation` do numpy devolve `np.int64`.
Os números ficaram só no log e os 4,62 GB foram refeitos.

Mesma família do "guarda depois da escrita não é guarda": um defeito no ÚLTIMO passo
espera o trabalho caro terminar para aparecer. O teste novo monta o artefato com
tipos de numpy dentro e exige que serialize, sem tocar na rede.

### E a suspeita que motivou a investigação estava errada — felizmente

Eu desconfiei de duplicação, porque o manifesto atesta 835.379 registros e a última
execução guardou 182.926. Medido: **835.379 linhas com 828.601 ids distintos,
1,01×**. O corpus está limpo, e é bom que esteja — o S3b mediu que duplicação em
pré-treino **degrada 16,6%**. A discrepância era o defeito 1, não duplicata.

## T1f — a base importa mais que o volume de ajuste (2026-09-12)

    GTE-base@400k   nDCG@10 0,6094 · recall@1 0,4300 · recall@10 0,8010
    MiniLM@400k     nDCG@10 0,5462 · recall@1 0,3725 · recall@10 0,7395
                            +0,0633           +0,0575           +0,0615

    pareado em recall@1, McNemar exato: 219 × 104 em 323 discordantes
                                        p = 1,45e-10

Uma variável — a base —, os dois ajustados nos **mesmos** 400 mil pares sorteados,
com os mesmos hiperparâmetros, e os dois checkpoints medidos na MESMA sessão local
pelo protocolo do G1. Custo: 2,24 h de T4, zero de upload.

### ⚠️ E o número que vale mais: empata com o ΦEmb do SISTEMA, que treinou em 6 M

    GTE-base@400k  contra  ΦEmb do sistema (6M):  147 × 150,  p = 0,908

O recuperador que está no sistema hoje custou **15× mais pares** para chegar onde o
GTE-base chega com 400 mil. A tese do T1a era que volume e diversidade de dados
compram desempenho — e compram: o sistema saiu de 0,546 para 0,622 nessa escada.
O T1f mostra que **trocar a base compra a mesma coisa, de uma vez**.

### ⚠️ E eu quase registrei um FALSO NEGATIVO, pelo default de uma bandeira

A primeira medição rodou com `--n 256`, que é o **default** do
`avaliar_encoders.py`. O G1 vigente usa **n=2000**. Com 256 candidatos a tarefa é
muito mais fácil, e as duas escalas não se comparam:

    n=2000   SciBERT 0,254 · PhysBERT 0,351 · MiniLM-L6 0,476
    n= 256   SciBERT 0,469 · PhysBERT 0,535 · MiniLM-L6 0,732

Nesse protocolo errado o T1f dava **+0,039 e p=0,161** — "empate, vantagem não
estabelecida". No protocolo certo dá **+0,0633 e p=1,45e-10**. O próprio help da
bandeira avisa que *"256 não separa margens de ~0,02"*, e a tabela de validade em
`eval/encoders.py` lista "mesmo `n_candidatos`" como condição.

O que me salvou foi estranhar o 0,830 ao lado do 0,6223 histórico antes de escrever
— exatamente a armadilha que o T1d documentou ("comparar contra o número histórico
teria reportado SETE VEZES o efeito real"), a um passo de entrar neste arquivo pela
minha mão. **Um default não é um protocolo.** O n=2000 reproduziu o 0,622 do
sistema ao milésimo, e foi isso que confirmou a régua.

### O que isto decide, e o que NÃO decide

Pela regra pré-registrada na célula, "GTE VENCE" não é troca de base. O GTE-base
leva **954 s** para embutir o mesmo universo contra 217 s do nosso — **4,4×**, e
essa conta é permanente. Pagar 4,4× de inferência para **empatar** com o que já
está no sistema não se justifica.

O que a sonda decide é que as **~39 h de um GTE-base@6M** passaram a valer a
pergunta: se a base entrega a 400 mil o que o volume entrega a 6 M, o efeito das
duas coisas juntas é o que falta medir. E aí a margem tem de pagar os 4,4×.

⚠️ Ressalva que fica: o G1.2 **não** foi tocado por esta medição. O GTE-base tem
109 M contra os 335 M do GTE-large, razão 1/3,1 — a cláusula pede rival de ≥ 10×,
ou seja ≥ 1.095 M. O critério continua fechado pelo ΦEmb de 23 M.

## Três instrumentos estavam errados, e nenhum dava erro (2026-09-11)

O dia foi montar o T2a e o T1f. O que apareceu no caminho foi mais caro que os dois.

### 1. Eu escolhi a medida primária pelo PODER, não pela validade

Pré-registrei o **MLM por região** como primária do T2a porque ela tem ~154 mil
tokens pareados. Só depois perguntei se ela mede a coisa certa.

**Acurácia de MLM não compara tokenizers.** A e E partem o mesmo texto de jeitos
diferentes: um token de E é mais curto (5,14 bytes contra 7,07), então prevê-lo a
partir da vizinhança é mais fácil — sobra mais redundância local depois de
mascarar. Mascarar `\fr`, `ac` e `{` separadamente é mais fácil que mascarar
`\frac` de uma vez.

**E marcaria acurácia maior sem ser modelo melhor**, e o viés aponta CONTRA a
hipótese sob teste — que é o que torna o erro difícil de ver: "E empata com A"
pareceria uma refutação honesta da §8 quando é o instrumento.

É a mesma falha do T1b2 numa forma nova. Lá a regra pré-registrada nomeava McNemar
sobre pertinência ao top-k para julgar um reordenador, que reordena DENTRO do
top-k. **Pré-registrar não salva de escolher o instrumento errado.**

A primária passou a ser **bits por byte** — numerador é informação, denominador é
TEXTO, e a conta não pergunta em quantos pedaços o texto foi cortado. A acurácia
fica como diagnóstico, com o viés nomeado.

⚠️ E o viés RESIDUAL não some: mascarando 15% dos tokens de cada um, A esconde
pedaços maiores por máscara. O teste é conservador para A — **vitória de A é
robusta; empate e derrota são ambíguos** e pedem a pseudo-verossimilhança canônica
(um passe por token) antes de virar conclusão.

Não é teoria: o ensaio mediu E com acurácia MAIOR (0,0237 contra 0,0195) e bits por
byte PIOR (2,890 contra 2,761), em modelos de 30 passos. A discordância prevista,
observada.

### 2. O laço sabia projetar o custo e não fazia nada com a projeção

`horas_estimadas` estava definida em `pretrain/laco.py` e **não era chamada em
lugar nenhum**.

Isso importa porque dimensionar um run por FLOPs é supor a MFU, e a 48 M de
parâmetros a suposição é frouxa — a banda de memória manda mais que o tensor core.
15% contra 25% de MFU é **8,9 h contra 5,9 h** num run de 0,8 B: os dois lados de
uma sessão de 9 h. O Kaggle desliga no relógio e este laço não retoma entre
sessões, então um run que não cabe não entrega 90% do treino — entrega nada.

`--limite-horas` aborta na SEGUNDA janela de log (a primeira carrega autotune do
cuDNN e mede devagar por construção). Custa ~2 min em vez de 9 h. Verificado: a 257
tok/s de CPU disparou no passo 5, gravou o estado e saiu com código 1.

### 3. Um ensaio geral de 7 minutos pagou por si

Antes de gastar 15 h de T4, rodei a cadeia inteira em miniatura: treinar 30 passos
com A e com E, exportar, e rodar as três medidas do §11.2. Achou um bug real —
`avaliar_encoders.py --dispositivo dml` morria no primeiro modelo, depois de
carregar 133 mil pares de validação e sortear o pool, porque `torch.device("dml")`
LEVANTA: "dml" não é tipo de device do torch, vem de `torch_directml.device()`.

E `dml` é a única bandeira que vale a pena usar numa RX 7600. **Uma escolha que a
CLI oferece e o código recusa é pior que uma que não existe**: ela falha depois de
o trabalho caro já estar feito.

### O fio que liga os três

Nenhum dos três dava erro. O MLM por região rodava e devolvia um número; o laço
rodava até o fim ou até a sessão morrer; o `--dispositivo dml` estava na lista de
escolhas da CLI. **Um instrumento errado que não falha é mais caro que um que
falha**, porque o resultado dele entra no documento.

E o quarto, no fim do dia, fecha o padrão: `manifesto_corpus.py --verificar`
levantava `UnicodeEncodeError` ao imprimir ✅ em cp1252 — a verificação PROFUNDA
relia os 40 GB e morria na última linha. **Um verificador que não consegue dizer o
que encontrou não verificou nada**, do ponto de vista de quem espera a resposta.

### O que mais mudou no dia, em uma linha cada

* **T2a empacotado**: 5.412,8 MB, as duas fatias num dataset só — uma assinatura só.
  As fatias bateram com o pré-registro (A: 900.776.840 tokens de 64.864 documentos;
  E: 901.445.268 de 57.152), e as partes de E são PREFIXO das de A, então os dois
  braços leem o mesmo fluxo de documentos e E só para antes.
* **O empacotador recusa** tokenizer que não bate com a variante, `tokenizer_sha`
  igual, orçamentos com >1% de diferença, e divergência em corpus/semente/contexto.
  São guardas contra **um nulo fabricado**: dois braços na mesma fatia dariam empate
  perfeito, e "a §8 não vale nada" é como isso se leria.
* **`Experimento.variante`** põe o braço na identidade e não numa bandeira — com uma
  bandeira esquecida, o segundo kernel treinaria o primeiro de novo, 7,5 h para
  produzir o mesmo modelo duas vezes.
* **A espera do publicador** era fixa em 900 s, calibrada em pacotes de 200–780 MB.
  O T2a sobe 5,4 GB. Agora 900 s + 120 s/GB — e errar por baixo tem consequência: a
  mensagem de timeout convida a republicar, e uma versão nova do dataset quebraria a
  assinatura que a célula confere.
* **`avaliar_bits_por_byte.py`**: janela de texto COMUM (tokeniza em todos os braços
  com offsets e corta no menor ponto que cabe em todos), pareamento por DOCUMENTO —
  entre tokenizers não existe "a mesma posição" —, e IC por bootstrap reamostrando
  documentos. Fumaça com o mesmo modelo contra si mesmo: **Δ 0,00000**.

## O MLM por região rodou num modelo real, e a leitura dele muda (2026-09-10)

A medida nunca tinha visto um logit. Para rodá-la num modelo de prateleira faltavam
duas peças, agora feitas: o `preparar_dados_phienc.py` ganhou
`--especiais-do-tokenizer` (o default, que produziu os 2,00 B tokens, **não muda**) e
o avaliador passou a ler máscara e especiais **do tokenizer do modelo medido**, em
vez das constantes do projeto.

**ModernBERT-base**, 2.000 sequências da fatia disjunta, 39,4% de token de equação,
**192 s**:

| | |
|---|---|
| acurácia em **equação** | **0,8765** (60.781 tokens) |
| acurácia em **prosa** | 0,7480 (93.155 tokens) |
| **vantagem em equação** | **+0,1286** |

### ⚠️ E é isto que muda a leitura da medida

O ModernBERT-base **nunca viu mascaramento consciente de equação**. Mesmo assim
prevê token de equação muito melhor que prosa — LaTeX é redundante: fechado um
`\frac{`, o `}{` e o `}` vêm quase de graça.

**Logo, uma `vantagem_em_equacao` positiva no braço tratado NÃO é evidência da
hipótese do DOC-07 §2.3.** Ela já é +0,13 sem tratamento nenhum. O que testa a
hipótese é a **diferença entre braços** dessa vantagem — uma diferença de diferenças.

Sem essa linha de base ao lado, o número sairia com a cara de sucesso do
mascaramento por span quando é propriedade do formato. A `Contagem.como_dict()`
passou a emitir `linha_de_base_sem_tratamento: 0.1286` junto de cada resultado, e um
teste fixa isso.

### E dois defeitos do mesmo tipo, no mesmo dia

`--emb` e `--modelo` eram `Path`, e no Windows `Path("answerdotai/ModernBERT-base")`
sai com barra invertida do `str()` — o `from_pretrained` não reconhece. Apareceu no
`diagnosticar_teto.py` de manhã e no `avaliar_phienc_mlm.py` à noite. **Onde um
script aceita "modelo", o tipo certo é `str`.**

O segundo custou 3 min de execução: o `.name` num `str` estourou **depois** do laço,
na hora de imprimir. O artefato já estava gravado — a ordem "gravar, depois
imprimir" é o que salvou, e é a mesma lição do `reconfigure(encoding)`.

## O GTE-base zero-shot EMPATA com o nosso ajustado no top-10 (2026-09-10)

Medido local, sem cota: os dois candidatos a base contra o recuperador do sistema,
no universo real de 88.807 e nas mesmas 2.000 consultas.

| modelo | r@1 | r@10 | r@100 | r@200 | mediana | custo |
|---|---|---|---|---|---|---|
| **ΦEmb do sistema** (23 M, 6 M pares) | 0,0655 | **0,2810** | **0,6325** | **0,7300** | 43 | 217 s |
| **GTE-base zero-shot** (109 M) | 0,0625 | 0,2755 | 0,5615 | 0,6450 | 64 | 954 s |
| MiniLM-L6 zero-shot (23 M) | 0,0520 | 0,2130 | 0,4555 | 0,5335 | 152 | 222 s |

| pareado contra o ΦEmb | k=10 | k=100 | k=200 |
|---|---|---|---|
| GTE-base zero-shot | **empate**, p=0,545 | ΦEmb vence, p=5,7e-15 | ΦEmb vence, p=2,2e-20 |
| MiniLM-L6 zero-shot | ΦEmb vence, p=2,7e-15 | ΦEmb vence, p=1,1e-70 | ΦEmb vence, p=3,5e-80 |

**Um modelo de prateleira, sem uma linha do nosso dado, empata com o nosso ajustado
em 6 M de pares — na métrica que o sistema serve.** Depois de o ΦRank sair, o
sistema entrega o top-10 do recuperador, e é ali que o empate acontece.

Ele perde fundo (recall@200 0,6450 contra 0,7300), mas o sistema não usa mais
profundidade.

### O que o ajuste por citação vale, agora medido no universo real

O MiniLM-L6 é a **nossa base**. De zero-shot para o ΦEmb de 6 M:

    recall@10    0,2130 -> 0,2810   (+0,068, p=2,7e-15)
    recall@100   0,4555 -> 0,6325   (+0,177)

O ajuste funciona, e funciona bem. O problema é que ele parte de um lugar baixo.

### ⚠️ E o padrão que isto fecha: o ganho do ajuste é INVERSO ao ponto de partida

| base | zero-shot (G1) | ajustado 400 mil | ganho |
|---|---|---|---|
| SciBERT, 110 M | 0,2537 | 0,4746 | **+0,221** |
| MiniLM-L6, 23 M | 0,4761 | 0,5246 | +0,049 |

Quem começa pior ganha mais e **ainda termina abaixo**. A leitura mecânica é que o
ajuste ensina sobretudo *"seja um encoder de recuperação"* — coisa que o GTE já
sabe. Se for isso, o ganho dele com os nossos pares pode ser **pequeno**, e o empate
de hoje não se converteria em vitória.

É especulação com mecanismo, não medição. E é exatamente o que o experimento
seguinte resolve.

### O experimento que decide, e por que ele é 400 mil e não 6 M

**GTE-base ajustado em 400 mil pares contra o nosso MiniLM ajustado em 400 mil.**
Uma variável — a base —, e o ponto de comparação já existe.

⚠️ Comparar GTE-base@400k contra o ΦEmb@6M seria mudar base *e* volume. E um
GTE-base@6M custa **~39 h de T4** (4,7× o custo por par, 15× os pares), o que é
inviável na cota gratuita. Então o run de 400 mil é uma **sonda** para decidir se as
39 h valem, não a resposta final.

**Custo: 2h39.** Não cabe nas ~1h30 que sobraram desta semana.

### Montado em 2026-09-11, esperando a janela (T1f)

`kaggle/t1f_base_gte.py`, registrado como `t1f` com `reusa_dados_de="t1a"`: **zero
upload**. E o reúso aqui é a PREMISSA e não economia de banda — o braço de
referência treinou nesses bytes exatos. Conferido: o publicador calculou a
assinatura `e7be008b295aab2f`, que é **a mesma do notebook do T1a publicado**.

A referência **não é retreinada**. `phiemb-minilm-t4-sorteado-melhor` já existe:
mesma T4, mesmo sorteio, mesmos 400 mil pares. A lição do T1d — "comparar contra o
número histórico teria reportado SETE VEZES o efeito real" — era sobre o PROTOCOLO
DE AVALIAÇÃO mudar entre medições, não sobre os pesos; aqui os dois checkpoints são
avaliados local, na mesma sessão, pelo mesmo `avaliar_encoders.py`. Retreinar
custaria 36 min de cota para reproduzir o que está no disco.

⚠️ **A métrica primária é nDCG@10, e ela MUDOU de significado na semana passada.**
O GTE-base perde fundo (r@200 0,645 contra 0,730), e até o T1e isso seria decisivo
— a cadeia era ΦEmb → RRF → ΦRank sobre um pool profundo, e quem perde fundo
entrega menos candidatos ao reordenador. O T1e tirou o ΦRank: a cadeia é ΦEmb →
top-10 e **nada lê o fundo hoje**. O r@200 vira diagnóstico, e só volta a decidir se
um reordenador voltar ao sistema. Declarar isso depois do resultado seria escolher
a métrica que dá a resposta desejada.

Plano B de memória pré-registrado (109 M contra 23 M do MiniLM): `--sub-lote 64
--sem-amp`, que preserva o lote LÓGICO e portanto os 127 negativos — muda fp16 para
fp32, que é numérico. Reduzir o `--lote` mudaria a dificuldade da tarefa junto com
a base.

### E o custo de serviço, que entra na decisão

O GTE-base levou **954 s** para embutir o mesmo universo contra **217 s** do nosso —
**4,4×**. Hoje isso compra um empate no top-10. Mesmo que o ajuste o coloque à
frente, a margem tem de pagar 4,4× de inferência em serviço, para sempre.

## O ΦRank SAI do sistema, pela regra pré-registrada (2026-09-10)

O T1e mediu a curva de profundidade em uma passagem: 2.000 consultas, 200
candidatos, com @50 e @100 saindo **de graça** dos mesmos escores. 3h08.

| sistema | r@1 | r@10 | teto | nDCG@10 |
|---|---|---|---|---|
| ΦEmb | 0,0655 | 0,2810 | — | 0,1585 |
| ΦEmb+ΦRank @50 | 0,0670 | 0,2930 | 0,5210 | 0,1664 |
| ΦEmb+ΦRank @100 | 0,0675 | 0,2945 | 0,6325 | 0,1676 |
| ΦEmb+ΦRank @200 | 0,0670 | 0,2950 | **0,7300** | 0,1673 |

### 1. A regra: EMPATE, e empate tira o estágio

| confronto (k=10) | placar | discordantes | p |
|---|---|---|---|
| @100 contra @200 | 19 × 20 | **39** | **1,000** |
| @50 contra @200 | 51 × 55 | 106 | 0,771 |

⚠️ **O número que importa é o 39.** Dobrar o conjunto de candidatos mudou o
desfecho de **1,95% das consultas**, e as dividiu 19/20 — cara ou coroa.

### 2. E o mecanismo é mais forte que o empate

O teto subiu de 0,6325 para 0,7300: **195 consultas a mais** passaram a ter o alvo
entre os candidatos. O recall@10 foi de 0,2945 para 0,2950 — **+1 consulta**.

**O reordenador não consegue trazer para o top-10 um alvo que está entre a posição
100 e a 200 do recuperador.** Não é "traz menos": é ~nenhum, de 195 oportunidades.

É a predição da §3.3 do rascunho, confirmada em escala: consertados os negativos, o
ΦRank passou a **concordar** com o recuperador (Spearman −0,466), e *um reordenador
que re-deriva a ordem do recuperador não tem informação nova para dar*.

### 3. A segunda leitura, independente: nenhuma profundidade vence o ΦEmb

| cadeia | k=1 | k=10 |
|---|---|---|
| @50 | p=0,857 | p=0,166 |
| @100 | p=0,791 | p=0,139 |
| @200 | p=0,859 | p=0,138 |

### ⚠️ 4. E o teste que eu pré-registrei era o INSTRUMENTO ERRADO

McNemar sobre "o alvo chegou ao top-k" mede **pertencimento**. Um reordenador que
ordenasse o top-10 perfeitamente mudaria muito o nDCG e **nada** o recall@10 — então
o critério que escrevi é cego para metade do trabalho de um reordenador.

Calculei o teste que casa com a pergunta, bootstrap pareado sobre o nDCG@10 por
consulta (20.000 reamostras):

| cadeia | Δ nDCG | IC 95% | p |
|---|---|---|---|
| @50 | +0,0079 | [−0,0017, +0,0177] | 0,112 |
| @100 | +0,0091 | [−0,0010, +0,0191] | **0,080** |
| @200 | +0,0088 | [−0,0016, +0,0192] | 0,098 |

**Também não estabelece.** O intervalo inclui zero nas três.

E a decomposição mata o argumento de vez. Das **421** consultas com o alvo no top-10
nos dois sistemas, o ΦRank **desce** o alvo em 167 e **sobe** em 141 (p=0,154) — a
direção é *contra* ele. Todo o +0,0091 vem de pertencimento (+27 líquido: traz 168,
tira 141), e **nada** de ordenar melhor, que é o que um reordenador deveria fazer.

### O veredito, e o que ele custa

A regra dizia: empate → a profundidade fica em 100, e como o T1d já mostrou que o
ΦRank não está estabelecido em @100, **o estágio SAI**. Sai.

São **cinco medições pareadas** (T1d antigo, T1d novo, T1e @50/@100/@200), duas
delas com reordenadores diferentes, e em nenhuma o estágio vence o recuperador
sozinho. Mais o bootstrap, que também não. Mais a direção negativa dentro do top-10.

**A composição do sistema passa a ser `ΦEmb → top-10`.** O `phirank-physbert-melhor`
fica em `models/` como ponto da curva do T1c — é a evidência de que pré-treino em
Física é a base certa para um cross-encoder —, mas não está na cadeia.

⚠️ **Onde ficou o ΦRank retreinado do T1d** (corrigido em 2026-09-17): `phirank-denso` e
`phirank-denso-melhor` (2,1 GB) só existiam no scratchpad temporário da sessão, no SSD —
fora da regra "tudo no HD" e a um `Temp` limpo de sumir. Movidos para `models/` com
conferência por hash; os logs e JSON de saída do T1d e do T1e, para
`data/processed/t1d_saida` e `t1e_saida`. O que sobrou no scratchpad era cópia conferida
de `models/` e snapshots de código de commits que o git tem, e foi apagado (4,4 GB → 2 MB).

⚠️ **Nota de reprodutibilidade:** o @100 do T1e deu **141 × 168** em k=10, idêntico
ao braço antigo do T1d medido no dia anterior, noutra sessão. A lição do T1b2 —
medir os braços na mesma sessão — é sobre **deriva de código e protocolo**, não sobre
ruído de execução: com o mesmo código e o mesmo protocolo, o número é o mesmo.

## A truncagem a 192 tokens não custa nada, e era a minha melhor aposta (2026-09-10)

Todos os cinco runs da T1a usaram `max_tokens=192`, e nunca foi variado. Medido: a
**mediana** de uma âncora é **228 tokens**, então **63,8% são truncadas** e **28,2%
de todo o texto** nunca chega ao modelo. Parecia o lever mais barato do recuperador.

A versão gratuita da pergunta — o ΦEmb **já treinado** lendo mais texto, no universo
real de 88.807 e nas mesmas 2.000 consultas, três execuções locais de 40 min:

| max_tokens | r@1 | r@10 | r@50 | r@100 | r@200 | r@1000 | custo |
|---|---|---|---|---|---|---|---|
| **192** | 0,0655 | 0,2810 | 0,5210 | 0,6325 | 0,7300 | 0,9045 | 217 s |
| 256 | 0,0680 | 0,2765 | 0,5125 | 0,6410 | 0,7280 | 0,9105 | 498 s |
| 384 | 0,0665 | 0,2795 | 0,5045 | 0,6290 | 0,7255 | 0,9090 | 625 s |

**Nada.** Os deltas ficam em ±0,005, trocam de sinal entre profundidades, e o pareado
não separa nenhum par:

| | k=10 | k=100 | k=200 |
|---|---|---|---|
| 256 contra 192 | p=0,349 | p=0,082 | p=0,728 |
| 384 contra 192 | p=0,839 | p=0,592 | p=0,431 |

E custa **2,9× mais** para embutir o mesmo universo (217 s → 625 s) — que é custo de
serviço, não só de avaliação.

O controle a 192 **reproduziu byte a byte** o `teto_do_recuperador.json` da manhã, o
que é o que autoriza ler a tabela.

### ⚠️ O que isto NÃO prova, e por que mesmo assim decide

Não prova que **treinar** a 384 não ajudaria. O modelo foi ajustado a 192: ele pode
ter aprendido a comprimir os primeiros 192 tokens e simplesmente não usar o resto, e
um treino a 384 poderia aprender a usá-lo. A evidência é contra a expectativa, não
contra a hipótese.

Mas ela **remove a razão de esperar** o ganho, e era essa expectativa que justificava
gastar cota. A previsão registrada antes de medir era: *"resumo científico é
carregado na frente — título e primeiras frases dão o tópico, e a cauda costuma ser
método e resultado"*. É o que o número diz.

**Decisão: a truncagem sai da frente da fila.** De lever mais promissor do
recuperador passou a ser o mais fraco dos não testados.

## Onde estão os 37%: é lacuna de modelo, não teto da tarefa (2026-09-10)

O T1d fechou dizendo que o trabalho seguinte é no recuperador. Antes de gastar T4,
a medição que decide *qual* trabalho: o posto verdadeiro do alvo entre os **88.807**
documentos, nas mesmas 2.000 consultas, com o BM25 como controle. Sete minutos na
RX 7600.

| faixa do posto | ΦEmb | BM25 |
|---|---|---|
| 1 | 131 (6,6%) | 120 (6,0%) |
| 2–10 | 431 (21,6%) | 337 (16,9%) |
| 11–100 | 703 (35,1%) | 451 (22,6%) |
| **101–1.000** | **544 (27,2%)** | 451 (22,6%) |
| 1.001–10.000 | 175 (8,8%) | 418 (20,9%) |
| **> 10.000** | **16 (0,8%)** | 223 (11,2%) |
| **mediana** | **43** | 161 |

### A resposta: o prêmio está perto, e é grande

Das **735 consultas** perdidas no top-100, a **mediana do posto é 396** — percentil
99,55 de 88.807. O modelo já as coloca quase no topo; elas só não passam do corte.

E o teto da tarefa é minúsculo: **10 consultas** (0,5% do total) têm o alvo além de
10.000 para os **dois** métodos. Dois recuperadores de viés oposto falhando juntos é
a evidência mais forte disponível sem julgamento humano — e ela diz que quase nada
aqui é irrecuperável.

**Os 37% são lacuna de modelo, não limite da tarefa.**

### ⚠️ A profundidade é o lever mais barato, e por uma margem absurda

| profundidade | recall |
|---|---|
| @10 | 0,2810 |
| @100 (o atual) | 0,6325 |
| **@200** | **0,7300** |
| @500 | 0,8460 |
| @1.000 | 0,9045 |

Ir de 100 para 200 candidatos sobe o teto em **+0,098**. Pela curva de volume
(+0,0196 por dobra), o mesmo ganho exigiria **cinco dobras de dado** — 32× os pares,
~294 h de T4. A profundidade custa **2× o tempo de reordenação e zero de treino**.

⚠️ Com a ressalva que o T1d impõe: profundidade só vale se houver reordenador para
explorá-la, e o T1d disse que ele não está estabelecido em @100. As duas coisas se
combinam numa pergunta só — **o reordenador ganha quando tem 200 candidatos em vez
de 100?** — e essa ainda não foi feita.

### E o BM25 sai de novo, por uma porta independente da regra do T1b2

A comparação de **orçamento igual**, que é a única honesta: "denso@100 + bm25@100"
custa até 200 candidatos, então o controle é `denso@200`.

| composição | candidatos | recall |
|---|---|---|
| denso@100 | 100 | 0,6325 |
| união(denso@100, bm25@100) | ≤200 | 0,6835 |
| **denso@200** | 200 | **0,7300** |

O denso sozinho vence por **+0,047** no mesmo orçamento, e o padrão se repete em toda
profundidade: o que o BM25 acrescenta é sempre **cerca de metade** do que os mesmos
candidatos extras do denso dariam (+0,051 contra +0,098; +0,026 contra +0,051; +0,010
contra +0,020).

Isto **não** era o que a regra do T1b2 testou — ela comparou a fusão RRF truncada em
100 contra o denso em 100. Cheguei a supor que o defeito da fusão fosse a truncagem,
e não a informação do BM25; a conta acima **refuta essa suposição**. O BM25 não tem
o que acrescentar em orçamento igual, e a decisão de tirá-lo se confirma por dois
caminhos independentes.

## O T1d fechou com DOIS negativos, e o segundo é maior (2026-09-10)

Treino de 50 min e duas avaliações de 85 min cada — **3h40**, contra as ~3h37 que a
projeção dava. Os dois reordenadores na mesma sessão, `--sem-fusao`, mesmas 2.000
consultas, universo de 88.807, teto de 0,6325.

### 1. A regra pré-registrada: EMPATE, e por regra o novo NÃO substitui

| | antigo × novo | p |
|---|---|---|
| top-1 | 48 × 41 | **0,525** |
| top-10 | 92 × 82 | **0,495** |

Nem sombra na direção da hipótese: o **antigo** está nominalmente à frente nos dois
k, e no nDCG@10 (**0,1676** contra 0,1632). A hipótese de que treinar o ΦRank na
distribuição que ele vê recuperaria o ganho perdido **não se sustenta**.

E o diagnóstico interno é coerente: no próprio grupo de treino o novo é
*ligeiramente melhor* — acerto@1 **0,508** contra 0,498, ambos ±0,045. Ele aprendeu
o que devia aprender e isso não chegou à cadeia. É o teto de novo.

### 2. ⚠️ A leitura independente, que vale mais: a reordenação não paga o custo

O critério estava escrito antes: *"se NENHUMA das duas cadeias vencer o ΦEmb sozinho
em k=10, o estágio de reordenação não paga o próprio custo com este recuperador"*.

| braço | ΦEmb × ΦEmb+ΦRank (k=10) | p |
|---|---|---|
| novo | 157 × 174 | 0,379 |
| antigo | 141 × 168 | **0,139** |

**Nenhuma vence.** Pelo critério pré-registrado, o estágio de reordenação — que
custa 85 min de T4 por avaliação e 109 M de parâmetros em serviço — **não está
estabelecido** contra simplesmente entregar o top-10 do recuperador.

### O que isso NÃO diz, e a conta que resolve

Não diz que o efeito é zero. O nDCG@10 sobe **+0,0091** (0,1585 → 0,1676) e o
pareado é nominalmente favorável (168 contra 141). O que se pode afirmar é
**"não estabelecido com 2.000 consultas"**, não "não existe".

E dá para dizer quanto custaria estabelecer. Com 309 discordantes em 2.000 consultas
e 54,4% deles a favor da cadeia, 80% de poder a α=0,05 exige **1.026 discordantes**
— cerca de **6.640 consultas**, ou **4,7 h de T4 por braço**.

Essa é a decisão que sobra: 4,7 h para estabelecer (ou refutar) um ganho de 0,0091
num estágio que custa 109 M de parâmetros em serviço. **A conta não fecha a favor de
medir**; fecha a favor de gastar as mesmas horas no recuperador, onde 37% das
consultas ainda não recebem o alvo no top-100.

## O BM25 saiu da composição pela regra pré-registrada (2026-09-08)

A pergunta do run, escrita na célula **antes** de rodar: o reordenador vai melhor
sobre o top-100 da fusão RRF ou sobre o top-100 do ΦEmb sozinho? E a regra:

> se `ΦEmb+ΦRank` VENCER `ΦEmb+BM25+ΦRank` no pareado, o BM25 sai da composição.
> Se EMPATAR, ele sai também — não paga o próprio custo nem os 0,026 de teto que
> cobra. Só fica se vencer.

As duas cadeias na MESMA execução, mesmas 2.000 consultas, mesmo reordenador em
memória, universo de 88.807:

| sistema | r@1 | r@10 | r@100 | nDCG@10 |
|---|---|---|---|---|
| BM25 | 0,060 | 0,229 | 0,454 | 0,1340 |
| ΦEmb | 0,066 | 0,281 | **0,632** | 0,1585 |
| ΦEmb+BM25 (RRF) | 0,072 | 0,282 | 0,607 | 0,1643 |
| ΦEmb+BM25+ΦRank | 0,068 | 0,297 | 0,607 | **0,1688** |
| **ΦEmb+ΦRank (sem fusão)** | 0,068 | 0,294 | **0,632** | 0,1676 |

**A cadeia com fusão fica 0,0012 de nDCG à frente — e isso não é vencer.** No
top-10 ela acerta 594 das 2.000 contra 589: um líquido de **5 consultas**.

### ⚠️ O pareado da regra NÃO foi calculado pela rodada

Os oito pareados do artefato têm a **fusão** como referência, porque era a pergunta
original do T1b ("o reranker acrescenta algo à fusão?"). O confronto que a regra
nomeia — cadeia contra cadeia — não estava lá. Duas comparações contra um terceiro
sistema não são a comparação entre elas.

Deu para decidir por aritmética, e é uma aritmética fechada: o McNemar exato só olha
os discordantes, e para um líquido de 5 o menor `p` possível é o caso extremo 5 a 0,
que dá **0,0625**. Qualquer outra estrutura de discordantes dá mais. Logo a fusão
**não podia vencer sob nenhuma estrutura** — a regra resolvia sem o número.

Mas isso foi sorte do tamanho do efeito, não desenho. O `avaliar_t1b.py` agora
calcula `confronto_das_cadeias` diretamente, e um teste guarda tanto a existência do
confronto quanto o argumento aritmético em forma executável.

### O que sai disto, concretamente

1. **A composição do sistema é `ΦEmb → ΦRank`.** O BM25 sai. Ele não estava em
   nenhum caminho de serviço — só no avaliador e no minerador —, então a mudança é
   de projeto e de default, não de deploy.
2. **O minerador de negativos mudou de default junto** — e isto é o ponto que
   importa. Todo o argumento do `minerar_do_recuperador.py` é *treinar na
   distribuição do teste*; a distribuição do teste acabou de mudar. Continuar
   minerando da fusão seria repetir o defeito de 2026-08-24 com outra roupa, e é a
   causa mecânica provável de o ganho do ΦRank ter encolhido. `--com-fusao`
   reproduz os negativos antigos e existe só para isso.
3. **O teto subiu 0,026** sem custo nenhum: 0,6065 → **0,6325**. Ainda assim 37%
   das consultas não recebem o alvo no top-100, e nenhuma melhora de reordenação
   alcança essas.

Custo do run: **10.938 s** (3h02) — 16,6 s de BM25, 177 s de embutir o universo,
**10.744 s de reordenar** (98%), agora com duas passagens em vez de uma.

### E os negativos novos já estão minerados — com 23% mais grupos

Rodou local, na RX 7600 por DirectML, em **7 minutos** (444–489 sequências/s). O
grupo agora vem do top-50 do ΦEmb, que é a composição decidida:

| | RRF, 2026-08-24 | **ΦEmb, 2026-09-08** |
|---|---|---|
| recall@50 (âncoras que produzem grupo) | 0,476 | **0,546** |
| grupos de 30.000 âncoras | 14.289 | **16.391** |
| negativos por grupo | — | 47,96 |
| posição média do alvo no candidato | — | 12,48 (p50 7, p90 35) |

**+14,7% de grupos de treino, de graça.** Um reranker só age quando o alvo está no
conjunto de candidatos, então a melhora do recuperador aparece duas vezes: mais
grupos utilizáveis *e* na distribuição que o modelo vai ver na avaliação.

⚠️ O 0,476 de agosto veio do `registros: 14289` do manifesto por arquivo daquela
rodada. Eu havia escrito "~13.290", estimando de 0,443 × 30.000 — e o 0,443 da
docstring do minerador é de outra medição, não daquela execução. O número estava
no disco e eu derivei em vez de ler.

### E a co-citação passou a remover MAIS, não menos

O `filtrar_cocitacao.py` sobre os negativos densos remove **12,51%** (98.331 de
786.063, sobrando 41,96 por grupo). Sobre os da fusão, em agosto, removia **9,1%**.

Faz sentido e é a favor do filtro: um recuperador melhor traz ao top-50 mais
documentos topicamente próximos, e proximidade tópica é justamente o que faz dois
papers serem citados juntos. **O filtro importa mais agora, não menos** — e sem
ele o ΦRank aprenderia a afastar o que a literatura agrupa, que foi o defeito
medido em 2026-08-18.

⚠️ **Duas correções no minerador saíram desta rodada.** Ele gravava o resumo num
nome fixo (`_do_recuperador.json`) e a primeira execução **sobrescreveu em
silêncio o resumo de 2026-08-24** — o diretório não é versionado, então aquele
número só sobreviveu porque estava citado na docstring do próprio script. O resumo
agora leva o nome do parquet, e os rótulos `posicao_do_alvo_no_rrf` e o `por_que`
deixaram de afirmar "RRF" quando a composição é o denso.

⚠️ **E a mineração não é reprodutível bit a bit.** Duas execuções com a mesma
semente deram 16.362 e 16.391 grupos: a soma em float na GPU não é associativa,
documentos de cosseno quase igual trocam de lugar, e perto da posição 50 isso
decide se o alvo entra no grupo. 0,18%. Inofensivo para negativos (são entrada de
treino), mas **o hash do parquet não bate entre execuções** e nenhum número deste
script serve de medida.

Falta passar por `filtrar_cocitacao.py` antes de treinar: co-citados com o
positivo continuam entrando como negativo.

## O exportador do ΦEnc, e o defeito que ele pegou em 2 minutos (2026-09-08)

O bloqueio era real: o `laco.py` grava `torch.save({"modelo": state_dict, ...})`, e
`AutoModel.from_pretrained` precisa de um `config.json` ao lado dos pesos. O
`scripts/exportar_phienc.py` fecha isso, com quatro recusas — configuração vinda do
run e nunca de um nome, tokenizer conferido contra o `vocab` da configuração,
`strict=True` no load, e run inacabado ou com spike exigindo `--mesmo-assim`.

### ⚠️ O avaliador de recuperação do §11.2 NÃO era código novo

`scripts/avaliar_encoders.py` já carrega um diretório com `AutoModel`, faz média
mascarada e roda o protocolo do G1 com teto e McNemar. Escrever um segundo daria
duas réguas com o mesmo nome. O que faltava era só o exportador — e o §11.2 passa
a ser `avaliar_encoders.py --modelo "variante A=models/phienc-variante-A"`.

### E a medida discrimina MLM puro, sem estágio contrastivo

A dúvida era se seis encoders sem treino contrastivo cairiam todos no ruído. Os
números que já estavam no `g1_resultado.json` respondem: **SciBERT 0,2537 e
PhysBERT 0,3507** — MLM puro, média mascarada, zero contrastivo, **0,097 de
separação** entre encoders que diferem no domínio do pré-treino. É a comparação
análoga à do §11.2, e tem faixa de sobra. Nenhum estágio de adaptação é necessário,
o que poupa ~6 h de T4 no bake-off.

## A sonda de estrutura tensorial: especificada, e calibrada antes de servir (2026-09-08)

O §11.2 nomeia "uma sonda de estrutura tensorial" e **não a especifica**. A
especificação está em `src/phifm/eval/sonda_tensorial.py`, desenhada para testar o
que a **§8** afirma ser "a decisão mais consequente e menos visível" do documento —
que `^{` e `_{` precisam ser pré-tokens atômicos.

Cada item é um trio, sobre o mesmo carregador de texto:

| | expressão | o que muda |
|---|---|---|
| base | `T^{\mu\nu}` | — |
| estrutural | `T_{\mu\nu}` | mesmos símbolos, estrutura diferente |
| renomeado | `T^{\alpha\beta}` | estrutura igual, símbolos diferentes |

O item passa quando `sim(base, renomeado) > sim(base, estrutural)`: **separar**
objetos diferentes E **identificar** renomeação de índice. Medir um lado só é fácil
de satisfazer pelo motivo errado — quem colapsa tudo passa na invariância, quem
decora string passa na separação. 4 famílias × 6 tensores × 3 carregadores = 72 itens.

### ⚠️ A superfície reprova a sonda inteira: 0 de 72

`T^{\mu\nu}` → `T_{\mu\nu}` é **um caractere**; o renomeado muda dois símbolos.
Por semelhança de string o estrutural é o mais parecido — o oposto do que o item
pede. Semelhança de trigramas de caractere acerta **zero**, com margem negativa nas
quatro famílias. Isso dá uma escala que a maioria das sondas não tem: 0,0 é
superfície, **0,5 é moeda**, acima de 0,5 é estrutura — e o acaso fica *entre* os
dois regimes, então o sinal já diz de que lado o modelo está.

### E nenhum encoder existente chega a 0,5

| modelo | taxa | margem |
|---|---|---|
| piso (só superfície) | 0,0000 | −0,0784 |
| **ModernBERT-base** (MLM) | **0,2222** | −0,0017 |
| SciBERT (MLM puro) | 0,2083 | −0,0068 |
| PhysBERT (MLM, Física) | 0,0278 | −0,0271 |
| MiniLM-L6 (**contrastivo**) | 0,0000 | −0,1794 |

**A sonda discrimina** — 0,00 a 0,22 entre quatro encoders, e por família até 0,50
de faixa. Mas **todos estão do lado da superfície**, então o que ela mede no regime
de hoje é *quanto o modelo resiste ao empurrão da string* — que é exatamente a
pergunta da §8.

E o padrão tem mecanismo: o **único modelo treinado contrastivamente é o mais preso
à superfície de todos**, enquanto os de MLM puro são os menos presos. Treino
contrastivo de sentença empurra para semelhança de forma; MLM não.

### ⚠️ E um critério meu que estava errado, registrado no código

Duas famílias (`contracao`, `operador_contra_campo`) deram 0,0000 nos quatro
modelos, e as outras duas variaram até 0,50. Escrevi um `familia_tem_faixa()` com
critério estrutural para explicar isso — e ele **reprovava a `posicao_do_indice`,
que é justamente a que discrimina melhor**.

O predetor certo é a **margem de superfície da família**, computável das strings sem
modelo, e a ordem é exata: −0,039 e −0,046 discriminam; −0,078 e −0,152 ficam presas
no zero. Mas um limiar ajustado a quatro pontos seria escolher família pelo
resultado com cara de critério. Então **nada é cortado**: a margem sai ao lado de
cada taxa, e quem lê vê qual família estava presa no piso.

### O teste de ponta a ponta pegou um `TypeError` que teria custado 44 h

Um ΦEnc de brinquedo (2 camadas, vocab 512) atravessando laço → exportador →
avaliador levou 2,5 min e falhou: o `PreTrainedTokenizerFast` embrulhado declarava
`token_type_ids` por default e `ModernBertModel.forward()` **não aceita** esse
argumento. O artefato passava em toda conferência de pesos e morria na primeira
linha de quem fosse usá-lo.

Corrigido no `model_input_names`, e a exportação agora confere também
`modelo(**tokenizer(texto))` — uma terceira conferência, porque pesos idênticos e
logits idênticos não dizem nada sobre a compatibilidade entre os dois artefatos.

## O recuperador melhorou 0,098 e a cadeia melhorou 0,0003 (2026-09-08)

Os dois recuperadores medidos na MESMA sessão, mesmo commit, mesmas 2.000
consultas, universo de 88.807. O BM25 sai **idêntico** nos dois braços
(nDCG@10 0,1340, recall@100 0,4540) — é o controle que prova que o protocolo não
mudou entre eles.

| sistema | recall@100 | nDCG@10 | | recall@100 | nDCG@10 |
|---|---|---|---|---|---|
| | **recuperador NOVO** | | | **ANTIGO** | |
| BM25 | 0,4540 | 0,1340 | | 0,4540 | 0,1340 |
| ΦEmb sozinho | **0,6325** | 0,1585 | | 0,5160 | 0,1323 |
| ΦEmb+BM25 (RRF) | 0,6065 | 0,1643 | | 0,5380 | 0,1594 |
| **+ ΦRank** | 0,6065 | **0,1688** | | 0,5380 | **0,1685** |

**O recuperador sozinho ganhou muito** — nDCG@10 +0,026, recall@100 **+0,117**. **A
cadeia inteira ganhou +0,0003.** Praticamente nada.

### ⚠️ A fusão RRF parou de somar, e agora custa

No braço novo o **recall@100 da fusão (0,6065) é MENOR que o do ΦEmb sozinho
(0,6325)**. Misturar o BM25 — cujo recall@100 é 0,4540 — desloca candidatos bons
do top-100 e **derruba o teto do reranker em 0,026**.

E o pareado confirma a virada:

| RRF contra o ΦEmb sozinho | top-1 | top-10 |
|---|---|---|
| com o recuperador ANTIGO | RRF vence, **p=0,0017** | RRF vence, **p=1,5e-08** |
| com o recuperador NOVO | empate, p=0,203 | empate, **p=0,949** |

A fusão era um ganho grande quando o ΦEmb era pior que o BM25 em parte do espectro.
Com o ΦEmb novo ela **não acrescenta nada** e cobra teto. Isto é o achado mais
acionável do dia.

### O ΦRank encolheu, como a hipótese pré-registrada previa

| | ganho marginal sobre a fusão | pareado no top-10 |
|---|---|---|
| recuperador ANTIGO | +0,0091 | vence, **p=0,0081** |
| recuperador NOVO | +0,0045 | empate, **p=0,086** |

Exatamente o previsto na célula, escrito **antes** do número: o `recall@100` do
recuperador é o teto do reranker, e um recuperador melhor deixa menos para
reordenar. **O critério pré-registrado para decidir CONTRA o ΦRank era a cadeia
completa ficar abaixo da fusão** — e ela não ficou (0,1688 > 0,1643). Ele fica, com
a evidência enfraquecida.

E há uma causa mecânica provável: o ΦRank instalado foi treinado com negativos
difíceis **minerados pelo recuperador antigo** (`minerar_do_recuperador.py`). A
distribuição de treino dele não é mais a distribuição que ele vê. Retreiná-lo com
negativos do recuperador novo é o experimento seguinte, e é barato.

### ⚠️ Os dois braços salvaram a conclusão de um erro de 7×

O número histórico é **0,1666**. O recuperador ANTIGO, medido nesta sessão, dá
**0,1685**. Se eu tivesse comparado 0,1688 contra o 0,1666 de agosto, teria
reportado **+0,0022** da troca do recuperador — sete vezes o efeito real de
**+0,0003**. A diferença era deriva de código e protocolo entre agosto e hoje.

Era a decisão de desenho central do T1b2, escrita antes de rodar, e ela pagou.

### E duas estimativas minhas erradas, na direção oposta

Estimei ~50 min para os dois braços. No meio do run, lendo o log, "corrigi" para
2h52 por braço. **O real foi 76 min por braço** — 18 s de BM25, 172 s de embutir o
universo, 73 min de reordenar (96% do custo).

A segunda estimativa errou porque eu li o `5309.0s` do log do Kaggle como tempo
de setup do braço 1, quando é **tempo cumulativo do notebook**: naquele instante o
braço 1 já havia terminado e o que carregava pesos era o braço 2. Corrigir sobre um
carimbo mal lido é pior que não corrigir.

Custo real gravado em `t1b2_resultado.json`; o `avaliar_t1b.py` agora grava
`custo_segundos` sozinho.

## 6 M de pares: supera o GTE-large nas quatro métricas (2026-09-08)

A curva de volume completa, uma variável por vez, protocolo de teto **1,0000** e
2.000 candidatos:

| run | documentos citados | nDCG@10 | margem vs GTE-large |
|---|---|---|---|
| 400 mil `head` | 17.844 | 0,5265 | −0,0523 |
| 400 mil sorteado | 191.198 | 0,5462 | −0,0326 |
| 1,5 M sorteado | 390.856 | 0,5780 | −0,0008 |
| 3 M sorteado | 518.635 | 0,6026 | +0,0238 |
| **6 M sorteado** | **650.162** | **0,6223** | **+0,0435** |
| GTE-large (335M) | — | 0,5788 | — |

### Agora as quatro métricas, e a ressalva de uma delas

| | ΦEmb 6M (23M) | GTE-large (335M) | |
|---|---|---|---|
| nDCG@10 | **0,6223** | 0,5788 | **+0,044** |
| recall@10 | **0,8305** | 0,7640 | **+0,067** |
| MRR | **0,5636** | 0,5293 | **+0,034** |
| recall@1 | **0,4315** | 0,4140 | +0,018 — ⚠️ pareado **p=0,065** |

O recall@1 virou a nosso favor em número, mas o **pareado não estabelece**
(188×153 discordantes, p=0,0654). O honesto: **superamos em nDCG@10, recall@10 e
MRR; em recall@1 lideramos sem significância**. Contra o run de 3 M, o de 6 M
vence com p=0,0012.

### Primeiro sinal de virada da curva

⚠️ **A estatística que estava aqui era a errada, e a conclusão sobreviveu à
troca.** A versão anterior comparava a *fração do treino* em que o pico caiu — 93,4%
no run de 6 M contra 99,8% no de 3 M — e concluía "é a primeira vez que a curva não
termina subindo". **É falso:** o run de 400 mil teve o pico a **89,6%**, ainda mais
cedo. A fração não mede saturação; mede onde a grade de avaliação (a cada 200 passos)
calha de pegar o máximo.

A estatística certa é **quanto a curva caiu depois do pico, e por quantos pontos**:

| run | passos | pico | pontos APÓS o pico | queda até o fim |
|---|---|---|---|---|
| 400 mil | 3.125 | 0,6147 | 1 | 0,0002 (0,03%) |
| 1,5 M | 11.718 | 0,6567 | 1 | 0,0010 (0,15%) |
| 3 M | 23.437 | 0,6804 | 0 | 0,0000 |
| **6 M** | 46.875 | **0,7022** | **15** | **0,0071 (1,01%)** |

Nesse recorte o sinal é muito mais forte do que a fração sugeria: o run de 6 M passou
**~3.000 passos e 15 avaliações consecutivas sem bater o próprio pico**, com queda de
1%. Os outros três nunca passaram de **um** ponto de avaliação abaixo do máximo, com
queda indistinguível de ruído.

Continua não sendo platô de dado provado — é o comportamento de **um** run. Mas agora
a evidência é a que a afirmação precisa, e não uma coincidência de grade.

Ganhos por dobra, no protocolo do portão: **+0,020 / +0,032 / +0,025 / +0,020**.
Ainda não decrescem monotonicamente, e o dado restante é pouco: 6 M de 6.564.111
pares, 650.162 de 667.304 documentos. **O próximo ganho não vem de mais pares
destes** — vem de outra fonte de pares, de outra base, ou de mais parâmetros.

## ⚠️ O recuperador do sistema mudou, e a cadeia está por remedir (2026-09-08)

`phifm.core.modelos.RECUPERADOR` aponta para `models/phiemb-do-sistema` (o run de
6 M). O anterior, `phiemb-minilm-melhor`, dava **0,5246**: a troca é **+0,098**.

**Instalado em caminho novo, não sobre o antigo.** O `phiemb-minilm-melhor`
continua em `models/` porque é um ponto da curva em `avaliar_encoders.py` —
sobrescrevê-lo apagaria a evidência de que 400 mil pares sobre MiniLM dão 0,5246.

✅ **A referência do T1b/T1c foi remedida** (ver a seção do T1b2 acima). O nDCG
**0,1666** de agosto era da fusão RRF sobre o recuperador ANTIGO; com o novo a
cadeia dá **0,1688**, e a razão para esperar menos ganho do ΦRank se confirmou —
o `recall@100` do recuperador é o teto do reranker, e um recuperador melhor deixa
menos para reordenar.

Custo medido: a avaliação da cadeia embute os **88.807** documentos do universo e
reordena 2.000×100 pares com um cross-encoder de 109M. Em CPU local isso é da
ordem de horas; o caminho é o mesmo do T1c — a T4 gratuita.

## O G1.2 passou — 3 M de pares sorteados superam o GTE-large (2026-09-07)

Quatro runs, uma variável por vez, todos no protocolo de teto **1,0000** e 2.000
candidatos:

| run | documentos citados | nDCG@10 | margem vs GTE-large |
|---|---|---|---|
| 400 mil `head` | 17.844 | 0,5265 | −0,0523 |
| 400 mil sorteado | 191.198 | 0,5462 | −0,0326 |
| 1,5 M sorteado | 390.856 | 0,5780 | −0,0008 |
| **3 M sorteado** | **518.635** | **0,6026** | **+0,0238** |
| GTE-large (335M) | — | 0,5788 | — |

### ⚠️ G1.2: PASSOU — e por que este "+0,024" não é o "+0,003" de agosto

| | ΦEmb 3M (23M) | GTE-large (335M) | |
|---|---|---|---|
| nDCG@10 | **0,6026** | 0,5788 | **+0,024 nós** |
| recall@10 | **0,8130** | 0,7640 | **+0,049 nós** |
| MRR | **0,5439** | 0,5293 | **+0,015 nós** |
| recall@1 | 0,4090 | 0,4140 | −0,005 — **empate** (pareado 170×180, p=0,63) |

Em agosto o G1.2 "passou" por **+0,003** num protocolo cujo teto era **0,7562**, com
62% dos itens carregando desempate arbitrário. Três diferenças fazem esta afirmação
ser de outra natureza:

1. o teto do protocolo é **1,0000**, medido e gravado no artefato;
2. a margem é **oito vezes** maior, e vem acompanhada de vitória em recall@10 e MRR;
3. o pareado em recall@1 é reportado, e diz **empate** — não uma vitória que não
   existe.

O honesto é: **um modelo de 23M supera um genérico de 335M em recuperação de
Física, exceto em recall@1, onde empata.** A cláusula de tamanho fecha com folga
(1/14,8 contra o 1/10 exigido).

### O que custou o `head`, medido

**0,076 de nDCG@10** entre o pior e o melhor run — e os dois usaram a mesma base,
o mesmo lote, o mesmo código. Decompondo:

    head -> sorteio, a 400 mil pares          +0,020
    400 mil -> 1,5 M sorteados                +0,032
    1,5 M -> 3 M sorteados                    +0,025

O primeiro termo era **de graça**: mesmo custo de GPU. Os outros dois foram
comprados com tempo de T4 que a cota já dava.

### A curva ainda não platôou, no terceiro run seguido

| run | passos | pico | fração do treino |
|---|---|---|---|
| 400 mil | 3.125 | 0,6147 | 89,6% |
| 1,5 M | 11.718 | 0,6567 | 97,3% |
| 3 M | 23.437 | **0,6804** | **99,8%** |

(avaliação interna de 1.000 candidatos.) O pico do run de 3 M está no penúltimo
ponto medido. O corpus tem **6.564.111** pares e **667.304** documentos citados:
usamos 3 M e 518.635. Ainda há **2,2×** de pares disponíveis, e um run do corpus
inteiro levaria ~9,3 h — no limite de uma sessão do Kaggle.

Curvas versionadas em `data/processed/avaliacao/t1a_curvas_de_treino.json`.

### A decisão que isto abre, e que não é minha

O recuperador do sistema é o `phiemb-minilm-melhor` (**0,5246**). O run de 3 M dá
**0,6026** — **+0,078**. Trocar melhoraria toda a cadeia híbrida, e **invalidaria a
referência do T1b/T1c**: o nDCG 0,1666 do ΦRank foi medido com o recuperador antigo,
e trocar os dois ao mesmo tempo mediria duas coisas. É por isso que o registro do
T1C fixa o antigo de propósito.

## 1,5 M de pares sorteados empatam com o GTE-large (2026-09-07)

Três runs, uma variável cada, no protocolo de teto 1,0 e 2.000 candidatos:

| run | documentos citados | nDCG@10 | margem vs GTE-large |
|---|---|---|---|
| 400 mil `head` | 17.844 | 0,5265 | −0,0523 |
| 400 mil sorteado | 191.198 | 0,5462 | −0,0326 |
| **1,5 M sorteado** | **390.856** | **0,5780** | **−0,0008** |
| GTE-large (335M) | — | 0,5788 | — |

**O `head` custava 0,052 de nDCG@10. Metade disso era amostragem, metade era volume.**

### O que é empate e o que não é

| | ΦEmb 1,5M (23M) | GTE-large (335M) | |
|---|---|---|---|
| nDCG@10 | **0,5780** | 0,5788 | −0,0008 — empate |
| recall@10 | **0,7850** | 0,7640 | **nós** |
| recall@1 | 0,3890 | **0,4140** | eles, pareado p=0,0083 |
| MRR | 0,5216 | **0,5293** | eles |

O modelo **acha o documento certo no top-10 mais vezes** que um genérico 14,8×
maior, e **o põe em primeiro menos vezes**. Isso não é uma vitória nem uma derrota
— é um perfil diferente, e dizer "empatamos" sem essa tabela esconderia metade.

**G1.2 continua NÃO PASSOU**, e é o correto: o critério pede *superar*, e −0,0008
não supera. Mas a ressalva que o ESTADO carregava desde agosto — "o defensável é
paridade a 1/15 do tamanho, não vitória" — passa a ser **verdade medida** em vez de
artefato de um protocolo com teto 0,7562.

⚠️ E vale lembrar como chegamos aqui: em agosto o G1.2 "passou" por +0,003 num
protocolo quebrado. Agora estamos a −0,0008 num protocolo de teto 1,0. Números
parecidos, significados opostos — a diferença é que este vem com o teto medido e o
pareado reportado.

### A curva ainda não platôou

    passo       0    1600    3200    4800    6400    8800   11400
    nDCG@10  0,5515  0,6073  0,6209  0,6292  0,6392  0,6515  0,6567

(na avaliação interna de 1.000 candidatos.) O pico está no passo **11.400 de
11.718** — 97% do caminho. 196,2 pares/s, 2h08 de T4 gratuita.

O corpus tem **6.564.111** pares e **667.304** documentos citados distintos: ainda
há 4,4× mais dado disponível. Um run de 3 M levaria ~4,3 h e um do corpus inteiro
~9,3 h — os dois cabem na cota de 30 h/semana, o segundo no limite de uma sessão.
É o caminho para superar em vez de empatar, e ele está medido, não suposto.

## O retreino da T1a com pares sorteados: +0,020 de graça (2026-09-07)

A ablação mais limpa do projeto até aqui — mesma base, mesmos 400.000 pares, mesmo
lote 128, mesmos 3.125 passos, mesma semente. **A única variável é a amostragem.**

| | documentos citados distintos | nDCG@10 | recall@1 |
|---|---|---|---|
| ΦEmb-T4 (`head`) | 17.844 | 0,5265 | 0,3560 |
| ΦEmb-T4 (sorteado) | **191.198** | **0,5462** | **0,3725** |
| | 10,7× | **+0,0197** | +0,0165 |

Pareado em recall@1 entre os dois: **104 a 71, p=0,0153**. O ganho é real, não ruído.
E custou **zero**: 3.125 passos a 211,8 pares/s, 36 min de T4 gratuita — o mesmo
que o run original.

O modelo novo é o melhor dos nossos por nDCG@10 (0,5462 contra 0,5442 do
ΦEmb/MiniLM 1,5M), mas os dois **empatam em recall@1** (163 discordantes,
p=0,4336). A troca de liderança vale na métrica do portão, não nas duas.

### O que ele NÃO resolve

O G1.2 continua vermelho. A distância até o GTE-large sai de −0,0346 para
**−0,0326**: fechou 0,002 de 0,035. O ganho de +0,020 foi sobre a versão `head` do
MESMO run, e o campeão anterior já era o de 1,5 M de pares — então a diversidade
melhorou o modelo sem mover o portão.

Contra o GTE-large o pareado segue decisivo: **132 a 215, p=0,0000**.

### E a curva não platôou

    passo      0    200    800   1600   2200   2800   3000
    nDCG@10 0,5515 0,5837 0,5930 0,6064 0,6146 0,6147 0,6146

Subindo até o fim, com o pico no passo 2.800 de 3.125. Isso fecha a suspeita
levantada ontem: o "platô medido" que interrompeu o run de 1,5 M em 38% era
artefato do prefixo — 256 mil pares novos tirados de 67 mil documentos se parecem
com platô de dados porque **eram** exaustão de documentos, não de dados.

**O experimento seguinte está definido:** 1,5 M de pares sorteados dão **390.966**
documentos distintos contra os 67.232 do prefixo. A 211,8 pares/s são ~2 h de T4 —
cabe numa sessão de 9 h e na cota de 30 h/semana. É o candidato real a fechar os
0,033.

## O G1.2 passava por +0,003 e, medido direito, perde por −0,035 (2026-09-06)

Remedição no pool corrigido, 2.000 candidatos, **teto do protocolo 1,0000**:

| modelo | params | nDCG@10 | recall@1 | recall@10 | MRR |
|---|---|---|---|---|---|
| GTE-large (genérico) | 335M | **0,5788** | 0,4140 | 0,7640 | 0,5293 |
| **ΦEmb/MiniLM 1,5M** (nosso) | 23M | **0,5442** | 0,3670 | 0,7425 | 0,4917 |
| ΦEmb/MiniLM+GC (nosso) | 23M | 0,5272 | 0,3620 | 0,7145 | 0,4790 |
| ΦEmb-T4 (nosso, era o campeão) | 23M | 0,5265 | 0,3560 | 0,7185 | 0,4773 |
| ΦEmb/MiniLM (nosso) | 23M | 0,5246 | 0,3480 | 0,7195 | 0,4738 |
| MiniLM-L6 (genérico) | 23M | 0,4761 | 0,3135 | 0,6640 | 0,4279 |
| ΦEmb/SciBERT (nosso) | 110M | 0,4746 | 0,3070 | 0,6705 | 0,4263 |
| PhysBERT (alvo do G1.1) | 109M | 0,3507 | 0,2220 | 0,4910 | 0,3170 |
| SciBERT (base do ΦEmb) | 110M | 0,2537 | 0,1490 | 0,3825 | 0,2275 |

### O que mudou de veredito

| | protocolo quebrado (teto 0,7562) | pool corrigido (teto 1,0) |
|---|---|---|
| GTE-large | 0,4628 | 0,5788 |
| nosso melhor | 0,4657 | 0,5442 |
| margem | **+0,003 a nosso favor** | **−0,035 contra** |

**G1.1: PASSOU** — +0,193 de nDCG@10 sobre o PhysBERT, contra um limiar de +0,05,
e o pareado em recall@1 dá p=0,0000. Passa com mais folga que antes.

**G1.2: NÃO PASSOU.** A vitória de +0,003 era artefato: com 62% dos itens carregando
desempate arbitrário, uma margem de três milésimos não significava nada. Medido num
pool de teto 1,0 a diferença é **doze vezes maior e no sentido oposto**.

O honesto agora é: **o ΦEmb bate o PhysBERT com folga e não bate o melhor embedder
geral**, a 1/14,8 dos parâmetros dele. Isso é um resultado defensável — só não é o
que o G1.2 pede.

### Duas coisas que a remedição também mostrou

**O campeão mudou.** O `PhiEmb-T4` (0,5265) deixou de ser o melhor dos nossos; o
**ΦEmb/MiniLM 1,5M** (0,5442) é. E ele é justamente o run que foi **interrompido em
38% por "platô medido"** — o que reforça a suspeita de que o platô era artefato do
prefixo: os 256 mil pares extras vinham de 67 mil documentos, e mais dados ainda
estavam ajudando.

**O ΦEmb/SciBERT de 110M (0,4746) empata com o MiniLM-L6 genérico de 23M (0,4761).**
Um modelo nosso, com quase 5× os parâmetros, não supera o genérico pequeno.

## ⚠️ O Portão G1 media contra um teto de 0,7562, e o treino via um prefixo (2026-09-06)

Auditoria da armadilha do `head()` depois da sexta ocorrência. Os conjuntos de
avaliação da T1b e da T1c estão limpos (`val.sample(n=..., seed=...)`), a divisão
treino/validação de `pairs.py` está limpa (embaralha por âncora e confere
vazamento), e o `classifier.py` embaralha antes de cortar. **O G1 não estava.**

### O protocolo tinha teto, e ninguém o havia medido

O G1 avalia recuperação **dentro do lote**: `sim = ancoras @ positivos.T`, e a
resposta certa da linha *i* é a **coluna** *i*. Isso só é tarefa bem posta se cada
coluna for distinta. Duas coisas quebravam isso:

1. **`amostra = val.head(n)`.** A ordem de `pares_validacao.parquet` não é neutra —
   a mediana do comprimento da âncora cai de ~1.180 para ~870 do início ao fim, e o
   primeiro bloco de 2.000 fica no **percentil 94**. Pior: em `head(2000)` havia só
   **1.147 textos positivos distintos**, com **62% das linhas** num positivo
   repetido e um deles aparecendo **28 vezes**. Textos byte-idênticos dão cosseno
   idêntico e o desempate do `argsort` é arbitrário: a diagonal cai num posto
   qualquer entre as 28.
2. **Âncoras repetidas.** Linhas com a mesma consulta compartilham **um** ranking,
   então no máximo uma delas pode ter posto 1.

Teto de um modelo **perfeito**, medido:

| pool | recall@1 | nDCG@10 |
|---|---|---|
| `head(2000)` — o que o G1 usou | **0,5235** | **0,7562** |
| `sample(2000)` | 0,9364 | 0,9761 |
| sorteio + desduplicação | **1,0000** | **1,0000** |

O G1 reportou recall@1 **0,2620** contra um teto de **0,5235**. Metade do que
parecia limitação do modelo era o protocolo.

O empate era **justo** entre modelos — todos sofriam igual —, e é por isso que a
tabela parecia válida. O que ele destruía era a **margem**: o G1.2 se decidiu em
**+0,003** de nDCG@10, e ruído arbitrário em 62% dos itens não deixa +0,003
sobreviver. Pelo mesmo motivo, parte dos discordantes do McNemar era moeda e não
discordância entre modelos.

Consertado com `preparar_pool` em `phifm.training.amostragem` — sorteio com
semente, desduplicação por texto, e uma guarda que **levanta** se o teto não for
1,0. O `avaliar` do treino usa o mesmo pool, porque é ele que elege os checkpoints
`-melhor`. `teto_do_pool` sai junto no artefato versionado: um nDCG@10 de 0,4657
não diz se o modelo é mediano ou se o protocolo é.

### E o treino via 10,7× menos documentos do que podia

Medido em `pares_treino.parquet` (6.564.111 linhas, **667.304** documentos citados
distintos):

| pares | `head` → documentos | sorteio → documentos | |
|---|---|---|---|
| 20.000 | 984 | 17.837 | **18,1×** |
| 400.000 | 17.844 | 191.300 | **10,7×** |
| 1.500.000 | 67.232 | 390.966 | 5,8× |

O run da T1a — 400 mil pares, que produziu o **campeão atual do G1** — treinou com
**17.844** documentos citados distintos onde o sorteio do mesmo tamanho daria
**191.300**. Mesma GPU, mesmo tempo.

`rerank.py` já tinha esse conserto, **com a explicação escrita no código**, e ela
nunca foi aplicada ao caminho do embedding. Agora os quatro pontos de corte
sorteiam, e o corte acontece no plano (`amostrar_do_plano`) porque coletar 6,5 M
pares com 1,0 GB de RAM livre matava o processo antes do primeiro passo.

**Vale suspeitar do platô que interrompeu o run de 1,5 M em 38%.** Ele foi
justificado por "256 mil pares a mais, metade inéditos, e o nDCG@10 oscilou sem
tendência" — mas esses pares saíam de **67 mil** documentos. Exaurir um conjunto
pequeno de documentos se parece exatamente com um platô de dados.

### O que isto NÃO diz

Que o ΦEmb é melhor ou pior do que se pensava. Diz que **não se sabe**: os números
antigos vieram de um protocolo com teto de 0,76 e o modelo veio de um treino com
1/10,7 da diversidade disponível. A remedição no pool corrigido responde a primeira
metade; a segunda exige treinar de novo — 36 min de T4 gratuita para a T1a.

## ⚠️ A amostra que decide a confiança no corpus cobria 0,67% dele (2026-09-05)

A revisão dos 400 documentos do peS2o ia medir a coisa errada. O filtro montava a
amostra de passagem:

    if len(f.amostra) < N_AMOSTRA and f.vistos % 97 == 0:

Isto **para** de amostrar assim que junta 400. Medido nos parquets prontos: os 400
documentos de `_amostra_para_revisao.json` estão todos em `part-00000` e
`part-00001`, e o último ocupa a posição **37.087 de 5.526.331 aceitos — 0,67%**.

E o peS2o filtrado não é uma população só:

| | documentos | dos docs | dos tokens | tamanho |
|---|---|---|---|---|
| resumo (s2ag) | 3.626.168 | 65,6% | **7,9%** | 1.280 B/doc |
| texto pleno (s2orc) | 1.900.163 | 34,4% | **92,1%** | 28.454 B/doc |

Os resumos vêm primeiro (`part-00000` a `part-00180`), então a amostra antiga é
**100% resumo**. Ela mediria a precisão do filtro nos 7,9% do corpus e nada nos
92,1%.

### E isso invertia a justificativa da própria medição

`apurar_revisao.py` dizia, com razão: os 1,5–13,6% de referência foram medidos em
**resumos do arXiv**, e o corpus agora é texto pleno — outra distribuição, a taxa não
transfere de graça. **A amostra que ia testar isso era de resumos.** O experimento
media o braço de controle e chamava de tratamento.

Sexta ocorrência de `head()` sobre dado ordenado neste repositório — depois do peS2o
amostrado no começo, do `val.head(500)` que eram 35 documentos, do `pares_treino`
cortado por posição (49,6% de vazamento), das 8 primeiras de 44 partes do RedPajama e
do `head(200)` sobre uma lista de parquets dentro do próprio conferidor.

### O conserto, nas duas pontas

`scripts/amostrar_para_revisao.py` sorteia uniforme **sem reposição dentro de cada
estrato**, sobre os 277 parquets prontos, e grava `(arquivo, linha)` de cada
documento. 200 + 200, embaralhados — julgar 200 resumos e depois 200 papers
confundiria o estrato com o cansaço de quem julga. Para o texto pleno a folha mostra
o início **e um trecho a 45% do documento**: num paper de 28 mil caracteres o começo é
a capa, e a contaminação aparece no corpo.

Dentro do filtro, `Filtragem.considerar` passa a ser um **reservatório** (algoritmo
R), então uma coleta futura já sai com amostra uniforme. A ressalva que ele não
resolve: com retomada, cada execução vê só os seus arquivos — para medir, o
amostrador de verdade é o script.

### Duas contas que também estavam erradas

A apuração multiplicava a taxa do peS2o pelos **27,75 B do corpus inteiro**,
atribuindo ao RedPajama-arXiv e ao OpenWebMath uma contaminação que ninguém mediu.
Agora traduz nos **14,60 B do peS2o** e diz o que não cobre.

E o número final passa a ser a **combinação ponderada por token** dos dois estratos,
não a taxa da amostra: com estratos de tamanhos iguais e pesos de 8% e 92%, a taxa da
amostra diz mais sobre quantos de cada um foram sorteados do que sobre o corpus. O
intervalo é a soma ponderada dos limites de Wilson — conservadora de propósito, porque
a alternativa normal dá largura zero quando um estrato sai com 0 falsos positivos.

## O corpus do ΦEnc está preparado e conferido (2026-09-05)

**2.001.270.262 tokens** de 143.810 documentos, 9 partes sorteadas de 44, 6,0 GB —
`tokens.u16.bin` + `marcas.u8.bin` em `data/processed/phienc_dados/`. A ~1.046 mil
tok/s, 35 min.

Por que 2 B e não mais: no proxy de 48 M, 1 B por braço custa **3,2–5,3 h** de T4, e
a ablação inteira (controle + tratado) cabe em 6,4–10,7 h — dentro da cota de 30 h
por semana, com cada braço numa sessão de 9 h. Preparar além disso seria preparar
dado que não dá para treinar de graça.

### A conferência, antes de dizer que está pronto

| | preparado | corpus cru |
|---|---|---|
| matemática | **37,8%** | 38,8% |
| display | **25,0%** | 25,2% |
| `fracao_tratada` | **0,903** | — |
| taxa efetiva | **0,3000** | pedida 0,3000 |
| ids | [2, 40958] | vocabulário 40.960 ✓ |

Medido em 300 sequências sorteadas do binário — que é o que o treino lê. E o trecho
decodificado é LaTeX de Física íntegro: `\begin{equation}`, `\label{BASForDC}`,
`\bar{c}_s`, `f^{a_1 a_2 b}`.

### ⚠️ O viés que a conferência pegou, e que eu quase gravei

A primeira preparação usou as **8 PRIMEIRAS** de 44 partes:

    partes 0-7  (usadas)      math 32,4%   display 18,8%
    partes 8-43 (NÃO usadas)  math 42,7%   display 29,5%

As que ficaram de fora tinham **57% mais equação em display**. As partes não são
intercambiáveis, e pegar as primeiras é `head()` no nível de arquivo — **quarta vez**
que este repositório tropeça nisso (o peS2o amostrado no começo e concluído sem
LaTeX; o `val.head(500)` que eram 35 documentos; o `pares_treino` cortado por posição
com 49,6% de vazamento).

O viés ia **contra** a hipótese do DOC-07 §2.3 — menos equação enfraquece o
tratamento —, que é o lado seguro. Um viés que ajuda não deixa de ser viés.

Consertado: partes sorteadas com semente, **a lista** no manifesto (com sorteio,
saber que 9 entraram não permite reconstruir quais), e retomar com outra semente
**levanta**. `--em-ordem` fica para reproduzir a preparação antiga, rotulado.

Depois do conserto o binário passou de 36,7% para **37,8%** de matemática contra os
38,8% do cru, e de 23,9% para **25,0%** de display contra 25,2%.

### ⚠️ E a QUINTA ocorrência da mesma armadilha, dentro do conferidor

A primeira versão da conferência usava `head(200)` sobre uma **lista** de parquets —
que lê as 200 primeiras linhas, **todas do primeiro arquivo**. A comparação entre
grupos virava comparação entre dois arquivos, e devolveu exatamente os 32,4% da
medição enviesada que ela existia para refutar.

Eu quase reportei isso como "o viés persistiu". O número que decide é o do binário
preparado contra o corpus cru, e lá a diferença é de 1,0 ponto em matemática e 0,2 em
display.

### Antes disso: a preparação levava 16 horas

`marcar_equacoes` era **98% do tempo** — O(spans × tokens) em Python puro, 188
milhões de iterações por documento. Vetorizado com `searchsorted`: **33 mil → 1.046
mil tok/s**, com 0 divergências em 1.181.249 tokens contra a implementação lenta.

## O código de pré-treino do ΦEnc existe (2026-09-03)

Quatro peças, separadas de propósito — só o laço importa torch, e as outras três
rodam na suíte rápida:

| peça | o que garante |
|---|---|
| `pretrain/mascaramento.py` | a hipótese do DOC-07 §2.3, com orçamento igual entre os braços |
| `pretrain/dados.py` | o fluxo SEM ESTADO do DOC-08 §7.2, puro em `(semente, passo)` |
| `pretrain/spike.py` | detecção e resposta do §6.1, e o WSD do §4 |
| `pretrain/laco.py` | a costura, o checkpoint e o rollback |
| `models/encoder/` | a config conferida contra o `transformers` |

### O número que prova que o MLM está certo

    perda inicial 10,7343   contra   ln(40.960) = 10,6204

Um MLM não treinado prevê uniforme, então a entropia cruzada inicial **é** `ln(V)`.
Se o mascaramento apagasse os alvos, se o `-100` estivesse no lugar errado, ou se os
alvos viessem da entrada já mascarada, esse número sairia diferente e **nenhum outro
sintoma apareceria**. Está travado num teste.

Junto: taxa efetiva 0,2998 contra os 30% pedidos, retomada no passo certo com o
plano WSD do disco, e o aviso de `fracao_tratada` baixa disparando.

### Três coisas que o desenho do mascaramento decidiu, e a medição de cada uma

**Orçamento igual entre os braços.** `n_alvo = round(taxa × mascaráveis)` vale para
os dois; no tratado escolhe-se uma equação que caiba e o resto é aleatório. Sem isso
a ablação mediria "consciente de equações" **e** "mascara 6× mais".

**Só equações em DISPLAY.** Medido em 120 documentos do RedPajama-arXiv:

    tipo      por doc   tokens: p10  mediana  p90   p99     max
    display      40,6            39       79  214   678  19.587
    inline      260,9             4        7   19    39     103

A mediana de 7 tokens do inline é uma **variável** (`$\rho$`), não uma equação. A
primeira versão tratava qualquer `$…$` e a ablação mediria o nada. 91,7% dos
documentos têm display, e 99,8% delas cabem no orçamento.

**A equação vai inteira para `[MASK]`, sem 80/10/10** — registrado como escolha, não
achado: se o tratamento ganhar, "ganhou porque mascara 100% com `[MASK]`" segue
sendo explicação viva, e a ablação que a mata está escrita na docstring.

### ⚠️ O bug que a sonda pegou, e que teria invalidado a ablação inteira

`DISPLAY` era `re.compile(r"^(?:...)")` usado com `DISPLAY.match(texto, i)`.
`Pattern.match(s, pos)` **já** ancora em `pos`, mas o `^` continua se referindo ao
início REAL da string — então o padrão nunca casava para nenhuma equação que não
começasse no caractere 0.

Medido: **0 de 120** documentos tratados, `recaida_sem_equacao` em 120, contra 91,7%
de documentos com display medidos por outra sonda que fatiava a string antes de
casar. Foi a **discordância entre as duas sondas** que localizou o erro. Sem a
`fracao_tratada` nos contadores, a ablação teria rodado inteira comparando aleatório
com aleatório e reportado empate.

Depois do conserto: `tratada 0,883` com `p_equacao=1,0`.

### E um defeito no agendamento, achado por um teste que falhou

O `lr_wsd` recebia `frac_warmup=0.03` e calculava o warmup como `total × 0,03`. Com
isso, estender o treino de 10 mil para 200 mil passos alongava o warmup de 300 para
6.000 — e a LR do passo 5.000, **que já havia sido dado com o pico**, passaria a
valer 8,3e-4. O agendamento deixava de ser extensível, que é o argumento inteiro do
DOC-08 §4 para preferir WSD a cosseno.

Agora `passos_warmup` é absoluto, derivado uma vez por `plano_wsd()` e guardado no
checkpoint. A tentação era ajustar o número esperado no teste.

### ~~O que NÃO existe, e é o gargalo agora~~ — resolvido entre 2026-09-08 e 2026-09-10

> **As três avaliações existem em `main`**: `eval/sonda_tensorial.py` (2026-09-08),
> a corrente exportador → avaliador do G1 (2026-09-08) e `eval/mlm_regiao.py`
> (2026-09-10). Uma segunda versão das três, escrita no Mac em 2026-09-14 a partir de
> uma base anterior, NÃO entrou — ver a junção de 2026-09-16. A frase abaixo fica
> porque a segunda metade dela continua valendo: perda baixa não é veredito.

**Avaliação.** O DOC-05 §11.2 pede recuperação de Física, MLM em texto denso em
equações e uma sonda de estrutura tensorial. Um `phienc.json` com perda baixa **não
é veredito** sobre a hipótese do §2.3 — é só evidência de que o laço funciona.

## Itens de custo zero executados (2026-08-31)

O usuário pediu "execute todos os itens que nao tem custo $" sobre a lista de
recomendações. O que saiu disso, em ordem de importância:

### 1. ⚠️ A recomendação nº 1 estava errada, e ela custava dinheiro

Eu havia aberto a lista com "decida o arXiv (US$ 100–180), ou abandone a hipótese
central do ΦEnc". **O corpus com equações intactas estava no disco havia 17 dias.**
RedPajama-arXiv, fatia de Física: 835.379 documentos, 12 GB, ambiente de equação em
**84,9%** contra **0,0%** do peS2o. Volume MEDIDO: **42,15 G caracteres**, 50.451 por
documento, **10,54 B tokens** a ~4 ch/token — acima dos 5 B por variante que o
DOC-05 §11.2 pede.

⚠️ **E os 10,54 B já estavam na tabela de sprints acima**, desde a S3. O que ninguém
havia conferido era a integridade matemática da fatia — e a seção do peS2o dizia
"volume não é o gargalo; integridade matemática é" com a resposta na mesma tabela.

Registrado em [ADR-0002](docs/adr/ADR-0002-fonte-latex-para-o-phienc.md), com a
correção de método (o regex de operador órfão satura em texto LaTeX íntegro) e a
cotação de verdade do S3 (US$ 400+ para fora da AWS, dezenas de dólares filtrando
dentro).

### 2. T1c — o reordenador de base diferente, rodando na cota gratuita

A predição da §3.3 do rascunho: se a redundância informacional anula o ΦRank, um
cross-encoder de base diferente do ΦEmb deve bater a fusão. Duas variantes de 109 M
(`thenlper/gte-base` e `thellert/physbert_cased`) contra o controle de 23 M,
**só `--base` muda** — os outros seis hiperparâmetros são byte a byte os do controle,
com teste que falha se algum escorregar.

Regra de decisão registrada ANTES: McNemar em k=10 contra a fusão da mesma execução,
limiar de Bonferroni **0,025** por serem duas variantes, 2.000 consultas (o controle
antigo tinha 1.000 e deu p=0,118 — faltava poder). As quatro leituras possíveis estão
escritas, inclusive a de nenhuma vencer.

`kaggle/t1c_phirank.py` · dataset `phifm-t1c-rerank-bases` (457,7 MB) ·
notebook `phifm-t1c-rerank`.

### 3. Rascunho do artigo metodológico

[docs/papers/rascunho-armadilhas-recuperacao-por-citacao.md](docs/papers/rascunho-armadilhas-recuperacao-por-citacao.md)
— cinco falhas medidas, com a tese de que compartilham uma causa: supervisão e
avaliação derivadas da mesma estrutura. ⚠️ As referências foram escritas de memória e
**nenhuma foi conferida**; a §12 lista quais são as mais frágeis.

### 4. Folha de revisão da amostra de contaminação

`scripts/folha_de_revisao.py` gera um HTML único, no HD, sem rede. O escore do
classificador fica **escondido até depois do julgamento** (viés de ancoragem), o alvo
é pré-comprometido em 200 documentos, e `scripts/apurar_revisao.py` apura com Wilson e
estratifica por faixa de escore. Esta é a tarefa que só o usuário pode fazer.

### 5. `scripts/simular_ci.py`

Roda os cinco passos do workflow sobre um `git archive` do commit — só arquivos
rastreados, que é o que o CI vê. É a classe de erro que deixou o CI vermelho e que
`pytest` local não pega, porque ele vê o disco inteiro.

### 6. DOC-05 absorveu o §11.1 medido

O documento seguia afirmando que não havia evidência de BPE vs Unigram em LaTeX (há,
é nossa, e contraria a previsão da §3.2) e tratando V=40.960 como decidido. A decisão
fica; agora com o número que a contraria escrito ao lado, e com a razão pela qual a
métrica intrínseca não pode decidi-la.

### E um conserto no publicador do Kaggle

`datasets create` volta ANTES de o dataset existir — a criação é assíncrona. O
`kernels push` seguinte não resolveu a fonte, avisou numa linha, criou o notebook
**sem dados** e disse "successfully pushed" com código 0. O `FALHAS_SILENCIOSAS`
pegou; agora espera `datasets status` dizer `ready`.

## O ΦRank de PhysBERT ENTROU no sistema (2026-09-03)

Pela primeira vez a composição inteira — BM25 + ΦEmb → RRF → ΦRank — bate a fusão
sozinha. O que mudou no repositório:

| onde | de | para |
|---|---|---|
| `models/` | — | `phirank-physbert-melhor/` (438,7 MB, passo 5.500, acerto@1 0,608) |
| `rerank.py` `BASE_PADRAO` | `all-MiniLM-L6-v2` | **`thellert/physbert_cased`** |
| `avaliar_t1b.py --rank` | `phirank-minilm-melhor` | **`phirank-physbert-melhor`** |
| `avaliar_t1b.py --lote-rank` | 32 | **8** — 32 estoura os 8 GB com um modelo de 109 M |

⚠️ O `--lote-rank 32` foi calibrado para o MiniLM e **OOM com o modelo novo**:
`Could not allocate tensor with 150994944 bytes` — 151 MB de UM tensor intermediário
(32 × 384 × 3.072 × 4 bytes). Quem rodasse o avaliador local depois da troca
receberia isso. Numa T4 de 16 GB o lote maior cabe e é mais rápido; o default existe
para funcionar em todo lugar.

`scripts/instalar_phirank.py` grava o manifesto de etapa junto dos pesos, com a
medição que justifica **e** o que ela não diz — que este ΦRank generalize para outro
recuperador, outro benchmark ou outro domínio não foi medido.

`tests/regression/test_phirank_do_sistema.py` tranca as duas linhas de configuração.
São uma linha cada, e uma linha se reverte sem nada quebrar: o sistema voltaria a
compor com um reordenador que a medição diz ser no-op, e a métrica cairia 0,009 sem
nenhum teste vermelho. Os testes leem o FONTE em vez de importar `rerank.py`, que
arrasta torch — um `importorskip` faria o guarda pular justamente no CI.

### ⚠️ Duas coisas que este passo revelou

**1. A proveniência gravada dentro do modelo estava errada.** O `phirank.json` do
modelo de PhysBERT saiu do treino afirmando *"inicializado do MiniLM, a mesma base do
ΦEmb campeão"* — a string era fixa em `rerank.py` e valia para qualquer base.
`scripts/train_rerank.py` já tinha sido parametrizado; **esta cópia dentro do
treinador escapou**, e é a que vai para dentro do diretório do modelo.

Consertado para `f"inicializado de {self.cfg.base}"`. O arquivo do modelo instalado
**não foi reescrito**: é o que a execução produziu, e reescrever proveniência depois
do fato é pior que registrar a divergência. O manifesto de etapa aponta o erro pelo
nome.

**2. A armadilha do teste-que-reprova-o-comentário chegou à quarta ocorrência.**
`test_kaggle_t1a` com "InfoNCE", `test_kaggle_t1c` com `check=False` e com
`phifm_src.zip`, e agora este com a string de proveniência antiga — quatro testes que
buscavam um padrão proibido e o achavam no comentário que explica por que ele é
proibido. A correção errada, nas quatro, seria apagar o comentário.

`tests/conftest.py` agora expõe `so_codigo()`, que passa o fonte por `ast.unparse` e
devolve o código sem nenhum `#`. Resolve a classe inteira, e a tabela das quatro
ocorrências está na docstring dele.

## T1c — o que o reordenador precisa é DOMÍNIO, não diversidade (2026-09-03)

    variante   base                       params  acc@1  +ΦRank       Δ  disc  p(k=10)
    controle   MiniLM-L6 (= a do ΦEmb)       23M  0,498  0,1483  -0,0093   229   0,1458
    gte        gte-base (geral forte)       109M  0,510  0,1530  -0,0046   220   0,6371
    phys       physbert (Física)            109M  0,566  0,1666  +0,0090   237   0,0062

    fusão RRF = 0,1576 nas três · 2.000 consultas · profundidade 50 · teto 0,4495

**Leitura pré-registrada aplicada: "só a `phys` ⇒ o mecanismo é CONHECIMENTO DE
DOMÍNIO, não diversidade".** É o que saiu, e o pré-registro é de antes de medir.

O que faz disto uma afirmação de mecanismo, e não uma coincidência: `gte-base` e
`physbert_cased` têm o **mesmo tamanho** (109 M), a **mesma arquitetura**
(`BertModel`), os **mesmos seis hiperparâmetros**, os **mesmos dados**, a **mesma
semente** e o **mesmo protocolo**. A única diferença entre as duas é o corpus de
pré-treino. **Diversidade de base não basta. Capacidade não basta.**

⚠️ **As duas corridas são combináveis, e há evidência disso.** O `gte` rodou numa
execução separada (a primeira morreu num bug meu), e o controle saiu **byte a byte
idêntico** nas duas — `sistemas`, `pareado_contra_a_fusao` e `teto` iguais campo por
campo, p=0,14584 sobre 229 discordantes nas duas. É isso que licencia comparar `gte`
com `phys`; sem essa verificação a comparação seria entre protocolos, não entre bases.

### O contraponto, que é o achado mais interessante

O PhysBERT é um recuperador **ruim** neste benchmark: nDCG 0,2752 contra 0,4657 do
ΦEmb — perde por 0,190, e foi exatamente essa a medição do G1.1. E é a **melhor base
de reordenador** das três.

Pré-treino de domínio não fez um bi-encoder bom aqui, e fez um cross-encoder bom. A
assimetria não era o que eu esperava, e é ela que dá uma receita: **para reordenar,
partir de um modelo do domínio; para recuperar, ajustar um modelo geral pequeno.**

### A predição do T1b se confirmou

**A predição do T1b se confirmou.** O diagnóstico dizia que o ΦRank empatava por
**redundância informacional** — partia do mesmo MiniLM do ΦEmb e re-derivava a ordem
que a fusão já tinha (Spearman −0,466). A predição: uma base com pré-treino diferente
deve bater a fusão. Bateu, com **p = 0,00625**, abaixo do limiar de Bonferroni de
**0,025** registrado antes de medir.

| | fusão | + PhysBERT |
|---|---|---|
| recall@1 | 0,0700 | 0,0690 |
| **recall@10** | 0,2675 | **0,2890** |
| recall@50 | 0,4495 | 0,4495 |
| **nDCG@10** | 0,1576 | **0,1666** |

No pareado k=10: a fusão ganha 97, o reordenador ganha **140**, 237 discordantes. Em
k=1 é empate (p=0,930) — o ganho é na cauda do top-10, não no primeiro lugar, o que é
o que se espera de reordenação.

**O controle replicou o empate do T1b** com o dobro das consultas: p=0,146 sobre 229
discordantes, contra p=0,118 sobre 105 antes. É isso que mostra que a diferença é da
**base** e não do protocolo — as duas variantes rodaram no mesmo universo, com os
mesmos 2.000 sorteios e os mesmos seis hiperparâmetros.

Acerto@1 no grupo de 8: **0,566 ±0,044** contra 0,498 do controle e 0,125 do acaso.

### ⚠️ Erro 1 — o `gte` morreu por bug nosso, não dele

    ValueError: Attempting to unscale FP16 gradients.

`thenlper/gte-base` guarda os pesos em **fp16**, o `transformers` novo carrega no
dtype do checkpoint por padrão, e o `GradScaler` recusa desescalar gradientes fp16 —
o AMP exige pesos-mestres em fp32, porque é ele que faz a passagem em fp16 e o
scaler que desescala de volta. Um modelo já em fp16 não tem para onde.

Consertado com `dtype=torch.float32` explícito em `rerank.py`. Ficou invisível até
aqui porque MiniLM e PhysBERT são fp32 — **qualquer base fp16 quebraria**, e o custo
foi um braço inteiro do experimento.

### ⚠️ Erro 2 — o meu pré-registro confundia "perdeu" com "não rodou"

Com o `gte` ausente, o script imprimiu **"o mecanismo é CONHECIMENTO DE DOMÍNIO, não
diversidade"** — uma leitura que *exige* o `gte` ter produzido um número e perdido. A
lógica olhava só `venceram` e nunca `falhas`.

O pré-registro existia para impedir exatamente esse tipo de conclusão, e o buraco não
estava na regra: estava na implementação dela. Agora qualquer braço ausente torna o
mecanismo **INCONCLUSIVO**, e há um teste que **executa** a lógica nos quatro
desfechos em vez de procurar texto.

**O que está estabelecido:** uma base diferente vence a fusão.
**O que segue aberto:** *qual propriedade* da base faz isso — domínio ou capacidade
de pré-treino. Só o `gte` separa as duas, e ele está sendo refeito com o conserto.

### Vazão medida contra a minha estimativa

PhysBERT treinou a **35,4 exemplos/s** com **2.332 MB** de VRAM. Eu estimei 14–24/s
ao usuário — **pessimista por ~2×**. As avaliações caíram na faixa estimada (13 min o
de 23 M, ~40 min o de 109 M). Execução inteira: 1 h 42 min, dos quais ~50 min o
treino e ~40 min a avaliação da variante que sobreviveu.

E 2,3 GB num cartão de 16 GB dizem que `--grupos 2` subutiliza a placa. Aumentar
seria mais rápido e **quebraria a comparabilidade com o controle**, então fica —
`--grupos` é um dos seis parâmetros que o teste de uma-variável tranca.

## Bake-off do tokenizer — §11.1 medido, e dois achados contra o documento (2026-08-27)

    200.000 resumos do arXiv para treinar · 5.000 reservados para medir · CPU · US$ 0

    var  algo      vocab    §8     fert  ×Qwen3  tok/eq  ×Qwen3  LaTeX 1-tok
    A    BPE      40.960   sim   0,9620   0,674    7,31   0,732      2/3
    B    Unigram  40.960   sim   0,9816   0,688    8,36   0,837      0/3
    C    BPE      32.768   sim   0,9973   0,699    7,49   0,750      2/3
    D    BPE      65.536   sim   0,8966   0,629    6,97   0,698      2/3
    E    BPE      40.960   NÃO   1,3245   0,929    9,46   0,947      0/3
    F    Qwen3   151.643    —    1,4263   1,000    9,99   1,000      0/3

Round-trip 100% e `1.5` consistente em todas as seis. 35 subáreas medidas, pior
razão 1,215 contra o limite de 1,25 do §11.1.

### 1. A §8 está vindicada, e o teste era do próprio documento

O §11.2 estipula: *"Se E empatar com A, a §8 está errada e o documento precisa ser
revisado"*. **Não empatou.** A e E são idênticas exceto pelas regras de
pré-tokenização, e A dá 27% menos tokens em prosa e 23% menos em equações. E é a
**única variante que falha a meta de fertilidade** (0,929 contra o teto de 0,80).

### 2. BPE bate Unigram em LaTeX — evidência que não existia

O §3.3 declara: *"Bostrom & Durrett (2020) mostram vantagem do Unigram em linguagem
natural; **não há evidência publicada para LaTeX/Física**"*. Produzir essa evidência
era a contribuição própria prometida, e ela saiu: **BPE ganha**.

A margem é seis vezes maior em equações (13%) que em prosa (2%), e o mecanismo é
observável — o Unigram aprendeu **0 de 3** sequências LaTeX como token único, o BPE
aprendeu **2 de 3** (`\frac` e `\partial`). A poda iterativa do Unigram não retém
essas unidades; a fusão do BPE retém. Não é só um número: é uma explicação.

### 3. ⚠️ V = 40.960 NÃO é o melhor, e isso contraria o §7

A ordem é monotônica nas três métricas: 32k (0,9973) → 41k (0,9620) → 64k (0,8966).
Quanto maior, melhor, em toda a faixa testada. Consistente com Tao et al. (2024),
que o próprio §7.3 cita como ressalva.

**Mas a métrica intrínseca não vê a troca que decide.** O DOC-07 §2.2 registra que a
embedding é 16% do modelo de 150M com V=40.960; em 65.536 seria ~24% — parâmetros
gastos em embedding em vez de camadas. Fertilidade não captura isso, e é precisamente
por essa razão que o §11.2 (treinar 50M em 5B tokens por variante) é o veredito.

**Nenhum número desta seção autoriza mudar o §7.** O que ele autoriza é incluir
V=65.536 no bake-off de verdade, em vez de tratar 40.960 como decidido.

### 4. A meta de fertilidade em equações falha em TODAS as variantes

O §11.1 pede ≤ 0,65× do Qwen3. A melhor é D com 0,698. Nenhuma alcança — negativo
honesto, e provavelmente ligado ao corpus: resumos têm matemática inline curta, e o
alvo pode ter sido calibrado supondo texto pleno com equações em display, que é
justamente o que o peS2o não tem (ver a seção das equações mutiladas).

Medido por `scripts/bakeoff_tokenizer.py` · `data/processed/tokenizer/bakeoff.json`.

## ⚠️ O peS2o tem as EQUAÇÕES REMOVIDAS — e isso NÃO bloqueia o ΦEnc

> **A primeira metade desta seção está certa; a conclusão foi SUPERADA em
> 2026-08-31.** O peS2o de texto pleno está mutilado, e isso é sólido. O que estava
> errado é o que eu concluí disso: que o acesso pago ao fonte do arXiv passava a
> pré-requisito. O **RedPajama-arXiv**, no disco desde 2026-08-14, é construído do
> **fonte LaTeX** e tem ambiente de equação em **84,9%** dos documentos contra
> **0,0%** do peS2o. 835.379 documentos de Física, 12 GB, custo US$ 0.
>
> A seção fica de pé porque a medição do peS2o é boa e a fatia continua imprópria
> para o objetivo do DOC-07 §2.3. Ver [ADR-0002](docs/adr/ADR-0002-fonte-latex-para-o-phienc.md)
> para a decisão que substitui a "decisão que isto força" no fim daqui, e a seção
> de 2026-08-31 no topo deste arquivo para o que a correção custou.

Medido antes de gastar cota de GPU:

    fonte                     operador órfão   órfãos/doc   com LaTeX
    peS2o texto pleno              50,2%          3,2         15,5%
    arXiv resumos                   3,0%          0,0         23,2%

"Operador órfão" é um ` = `, ` < ` ou ` > ` sem operando de um dos lados — a
assinatura de uma equação que foi arrancada do texto. Metade dos documentos de
texto pleno do peS2o tem pelo menos um, com média de 3,2 por documento. Nos resumos
do arXiv é 3,0% e praticamente zero por documento.

O que sobra no lugar da matemática, em documentos diferentes:

    "a pair of elements ρ, σ ∈ Σ are said to be orthogonal if: where {0} is..."
    "The stationary solution p * to Eq. (7) satisfies p * = W · p *"
    "the dependence of __ as a function of normal pressures __"

No primeiro, a equação em display entre "if:" e "where" foi **apagada inteira** — o
dois-pontos aponta para o nada. No segundo, `p^*` virou `p *` e `T_{eff}` virou
`T eff`: os índices foram achatados em tokens soltos pela extração de PDF.

### Por que isto bloqueia, e não é só ruído

**O DOC-07 §2.3 propõe mascaramento consciente de equações** — mascarar uma equação
inteira e reconstruí-la a partir da prosa. É a única adição específica de Física ao
objetivo de treino, e a hipótese que o ΦEnc existiria para testar. **Não é possível
sobre texto de que as equações foram removidas.**

E o DOC-05 inteiro — tokenizer nativo com ~2.000 sequências de controle, pré-tokenização
que preserva `\frac{d^2x}{dt^2}`, tratamento estrutural de índices — pressupõe LaTeX
íntegro. Sobre peS2o, esse orçamento de vocabulário não tem o que representar.

### O que isso faz com o corpus de 27,75 B

Volume não é o gargalo; **integridade matemática é**. Dos 14,60 B do peS2o, a maior
parte do valor em tokens vem do texto pleno — que é justamente a fatia com as
equações mutiladas. Os resumos do arXiv têm matemática íntegra e são a fonte de
melhor qualidade que existe aqui, mas são ~1,1 mil caracteres por documento.

### ~~A decisão que isto força~~ — o que eu concluí, e por que estava errado

Eu escrevi aqui que o **arXiv pago** passava de "conveniência" a **pré-requisito da
hipótese central do ΦEnc**, e listei três alternativas ruins. Em 2026-08-31 abri as
recomendações ao usuário com isso, cotado em US$ 100–180.

**Duas coisas erradas.**

A cotação: o conjunto de fonte é ~2,9 TB (março de 2023) e os dois conjuntos somam
~9,2 TB (abril de 2025); o bucket é `requester pays` e o arXiv remete à tabela da
AWS. A US$ 0,09/GB de egresso, o fonte inteiro para fora da AWS passa de **US$ 400**.
Filtrando dentro da AWS e egressando só o `.tex`, dezenas de dólares. Nunca foi
US$ 100–180.

E o pré-requisito: **não é**. `scripts/medir_equacoes_mutiladas.py` agora mede as
quatro fatias, e a resposta estava no disco:

    fatia                          ch/doc   LaTeX%   $..$%   AMBIENTE%   seq/doc
    arXiv resumos (referência)      1.123     21,8    26,9       0,0        0,9
    RedPajama-arXiv                49.212    100,0    99,6      84,9    1.158,3
    OpenWebMath                    16.009     78,5    85,2       5,1       57,7
    peS2o texto pleno              28.605     16,3    18,2       0,0        1,0

⚠️ **E o meu diagnóstico saturava.** O "operador órfão" acusa **81,3%** do RedPajama,
contra 3,0% da referência — e os trechos crus mostram matemática perfeita. Em
`$Z_{\rm max}$ = 15 kpc` o caractere antes de ` = ` é `$`, que o regex não aceita
como operando. Um diagnóstico que dispara mais no corpus íntegro que no mutilado é
pior que nenhum. O discriminante que funciona é **presença de ambiente de equação**:
84,9% contra 0,0%.

**A regra deste repositório é medir antes de gastar cota. Eu a apliquei à GPU e não
ao dinheiro.** Ver [ADR-0002](docs/adr/ADR-0002-fonte-latex-para-o-phienc.md).

## G1.2 — passou pela letra, e o resultado honesto é PARIDADE (2026-08-27)

    2.000 candidatos · protocolo do veredito · o modelo treinado na T4

    modelo                        r@1     r@10   nDCG@10
    ΦEmb-T4 (23M)               0,262    0,708    0,4657
    GTE-large (genérico 335M)   0,278    0,677    0,4628
    ΦEmb/MiniLM local (23M)     0,254    0,700    0,4579
    PhysBERT (alvo do G1.1)     0,146    0,425    0,2752
    SciBERT (base)              0,109    0,328    0,2074

**G1.1: passou de verdade.** +0,190 de nDCG sobre o PhysBERT, pareado p=0,0000.
Margem grande, significativa, sem ressalva.

**G1.2: passou pela letra do critério, e a margem NÃO é evidência de superioridade.**
+0,0029 de nDCG sobre o GTE-large. E o pareado em recall@1 dá **empate com o GTE à
frente na contagem**: 196 discordantes contra 165, p=0,114.

Os dois modelos trocam qualidades:

    GTE-large é melhor em colocar a resposta em 1º   (r@1  0,278 vs 0,262)
    o nosso é melhor em trazê-la ao top-10           (r@10 0,708 vs 0,677)

O nDCG@10 divide a diferença e cai do nosso lado por três milésimos.

### O que os dois números juntos dizem

Este documento registrava "perde do GTE-large por 0,005". Agora é "+0,003". Um
deslocamento de 0,008 entre duas corridas da MESMA receita não é melhoria — é
ruído, e o que o par de medições estabelece é que **sempre foi empate**.

A afirmação que sobrevive a escrutínio: **um modelo de 23M parâmetros empata com um
de 335M neste benchmark**, 1/14,8 do tamanho. Eficiência de parâmetros, medida.
"Batemos o GTE-large" não é defensável com +0,003.

### As ressalvas que mantêm o G1 aberto

  · benchmark PRÓPRIO (pares de citação), não um reservado e publicado
  · G1.3 (ΦEnc em classificação/NER), G1.4 (ΦOCR) e G1.5 não são tocados aqui
  · nDCG@10 com UM relevante por consulta é 1/log2(1+pos); julgamentos graduados
    dariam outro número

## peS2o filtrado — o corpus dobra (2026-08-26)

    22 arquivos · 87,1 GB baixados · 0 falhas · concluído

    vistos            : 38.972.211
    aceitos           :  5.526.331  (14,18%)
    texto aceito      :     58,40 G caracteres
    ~tokens           :     14,60 B

Com isto o corpus sai de 13,15 B para **27,75 B tokens** — na metade superior da
faixa de 15–30 B que o DOC-07 §2 exige para o ΦEnc. Deixa de faltar dado.

Saída: `data/processed/pes2o_fisica/` · 277 parquets · 18 GB · no HD.

### Três defeitos achados por um teste de fumaça de UM arquivo

Rodar um arquivo antes dos 22 custou 29 minutos e evitou perder o dia inteiro:

**O leitor tentava parquet num `.json.gz`.** O peS2o v1 é `.json.gz`; a exceção era
capturada como AVISO e o resumo saía com código 0. Os 22 arquivos falhariam igual e
a coleta produziria um diretório vazio com um resumo satisfeito. Consertado com
leitura em FLUXO (os arquivos têm 1,6 a 7,1 GB comprimidos) e uma guarda: zero
registros VISTOS agora levanta. Taxa de aceitação zero pode ser legítima; não ter
lido nada nunca é.

**O repositório publica v1 E v2 da mesma coleção**: 22 arquivos e 100,7 GB de v1,
22 e 87,1 GB de v2. O filtro pegava as duas — os mesmos papers duas vezes, ~31 h
para um corpus com metade duplicada. E duplicação em pré-treino não é desperdício,
é dano: o S3b mediu que o RedPajama **degrada 16,6%**. `FONTES` passa a carregar um
prefixo (`data/v2/`), e `filtrar` RECUSA lista que abranja mais de uma versão.

**A retomada guardava ordinais sem guardar a lista.** Ao restringir para v2, a
"unidade 1 feita" deixou de ser `data/v1/train-00000` e virou `data/v2/train-00000`,
nunca processado. `assinatura_da_lista` sela os ordinais e `feitas()` levanta se
divergir — é o mesmo erro que `retomada.py` existe para impedir, um nível acima.

### A ressalva que o volume NÃO resolve

Os falsos positivos de 1,5–13,6% que justificam o limiar 0,9 foram medidos em
**resumos do arXiv**. Isto é texto completo de paper — outra distribuição, e a taxa
de contaminação aqui **não está medida**. O filtro separou 400 documentos em
`_amostra_para_revisao.json` para julgamento humano, justamente porque inventar o
número daqui seria extrapolar demais.

## T1a — o ΦEmb na T4, e o número que destrava o ΦEnc (2026-08-26)

    dispositivo: Tesla T4 (CUDA 7.5, 16 GB) · 400.000 pares · 3.125 passos

    | | RX 7600 (DirectML) | Tesla T4 (CUDA) |
    |---|---|---|
    | vazão            | 20-26 pares/s      | **181,6 pares/s** |
    | 400 mil pares    | ~13 h, 3 mortes    | **36 min, sem queda** |
    | precisão         | fp32 obrigatório   | fp16 + GradScaler |
    | VRAM             | estourava no 128   | 1.508 MB de 16 GB |

**7 a 9× mais rápido.** E o ganho de qualidade, no mesmo log:

                     recall@1   recall@10      MRR
    base (MiniLM)       0,270       0,666    0,403
    ΦEmb na T4          0,316       0,816    0,476
    ganho              +0,046      +0,150   +0,073

Melhor checkpoint no passo 3.000: nDCG@10 **0,5512**.

⚠️ **Medido com 1.000 candidatos**, e o veredito do G1 usa 2.000. Estes números NÃO
são comparáveis ao portão — o veredito local está pendente (a máquina está com o
peS2o, e RAM livre de 2 GB não comporta os dois).

### O que isso significa para o ΦEnc

Um par são duas sequências de 192 tokens, então 181,6 pares/s ≈ **69.700 tokens/s**
na T4 contra ~7.700 aqui:

    20 B tokens ÷  7.700 tokens/s = 37 DIAS      (RX 7600)
    20 B tokens ÷ 69.700 tokens/s = ~80 HORAS    (T4)

80 h são **menos de 3 semanas** da cota gratuita de 30 h/semana, em sessões de até
9 h com retomada a cada 100 passos. O ΦEnc sai de "impossível nesta máquina" para
"questão de agendar" — e é estimativa CONSERVADORA: o lote ficou em 128 de propósito
para isolar o dispositivo, e a T4 usou 1,5 dos 16 GB.

### Os cinco defeitos entre o notebook pronto e o notebook rodando

Nenhum era do treino. Todos eram diferença entre o ambiente local e o do Kaggle:

| defeito | sintoma |
|---|---|
| conta sem verificação por telefone | `machine_shape` aceito e ignorado; imagem de CPU fixada |
| `enable_gpu` / `accelerator` são campos mortos | quem liga a GPU é `machine_shape` (lido do SDK, não da doc) |
| Kaggle DESCOMPACTA `.zip` no upload | `phifm_src.zip` chegou como diretório; hash do código deixou de ser conferível |
| layout do input mudou com a imagem nova | `/kaggle/input/datasets/<dono>/<slug>/` em vez de `/kaggle/input/<slug>/` |
| subprocesso não herda `sys.path` da célula | `ModuleNotFoundError: No module named 'phifm'` |

E dois defeitos de VISIBILIDADE, que foram os caros:

`check=False` no subprocesso do treino transformava treino morto em notebook
`COMPLETE`. Uma execução terminou "com sucesso" sem nenhum modelo.

`kernels output` da API devolveu log de **0 bytes em três execuções seguidas**. Sem
log, o diagnóstico virava adivinhação — e adivinhar custou quatro execuções. A
correção (gravar a saída do treino em `/kaggle/working/treino.log`, com stderr no
mesmo arquivo) deu a causa exata na execução seguinte.

## T1b — a fusão fecha, e o reranker é um no-op (2026-08-24)

    1.000 consultas · universo de 88.807 documentos citados da validação · top-50

    sistema                      r@1    r@10    r@50   nDCG@10
    BM25                       0,067   0,236   0,401    0,1399
    ΦEmb                       0,055   0,233   0,428    0,1327
    ΦEmb+BM25 (RRF)            0,068   0,271   0,446    0,1584   <- entregável
    ΦEmb+BM25+ΦRank            0,064   0,254   0,446    0,1493

    PAREADO contra a fusão (McNemar exato, mesmas consultas):
      top-10  BM25              69 a 34  · a fusão vence (p=0,00073)
      top-10  ΦEmb              69 a 31  · a fusão vence (p=0,00018)
      top-10  +ΦRank            61 a 44  · empate (p=0,118)
      top-1   +ΦRank            31 a 27  · empate (p=0,694)

    -> data/processed/avaliacao/t1b_resultado.json

**O entregável do T1b é a fusão**, e ela vence os dois recuperadores isolados com
significância. O reranker não acrescenta nada mensurável: o pareado dá empate, e o
estimador de ponto inclina contra ele.

### O que foi consertado, e o que o conserto revelou

O ΦRank treinado com `minerar_negativos.py` **invertia o recuperador**. A mineração
tomava como negativo o top-K do denso menos a citação verdadeira, o que rotula
NEGATIVO tudo que o recuperador põe no topo — e o modelo aprendeu
`muito recuperado ⇒ não é a resposta`. Como no T1b os candidatos SÃO o top-50 do
recuperador, ele rebaixava justamente o que a fusão promovia: nDCG 0,0179, pior que
ordem aleatória, com r@1 de 0,007.

`minerar_do_recuperador.py` monta o grupo do RRF top-50 de verdade — a distribuição
exata da avaliação. Com isso "estar no topo" deixa de prever o rótulo, porque o
positivo também está no topo. O efeito é inequívoco:

    Spearman(posição na fusão, escore)   antigo      novo
                                        +0,179     -0,466
    consultas com rho > 0                  83%         0%

    escore médio por faixa       antigo      novo
      posições  0-4              -4,319    -0,106
      posições  5-14             -4,053    -1,443
      posições 15-29             -3,812    -2,249
      posições 30-49             -3,723    -2,726

O sinal virou: de preferir a cauda do recuperador para concordar com ele. E é
exatamente por concordar tanto que o reranker não ganha nada — ele **re-deriva a
ordem que a fusão já produziu**. No grupo de 8 ele é forte (acerto@1 0,498 ±0,045
contra ~0,20–0,25 do próprio RRF nos mesmos grupos), mas essa força não vira ganho
sobre 50 candidatos porque não é informação nova.

### Por que provavelmente é o ΦEnc que falta, e não a mecânica

O DOC-07 §4 pede o cross-encoder **inicializado do ΦEnc**. O ΦEnc não existe — exige
15–30 B tokens de texto completo e o S3 entregou 13,15 B sem treinar. O desvio
declarado usa o `all-MiniLM-L6-v2`, que é **a mesma base do ΦEmb**.

Um reranker que parte do mesmo modelo que o recuperador carrega o mesmo
conhecimento, e um cross-encoder só ganha do bi-encoder quando vê algo que o outro
não vê. O Spearman de -0,466 é a medida disso: ele concorda com o ΦEmb porque *é* o
ΦEmb, só com atenção cruzada. A mecânica de reranking está exercitada e correta; o
que falta é um encoder com conhecimento próprio.

### Os dois defeitos de medição que apareceram no caminho

**`head` num parquet agrupado.** `avaliar` usava `val.head(500)` e o arquivo vem
agrupado por documento citado: eram 35 papers repetidos ~14 vezes, não 500
observações. Com n efetivo 35 o acerto@1 de 0,364 tinha intervalo de ±0,159 e não se
separava da base de 0,198 — e a divisão contaminada e a honesta reportaram o mesmo
número porque as duas mediam os mesmos 35 papers. O mesmo `head` estava no treino,
cobrindo ~700 documentos em vez de ~9.000. Corrigido em `amostrar_por_documento`
(módulo sem torch, para o teste rodar na suíte rápida), e as métricas agora imprimem
o intervalo sobre o n efetivo.

**Chave mentindo no JSON.** `avaliar_t1b.py` gravava `recall_100` mesmo com
`--profundidade 50`. Valor certo, rótulo errado — o tipo de coisa que um relatório
futuro copia sem verificar.

### Hipóteses medidas e descartadas, para não serem reinvestigadas

| hipótese | medição que a matou |
|---|---|
| `sdpa` inferindo errado no DirectML | dif_max 4e-6 contra `eager` na CPU, ordenação idêntica |
| negativos de outra população | 100% dos minerados são documentos citados |
| grau de citação como atalho | positivo 113,6 contra 8,5 (13,3×) **mas** Spearman(grau, escore) = +0,056, p=0,17 |
| atalho de formato/superfície | 14 features, melhor AUC 0,575 (número de pontos) |
| desempate pelo índice 0 no `argsort` | embaralhar a posição do positivo dá números idênticos, como tem de ser num cross-encoder par a par |
| "o modelo não lê a consulta" | veio de amostra de **16** documentos; com 457, ler a consulta vale +0,143 ± 0,059 |

### Onde está a folga

`recall@50` de 0,446 é o teto: um reranker perfeito daria nDCG 0,446 contra os
0,1584 de hoje — **2,8× dentro dos candidatos que já recuperamos**. A folga existe e
é grande; o que não existe é um modelo com conhecimento além do ΦEmb para explorá-la.
Subir o recall seria a outra rota, e as duas alavancas baratas para isso já foram
medidas planas.

## G1.5 — o corpus por um hash, e o que ele prova

    hash raiz  72514b57285232b6453164e845bac122c053f1bca31f55de954caee7411a8344
    35 etapas · 1296 arquivos · 52,39 GB

Reconstruída em 2026-12-25: a tabela mestra com as licenças corrigidas, o `max_por_classe` do classificador conferido contra o log (300.000) e uma cópia de veredictos de revisão que entrou na pasta do peS2o depois de 2026-09-12. Como todo manifesto reconstruído leva o commit da construção (`5212e04`; antes `4f280c2`), os ids mudam mesmo com os mesmos bytes; comparados os índices de arquivos, 32 das 33 etapas com cópia são as de 2026-09-12 byte a byte, e o peS2o só ganhou um arquivo. A raiz de 2026-09-12 era `3113f0fe…4d84`, com 1.295 arquivos e 52,40 GB. O manifesto raiz agora está versionado em `data/processed/MANIFESTO-RAIZ.json`, e a verificação profunda dela passou em 2026-12-27.

⚠️ **`redpajama_math_cs` é a PRIMEIRA etapa com os parâmetros capturados na
execução** — o construtor a preservou em vez de sobrescrever, e o log diz
"manifesto CAPTURADO na execução, preservado". As outras seis seguem
`parametros_reconstruidos=true` (*corrigido em 2026-12-27*: dizia cinco), duas delas de propósito (ver abaixo).

### ⚠️ O hash anterior cobria 55% do corpus (achado em 2026-09-11)

O raiz de 2026-09-08 era `bbd73a7a…` sobre **33 etapas · 976 arquivos · 21,79 GB**,
e o ESTADO.md dizia "o corpus por um hash". O peS2o — filtrado em 2026-08-26,
**18,34 GB e 14,60 B tokens dos 27,75 B** — nunca foi acrescentado à tabela
`ETAPAS`, então o construtor não sabia que ele existia.

Nada acusou, e o motivo é o que importa: **o construtor só percorre a lista
declarada**. Uma etapa que não está lá não existe para ele, e o relatório de
verificação sai ✅ sobre o que ele conhece. Um verificador que passa não prova que
o que ficou de fora está íntegro — prova que ele não olhou.

A lista explícita é a decisão certa (um construtor que varre o disco atestaria o
que *está* lá, não o que *deveria*), e o preço dela é este: acrescentar uma fonte
sem acrescentar a etapa é silencioso. A guarda nova fecha esse flanco sem abrir
mão da lista — `test_manifesto_g1_5.py` exige que toda fonte de
`filtrar_hf.FONTES` tenha entrada em `ETAPAS`, **código contra código**, sem
depender de `data/processed/` existir. Teria pego isto em 2026-08-26.

| etapa | GB | arquivos | registros |
|---|---|---|---|
| spine | 0,76 | 1 | 1.595.422 |
| isphysics_clf | 0,02 | 2 | — |
| pares_citacao | 2,68 | 2 | 6.697.651 |
| redpajama_fisica | 12,56 | 46 | 835.379 |
| openwebmath_fisica | 3,57 | 47 | 860.521 |
| **pes2o_fisica** | **18,34** | **282** | **5.526.331** |

Raiz de 2026-09-12. Na de 2026-12-25, a tabela mestra tem 0,75 GB (regravada em zstd com as licenças corrigidas) e o peS2o, 283 arquivos (uma cópia de veredictos de revisão entrou na pasta).

### ⚠️ Duas etapas NÃO se reconstroem, e as duas foram descobertas tentando

Em 2026-09-11 fui reexecutar `spine` e `pares_citacao` para converter
`parametros_reconstruidos` de `true` para `false` — capturar os parâmetros de
verdade em vez de adivinhá-los do código. As duas falharam, por motivos diferentes,
e **as duas teriam destruído artefatos** se não houvesse backup.

**`spine` — a entrada sumiu.** `data/raw/openalex_works`, que traz `n_references` e
`cited_by_count`, não existe mais. `attach_citations` trata "sem shards" como caso
normal e devolve as colunas nulas — correto na primeira construção, destruição numa
reexecução. Gravou **nulo por cima de 14.052.319 referências**, com relatório
completo e **saída 0**. É esse grafo que sustenta os 6,7 M de pares do ΦEmb.

**`pares_citacao` — a lógica mudou.** O embaralhamento passou de
`sample(fraction=1.0, shuffle=True)` para ordenação por hash (`c9b7b8d`, uma
melhoria: determinístico e sem materializar). Com outro embaralhamento, o teto de 8
por âncora escolhe outras arestas. Medido: o `pares_validacao` novo tem **2,1% das
âncoras do antigo** — é outro benchmark. Todo número do G1 foi medido contra o
arquivo atual.

**A lição que custou mais:** a reexecução da tabela mestra gravou um manifesto com
`parametros_reconstruidos=False`, atestando como *capturado na execução* um
artefato degradado. **Um manifesto capturado de uma execução ruim é pior que um
reconstruído** — tem mais credibilidade e nada o contradiz. Capturar parâmetros é
necessário e não é suficiente; o script tem de validar a própria entrada.

As duas etapas ficam `parametros_reconstruidos=True` **de propósito**, e agora com
a razão registrada. É o estado honesto: a marca diz exatamente o que é verdade.

```bash
PYTHONPATH=src .venv/Scripts/python.exe scripts/manifesto_corpus.py --verificar --profundo
```

Cadeia de Merkle em três níveis: o hash raiz cobre o hash de cada manifesto de
etapa, que cobre o BLAKE3 de cada arquivo. Verificação **rasa** custa
milissegundos e pega manifesto mexido; **profunda** relê todos os arquivos da cadeia (52,39 GB na raiz de 2026-12-25) e é a única
que pega parquet mexido. A distinção está declarada porque chamar o resultado da
rasa de "corpus verificado" seria ausência de erro lida como sucesso.

### Por que 🟡 e não ✅

O critério tem duas metades, e só uma está fechada.

**Fechada:** o corpus neste disco é atestado por um hash, com proveniência por
etapa — entradas, parâmetros, contagem, git sha. Reconstruir a partir da camada
bruta que guardamos e conferir contra o manifesto funciona e está testado.

**Aberta:** refazer a coleta do zero **não** reproduz os mesmos bytes. O arXiv
OAI-PMH filtra por *datestamp*, e o datestamp muda quando um autor publica versão
nova — uma coleta refeita amanhã traz registros que a de hoje não tinha. É a
semântica da fonte, não defeito do coletor, e a solução é a que já está em uso:
guardar e hashear a camada bruta, que é a nossa cópia fixada.

Segunda ressalva: os parâmetros das etapas já executadas são **reconstruídos** do
código, não capturados na execução — cada manifesto carrega
`parametros_reconstruidos=True`. A marca cai quando cada etapa passar a gravar o
próprio manifesto ao terminar.

### Dois defeitos que o G1.5 expôs, e nenhum era do manifesto

**1. As fatias baixavam de `resolve/main/`.** Alvo móvel: uma refeitura futura
poderia produzir outro corpus sem erro e sem aviso. Agora fixam a revisão. Tivemos
sorte — o OpenWebMath está em `fde8ef8d` desde 2023-10-17, anterior à nossa
coleta. Sorte não é reprodutibilidade.

**2. O `checksum_index` das coletas não era checksum.** Era
`canonical_hash({"rows": n, "cols": [...]})` — o hash da **forma**. Dois parquets
de conteúdo completamente diferente, com as mesmas linhas e colunas, hasheiam
igual. O DOC-02 §8.1 especifica "mapa doc_id → BLAKE3, endereçado por conteúdo";
a implementação divergiu da especificação sob um nome que promete o contrário, e
ficou assim desde 2026-08-06.

Descoberto porque a verificação profunda acusou **878 parquets "alterados" que
estavam intactos**. A resposta certa a um alarme não é assumir adulteração nem
silenciar o alarme — é descobrir o que ele compara. Consertado: os coletores
gravam `hash_conteudo` (BLAKE3 real), o `checksum_index` fica com o comentário
dizendo o que é, e o construtor do raiz computa o seu próprio índice sobre os
bytes do disco.

### O que a suíte garante aqui

13 testes, e cada um **estraga** algo e exige que o verificador acuse: byte
trocado, manifesto adulterado para "legalizar" a fraude, raiz editada à mão,
arquivo apagado, arquivo a mais. Mais dois que protegem propriedades sem as quais
o resto não vale: **idempotência** (construir duas vezes o mesmo corpus dá o mesmo
hash — confirmado nos 21,79 GB reais) e **etapa declarada e ausente é erro**, não
silêncio, porque um manifesto de corpus incompleto que confere é o pior resultado
possível.

Quatro defeitos foram pegos por esses testes antes de eu declarar o G1.5 pronto,
incluindo um que fez a verificação profunda emitir **1.000 falsos positivos** — e
um verificador que dá mil alarmes falsos é um verificador que se aprende a
ignorar.


## Coletas — como retomar

Todas são **idempotentes e retomáveis**. Basta rodar de novo:

```bash
./scripts/run_harvest.sh arxiv          # macOS / Linux
.\scripts\run_harvest.ps1 snapshot      # Windows — ver o commit 7a28508
```

O `_manifest.json` em cada pasta guarda o cursor durável. A retomada refaz
apenas o lote pendente (entrega "ao menos uma vez"), e a duplicação é
removida pela dedup exata.

| Fonte | Coletado | Situação |
|---|---|---|
| arXiv | **1.595.422 registros**, 78 shards, 674 MB, 0 falhas | ✅ concluído 2026-08-07 05:44 UTC |
| OpenAlex API | 150 mil obras, 10,1 M arestas | ⏸️ substituído pelo snapshot |
| OpenAlex snapshot | em curso | ~5,8 h medidos, ver abaixo |

A previsão de tamanho do DOC-02 §3.1 se confirmou: **422 bytes/registro** em
parquet zstd, contra os 516–686 previstos, e 674 MB contra "~700 MB no total" (*corrigido em 2026-12-27*: em MB decimais, a coleta bruta tem 705,9 MB e 442 bytes/registro; os 674 correspondem aos 673,2 MiB, e os 422 saíram de MiB lidos como MB. A tabela mestra atestada tem 479 bytes/registro, 472 depois de regravada em 2026-12-23).
A tabela mestra cabe folgado em disco comum, como o documento afirmava — e o número
de registros ficou em 1,59 M, entre o 1,2 M estimado para o set `physics` e o
2,7 M do acervo inteiro.

### OpenAlex: resolvido pelo snapshot (2026-08-06)

A API passou a ser cotada — 1.000 requisições/dia grátis, US$ 0,0001 cada.
Precisamos de 18.336. As rotas, com os números **medidos**:

| Rota | Custo | Tempo | |
|---|---|---|---|
| Esperar a cota | US$ 0 | 18 dias | |
| Pagar a API | US$ 1,83 | ~5 h | |
| **Snapshot** | **US$ 0** | **5,6 h** | ✅ implementado |

```bash
.\scripts\run_harvest.ps1 snapshot
```

O snapshot é livre e sem cota. A estimativa de ~2 h do DOC-02 era otimista —
o corpus dobrou para 725 GB e nada disso é uma transferência sequencial única.
Medido: 5,6 h e 155 GB, sendo os 155 GB o resultado de ler **só 13 das 189
colunas** por faixa de bytes HTTP. Ver a docstring de
[`openalex_snapshot.py`](src/phifm/corpus/acquire/openalex_snapshot.py) para a
progressão de 40 h a 5,6 h e o que dominava cada etapa.

Não é bloqueio imediato: os 10,1 M de arestas já coletados bastam para
começar a treinar o ΦEmb.

## Sessão de 2026-08-10 a 14 — os quatro passos, e o S2 fechado

Ordem de execução trocada em relação à de retorno: o passo 3 é **pré-requisito**
do 1 (sem ele o treino novo perde o pico igual ao anterior), e o 2 é o que
permite julgar o resultado do 1.

| Passo | Estado | Onde |
|---|---|---|
| 3. Guardar o melhor checkpoint | ✅ `817c427` | `training/embedding.py` |
| 2. Comparação pareada | ✅ `f7ed572` | `eval/encoders.py` |
| 1. ΦEmb sobre MiniLM | ✅ concluído 01:17 | `models/phiemb-minilm-melhor` |
| 4a. S3b — auditoria de LaTeX | ✅ **decidido**, ver abaixo | `data/processed/avaliacao/s3b_latex.json` |
| 4c. Classificador `is_physics` | ✅ treinado | `models/isphysics-clf` |
| 4b. RedPajama filtrado pelo spine | ✅ 835.379 docs, **10,54 B tokens** | `data/processed/redpajama_fisica` |
| 4d. OpenWebMath filtrado | ✅ 860.521 docs, **2,62 B tokens**, 114/114 | `data/processed/openwebmath_fisica` |
| 4d. peS2o | ⬜ não iniciado (42,7 h medidas) | — |

### S3b — a resposta é PAGAR, e o caminho até ela tem cinco correções

O número mudou cinco vezes. Só o último vale, e o que o torna confiável não é ser
o último: é ser o único que mede a população certa e declara um intervalo.

| medição | degradação | por que estava errada |
|---|---|---|
| n=6, sem macros | 19,6% | macros do autor contadas como perda |
| n=6, com macros | **2,6%** | amostra de 6 papers |
| n=199 | 27,4% | número único, mistura perda com notação |
| decomposto | 13,4% ausência + 14,0% notação | fonte = tarball, não documento |
| montagem corrigida | 13,4% + 13,0% | população = arXiv inteiro, não Física |
| **n=298, só Física** | **16,6% ausência**, IC [12,9%–20,8%] | ← este |

**Veredito: o RedPajama perde 16,6% das equações de Física, o IC 95% inteiro está
acima do limiar de 10%, e o bulk pago do arXiv (US$ 100–180) se justifica**
(DOC-02 §3.2).

O que cada correção ensinou, porque nenhuma foi cosmética:

**As macros do autor.** A fonte escreve `\Ecal_\mu`, o RedPajama escreve
`\mathcal{E}_\mu`. Das equações que NÃO casavam, 97% usavam macro; das que
casavam, 20%. Confirma o DOC-03 §2.2 ("60–80% dos papers definem macros"), que o
painel do DOC-19 marcava ⬜ nunca testado.

**O número único mandava gastar por engano.** "Ausente" é a equação que o
RedPajama não tem — só isso justifica pagar. "Discordante" é a que está lá com
outra notação, e pagar por ela seria comprar a solução de um problema nosso.
Reportar 27,4% juntava as duas.

**A fonte era o tarball, não o documento.** Eu concatenava todos os `.tex` do
pacote, inclusive rascunhos que o documento não inclui, e contava o texto depois
de `\end{document}`. O viés é assimétrico: inflar a fonte **aumenta** a
degradação, empurrando para gastar. Corrigido em `montar_documento`, que segue
`\input`/`\include` a partir do `\documentclass`.
**E não mudou nada** — a ausência ficou nos mesmos 13,4%. A hipótese estava
errada, e valia mais saber disso que acertar.

**Eu media o arXiv inteiro e chamava de Física.** O shard do RedPajama-arXiv é o
arXiv todo; 52% da amostra não estava no spine. O paper que mais contribuía para
a perda é de **teoria de grafos**, e as "equações perdidas" eram tabelas de ciclos
de permutação num apêndice — listas de inteiros como `(52,0,22,47,31,...)`.
Restringir a Física derruba a discordância de 13% para 9,1% (o comparador foi
escrito para notação de Física) e **sobe** a ausência.

**A estimativa pontual não decidia.** Com 103 papers o IC era [9,9%, 19,1%] —
cruzava o limiar por 0,1 ponto. "97% provável" não é como se autoriza um gasto.
Ampliar para 298 papers de Física fechou: [12,9%, 20,8%], P(>10%) = 100%.
O bootstrap reamostra **papers**, não equações: as equações de um paper
compartilham o destino que o pipeline lhe deu, e tratá-las como independentes
daria intervalo falsamente estreito.

Hipótese testada e **rejeitada**: o RedPajama não trunca por tamanho fixo (não há
acúmulo no topo da distribuição, e o pior paper tem 52 mil caracteres contra um
máximo de 313 mil). Não há atalho de mirar só os papers longos.

### Passo 4c — o classificador (histórico; o resultado final está acima)

`is_physics` treinado: **F1 0,972** nas duas classes, 600 mil documentos.

O rótulo negativo é a regra **autoritativa**, não a lista de prefixos. Negativo
não é "veio do conjunto cs/econ/q-bio" — conjunto do arXiv é por categoria, e um
`cs.LG` com cross-list em `quant-ph` está nos dois:

| conjunto | registros | com cross-list de Física |
|---|---|---|
| cs | 988.244 | 5,7% |
| econ | 16.984 | 5,5% |
| q-bio | 56.142 | **32,8%** |

Dos 72.919 negativos com cross-list de Física, **exatamente** 72.919 estão no
spine e **zero** ficaram fora — os conjuntos OAI-PMH batem com as listas de
categoria, o que valida as duas coletas de uma vez.

#### A fronteira é fuzzy por definição do corpus, e mede-se quanto

Medido em 2026-08-13: **72.872 dos 1.595.422 papers do spine (4,6%) têm primária
FORA da família de Física.** Mais da metade é matemática.

| arquivo primário | papers |
|---|---|
| math | 36.867 |
| cs | 17.578 |
| q-bio | 7.377 |
| eess, stat, q-fin | 6.157 |
| chao-dyn, solv-int | 2.614 ← Física legada, é a dívida do `PHYSICS_PREFIXES` |

Não é defeito: o DOC-02 §2 decide de propósito que "qualquer categoria da família
conta, não só a primária". Mas tem consequência que ninguém havia medido — o
classificador tem `math.AP` como **positivo** (quando há cross-list de Física) e
`math.AP` como **negativo** (quando não há), e a diferença é uma flag que **não
está no texto**.

Previ que isso tornaria os negativos de `math` quase inúteis. **Errado.** Treinando
só em papers de primária `math.*`, positivos contra negativos:

```
              precision    recall  f1-score
      fisica      0.832     0.827     0.829
  nao_fisica      0.828     0.833     0.830
    accuracy                          0.830
```

**83%**, contra 50% do acaso. O rótulo está no texto: um `math.AP` cross-listado em
`math-ph` fala de operadores de Schrödinger e equações de fluidos; um que não é
fala de análise abstrata. Os negativos de `math` vão ajudar.

O número também dá o teto: dentro de `math.*`, ~17% são intrinsecamente
confundíveis, e nenhum limiar remove isso.

Cruzamento das duas regras de rótulo nas fatias de `math` já coletadas
(158.452 registros): concordam em **94,19%**, e a discordância é **assimétrica** —
zero casos de o prefixo dizer Física e o spine não ter (o prefixo nunca é largo
demais), contra 9.207 casos de o spine ter e o prefixo não ver (todos
`math.AP`/`math.PR`/`math.DG`… com cross-list). A regra do spine é a mais
abrangente das duas, e é a que rotula.

#### Resultado final, com `math` coletado (2026-08-14 00h09)

774.063 registros de `math` coletados em 22 fatias, zero falhas. Retreino
estratificado: 300.000 física · 190.210 não-física, acurácia **0,954** (contra
0,972 sem `math` — a queda é saudável, o negativo ficou mais difícil).

Deixa-um-domínio-de-fora nos quatro domínios, 120 mil por classe:

| omitido | FP **dentro** | FP **fora** | piora | precisão fora |
|---|---|---|---|---|
| cs | 3,7% | 9,8% | 2,6× | 0,907 |
| econ | 3,3% | 8,5% | 2,6× | 0,988 |
| **math** | 2,4% | **35,4%** | 14,6× | 0,731 |
| **q_bio** | 3,1% | **31,2%** | 10,2× | 0,907 |

**A coluna que importa para produção é «FP dentro».** Os quatro domínios estão no
treino do modelo final, então ele tem **2,4%–3,7%** de falso positivo em cada um.
Era isso que a coleta comprava.

E «domínio não visto» **não é uniformemente catastrófico** — depende da proximidade.
Omitir `cs` custa 9,8%; omitir `math`, 35,4%. Os dois vizinhos próximos que o arXiv
tem (`math`, `q-bio`) estão agora dentro do treino.

Correção de uma afirmação minha: eu disse que o limiar "estanca em 10%". Verdade
para vizinho próximo não visto, mas a queda de 35,4% para 10,0% é de 3,5× — ajuda
muito, só não zera.

#### O que ainda pode dar errado no 4d, e não foi medido

1. **Texto de web.** Nenhum domínio do arXiv o representa, e o OpenWebMath é isso.
   Nenhum dado que temos responde, e extrapolar de resumos do arXiv para HTML de
   fórum e nota de aula é troca de distribuição maior que qualquer uma medida aqui.
2. **`stat` foi coletado e MEDIDO em 2026-08-14: não é vizinho próximo.**
   149.461 registros, 2,6% de contaminação (o set mais limpo de todos). Omitindo
   `stat` do treino, o falso positivo nele é **2,9% contra 3,0% dentro do
   domínio — piora de 1,0×**, contra 14,6× do `math`. A 0,9 de limiar, 0,4%.

   **Minha suspeita estava errada e o documento estava certo.** Eu argumentei que
   física estatística e estatística compartilhavam vocabulário demais (função de
   partição, entropia, Ising em `stat.ML`). O vocabulário compartilhado existe;
   não basta para confundir o classificador.

   **Decisão: `stat` NÃO entra no treino.** Com 5 domínios a cota estratificada
   cairia de 75 mil para 60 mil, tirando negativos de `cs` e `math` — que SÃO
   confundíveis — para dar lugar a um que o modelo já trata bem sem ter visto. O
   valor do `stat` foi diagnóstico. Reverter isto exige medir que a diluição
   compensa, o que não foi feito.

   Faltam `eess` e `q-fin`, e a prioridade deles caiu: o único vizinho próximo que
   a suspeita apontou não se confirmou. O
   `harvest_negativos.py` os descarta como "negativos limpos, mais negativo fácil
   não ensina fronteira" — **julgamento sem medição, idêntico em forma ao que fiz
   sobre `math`** e que custou 42,1%. Física estatística e estatística compartilham
   vocabulário (função de partição, entropia, Ising em `stat.ML`). Não afirmo que
   `stat` é próximo; registro que ninguém mediu e que agora há como medir.
3. **A cota de 75 mil descarta 87% do `cs` e do `math`.** Troquei volume por
   equilíbrio com base em medição a 80 mil. Se no tamanho real o `cs` piorar além
   dos 2,2% do proporcional, a cota está apertada demais.

**Recomendação para o 4d:** seguir, com limiar alto (≥0,9) e medindo contaminação
numa amostra da saída filtrada. A amostra é a única coisa que responde a pergunta
do texto de web — todo o resto é extrapolação.

#### ⚠️ Transferência de domínio: o 0,972 não transfere (histórico, pré-`math`)

Deixa-um-domínio-de-fora, treinar sem um domínio e testar nele:

| domínio omitido | FP dentro | FP no domínio omitido | piora |
|---|---|---|---|
| q-bio | 1,9% | **32,9%** | 17× |
| **math** | 2,7% | **42,1%** | **15,3×** |

O `math` é o pior, medido em 100 mil negativos (2026-08-13, com as fatias
2005–2020 já coletadas). Precisão desaba para 0,696, e a curva de limiar não
salva: a 0,999 ainda são **12,8%**.

O significado prático: **sem negativos de `math`, filtrar o OpenWebMath admitiria
~42% de conteúdo matemático como Física** — e o OpenWebMath é feito de matemática.
Corpus contaminado quase pela metade na fatia que mais importa. É o que justifica a
coleta, e o número só existiu depois de ela começar.

**17× mais falsos positivos.** E subir o limiar quase não ajuda: de 0,5 para
0,999 a taxa cai de 32,9% para 10,0% e **estanca** — `modified_huber` satura as
probabilidades, então o limiar tem pouca resolução. O piso de ~10% é estrutural.

> **Resolvido em 2026-08-14.** Estas duas linhas diziam que `math` faltava e que
> o q-bio era "o vizinho mais difícil possível". `math` foi coletado (774.063
> registros) e mostrou-se **pior** que o q-bio: 35,4% contra 31,2% de falso
> positivo como domínio omitido. Os dois estão agora no treino, e o resultado que
> vale está em §resultado final. Mantido aqui porque o caminho até o número
> importa — a afirmação sobre o q-bio era palpite meu, não medição.

### Passos 1–2 — o ΦEmb sobre MiniLM

| | recall@1 | recall@10 | MRR |
|---|---|---|---|
| MiniLM-L6 cru | 0,265 | 0,665 | 0,400 |
| **ΦEmb/MiniLM (pico, passo 2.800)** | **0,322** | **0,804** | **0,477** |
| último passo (3.125) | 0,303 | 0,809 | 0,469 |

O passo 3 pagou na primeira execução: o pico deu MRR 0,477 e o último passo
0,469. Sem guardar o melhor, 0,008 iriam embora.

| Lote | pares/s | negativos por âncora |
|---|---|---|
| 8 (o que o SciBERT aguentava) | 4,1 | 7 |
| **128 (escolhido)** | **16,2** | **127** |

⚠️ **A perda não é comparável entre lotes.** O MiniLM registra ~1,5 contra
0,3–0,5 do SciBERT, e isso não é pior: InfoNCE com 128 negativos tem piso mais
alto que com 8 (ln 128 ≈ 4,85 contra ln 8 ≈ 2,08).

### O portão G1 era julgado por métrica que ele não menciona

O DOC-00 §5 pede **nDCG@10**, eu media recall@1. E o G1.2 pede superar o melhor
embedder **geral** com **≤ 1/10 dos parâmetros** — cláusula relativa ao rival:
vencer o MiniLM de 23M com um modelo de 23M dá razão 1/1 e **não fecha nada**.
Entrou o GTE-large (335M) como genérico forte; contra ele o ΦEmb/MiniLM dá 1/14,6.

A comparação pareada mostrou o que duas proporções soltas descartavam: o que era
empate a n=256 (+0,004 contra ±0,031) virou **vitória sobre o MiniLM com p=0,029**
a n=2.000.

| n | erro padrão | margem mínima detectável |
|---|---|---|
| 256 | ±0,031 | ~0,061 |
| 2.000 | ±0,011 | ~0,022 |

#### O resultado, 2.000 candidatos

| modelo | params | nDCG@10 | recall@1 | recall@10 |
|---|---|---|---|---|
| GTE-large (genérico) | 335M | **0,463** | **0,278** | 0,677 |
| **ΦEmb/MiniLM** | **23M** | 0,458 | 0,254 | **0,700** |
| ΦEmb/SciBERT | 110M | 0,429 | 0,227 | 0,673 |
| MiniLM-L6 (genérico) | 23M | 0,370 | 0,205 | 0,560 |
| PhysBERT | 109M | 0,275 | 0,146 | 0,425 |
| SciBERT | 110M | 0,207 | 0,109 | 0,328 |

**G1.1 ✅** — +0,183 de nDCG@10 sobre o PhysBERT contra limiar de +0,05, pareado
com p=0,0000. Sem ambiguidade.

**G1.2 ❌** — o GTE-large ganha por **0,005** em nDCG@10 e vence o pareado em
recall@1 (205 a 157, p=0,0134). A cláusula de tamanho **fecha** (1/14,8, dentro do
1/10 exigido); é a métrica que não.

Foi para isto que o GTE-large entrou. Com só o MiniLM-L6 de 23M no papel de
"genérico", o G1.2 parecia passar. A correção impediu uma afirmação falsa, e o
custo dela foi descobrir que estamos 0,005 atrás em vez de na frente.

Onde estamos de fato: perdemos o primeiro lugar por 0,005 usando **1/14,8 dos
parâmetros**, e ganhamos em recall@10 (0,700 contra 0,677). O GTE acerta mais na
primeira posição; nós colocamos mais no top-10.

Resultado limpo de passagem: o **ΦEmb/MiniLM de 23M bate o ΦEmb/SciBERT de 110M**
com p=0,0054. O menor com 127 negativos no lote vence o maior com 7 — negativos no
lote são limite de **qualidade** do contrastivo, não só de velocidade, e agora está
medido em vez de citado.

~~O caminho para fechar o G1.2 é lote maior (a GPU tem 8 GB e o lote 128 foi o
teto medido), não modelo maior — o modelo maior já perdeu.~~

⚠️ **Isto foi medido em 2026-08-17 e está errado.** Ver
§"As duas alavancas de escala são planas" abaixo: lote maior foi testado e
**piorou**. A frase ficou aqui riscada em vez de apagada porque previsão errada
apagada é previsão que ninguém aprende a não repetir.

### As duas alavancas de escala são planas

Duas hipóteses de escala, testadas de forma independente, mesma base e mesmo
protocolo de 2.000 candidatos. As duas falharam:

| variação | nDCG@10 | contra o campeão | McNemar |
|---|---|---|---|
| **campeão: 400 mil pares, 127 neg** | **0,4579** | — | — |
| 400 mil pares, **511 neg** (GradCache) | 0,4486 | −0,0093 | p=0,636, empate |
| **1,5 M pares**, 127 neg | 0,4520 | −0,0059 | p=0,950, empate |

Nenhuma das duas move a agulha, e as duas nominalmente **pioram**. Os testes
pareados dizem "empate" nos dois casos, então o enunciado honesto não é "piorou":
é **não há ganho detectável**, com 218 e 256 discordantes.

**Sobre os negativos.** 511 contra 127 é a faixa alta da literatura contra a
média, e ainda assim nada. Isso não contradiz o achado de que 127 > 7 — contradiz
a extrapolação de que mais é sempre melhor. A curva satura entre 127 e 511, não
entre 7 e 127.

**Sobre os dados.** O treino de 1,5 M foi interrompido no passo 4.500 de 11.719
(38%), por platô medido, não por falha: os ganhos aconteceram até o passo 2.000, e
de 2.500 a 4.500 — 256 mil pares, metade deles inéditos para o run de 400 mil — o
nDCG@10 oscilou entre 0,528 e 0,542 sem tendência (medido entre 1.000 candidatos,
a avaliação interna do treino). No passo 4.200, com 537.600 pares vistos, MRR e
recall@1 estavam empatados com o campeão, que viu 358.400.

A ressalva de honestidade: 38% não é 100%. O que está medido é que **o pico deste
run** (passo 4.000) é indistinguível do campeão. Não está medido o que 1,5 M
pares completos fariam — mas 2.000 passos de platô é a evidência que justificou
trocar 13,2 h de treino por 1 h de avaliador.

**O que isto custou e o que compra.** Zero dólar de GPU, e elimina as duas
respostas mais baratas para o G1.2. O que resta não testado: base maior (o
ΦEnc-150M do DOC-07, US$ 25–90 alugado) ou supervisão diferente do par de citação.
As duas custam mais que zero, e são decisão do dono do projeto.

### Parâmetros do treino novo, medidos antes de lançar

| Lote | pares/s | negativos por âncora |
|---|---|---|
| 8 (o que o SciBERT aguentava) | 4,1 | 7 |
| 32 | 11,6 | 31 |
| **128 (escolhido)** | **16,2** | **127** |

Negativos no lote são o limite de **qualidade** do contrastivo, não só de
velocidade — 127 está na faixa de 64–256 da literatura, e é a metade do portão
T1 que faltava atacar. Mesmos 400 mil pares do treino anterior de propósito: a
comparação isola a mudança de base e de lote.

⚠️ **A perda não é comparável entre lotes.** O MiniLM registra ~1,5 contra
0,3–0,5 do SciBERT, e isso não é pior: InfoNCE com 128 negativos tem piso mais
alto que com 8 (ln 128 ≈ 4,85 contra ln 8 ≈ 2,08). Comparar perdas de lotes
diferentes é erro de leitura.

### Por que aumentar o conjunto de avaliação não bastava

| n | erro padrão | margem mínima detectável |
|---|---|---|
| 256 | ±0,031 | ~0,061 |
| 2.000 | ±0,011 | ~0,022 |
| 4.000 | ±0,008 | ~0,015 |

A margem entre ΦEmb e MiniLM era **0,004**. Nem com 4.000 candidatos ela sairia
do ruído. O que resolve é comparação **pareada**: os modelos são medidos nos
mesmos itens, e só os **discordantes** informam sobre a diferença. Placar de 32 a
8 em 40 discordantes é evidência que o teste não pareado descarta.

## O que fazer a seguir, em ordem

1. ~~Negativos de `math`~~ — ✅ 774.063 registros, 22 fatias, zero falhas
2. ~~Retreinar `is_physics` e medir transferência~~ — ✅ ver §resultado final
3. ~~**4d · OpenWebMath filtrado**~~ — ✅ 860.521 documentos, 2,62 B tokens, zero
   falhas, 114 de 114 unidades. Contaminação de química ~2,2% visível na
   distribuição de domínios. **peS2o não iniciado** (42,7 h medidas).
4. ~~**Medir se `stat` é vizinho próximo**~~ — ✅ **não é** (1,0×). A suspeita era
   minha, o documento estava certo. `math` segue o pior (42,1% de FP).
5. ~~**Decidir sobre o bulk pago do arXiv** — US$ 100–180.~~ — ⚠️ **vencido pelo
   [ADR-0002](docs/adr/ADR-0002-fonte-latex-para-o-phienc.md).** Duas coisas
   estavam erradas: não é pré-requisito (o RedPajama-arXiv tem ambiente de equação
   em 84,9% e estava no disco), e a cotação nunca foi US$ 100–180 — o bucket é
   *requester pays* e o fonte inteiro para fora da AWS passa de **US$ 400**. A
   medição de degradação (16,6%, IC [12,9%–20,8%]) continua válida e é o que
   justificaria comprar; a decisão segue aberta, com o preço certo — e filtrar
   dentro da AWS, baixando só o `.tex`, custaria dezenas de dólares (ADR-0002).
6. ~~**4b · RedPajama filtrado pelo spine**~~ — ✅ 835.379 documentos,
   42.145.866.036 caracteres = **10,54 B tokens** (contagem exata; o estimado era
   10,56 B ±4%). Com o OpenWebMath, o corpus é **13,15 B tokens**.
7. **Fechar o G1.2** — ⚠️ as duas rotas baratas estão **descartadas por medição**:
   lote maior piorou (0,4486) e mais dados empataram (0,4520), ver §"As duas
   alavancas de escala são planas". O que resta pede dinheiro: base maior
   (ΦEnc-150M, US$ 25–90 alugado) ou supervisão diferente do par de citação. ~~A
   decisão é do dono do projeto, e é a primeira do projeto que não tem versão de
   custo zero.~~

   ⚠️ **Essa última frase deixou de valer em 2026-09-06**, e vale registrar por
   quê: a auditoria de amostragem abriu uma rota de custo zero que era invisível
   antes — treinar com os MESMOS 400 mil pares, sorteados, dá 191.300 documentos
   citados distintos em vez de 17.844. Mesma GPU, mesmo tempo, 10,7× mais
   diversidade. Foi feito: ver as seções da T1a com pares sorteados, a partir de
   2026-09-07.

   Duas rotas caras foram descartadas por medição, e isso foi lido como "não há
   rota barata" quando o certo era "não há rota barata **entre as que eu havia
   pensado**". A terceira apareceu de um defeito, não de uma ideia.
8. ~~**Fechar o G1.5**~~ — 🟡 metade fechada, ver §"G1.5 — o corpus por um hash".
   O que falta é capturar parâmetros na execução em vez de reconstruí-los, e isso
   se resolve etapa por etapa, de graça, quando cada uma rodar de novo.
9. **`verify/sandbox`** (DOC-10 §3.6) — o sexto verificador. Depende de gVisor
   ou Firecracker; `exec()` com builtins restritos está descartado no próprio
   documento como trivialmente evadível, então não há atalho local.

### A fatiagem do `math`, e por que ela existe

O set inteiro **não coleta**: o arXiv não monta o conjunto de resultados dentro do
timeout dele. Medido em 2026-08-13, com o endpoint saudável (`Identify` 0,3 s):

| requisição | |
|---|---|
| set inteiro | 503 após 183 s — dez tentativas, zero registros |
| fatia de 5 anos | 503 após 183 s |
| **fatia de 1 ano** | **200 após 56 s** |
| fatia de 1 mês | 200 após 40 s |

São 22 fatias, de `earliestDatestamp` = 2005-09-16 (lido do `Identify`) até hoje.
Manifesto por fatia: se 2019 cair, 2005–2018 não são refeitos.

⚠️ `from`/`until` filtram por **datestamp** — quando o metadado foi alterado — não
pela data de submissão. Não abre lacuna (cada registro tem um datestamp só, e
fatias contíguas particionam o set), mas **carrega a distribuição para o fim**: todo
paper já revisado migra para uma fatia recente. Extrapolar o total das fatias
antigas subestima muito.

E o `completeListSize` **não vem** do arXiv, então não há total declarado — nem
para progresso, nem para conferir completude. O sinal de fim é o do protocolo:
`resumptionToken` ausente na última página.

Dívidas registradas, nenhuma bloqueante:

- `PHYSICS_PREFIXES` (`normalize/spine.py`) não tem os arquivos legados
  (`adap-org`, `chao-dyn`, `patt-sol`, `solv-int`, `acc-phys`, `atom-ph`,
  `chem-ph`, `plasm-ph`, `supr-con`). Medido: custou **zero** até agora, porque o
  arXiv retroagiu cross-list atual em todos os 5.478 papers legados do spine. O
  rótulo do `is_physics` não depende dela de propósito.
- `montar_documento` não avalia condicionais (`\if…\else`) nem `\includeonly`.
  Ambos erram para o lado de incluir mais, o que **infla** a fonte — direção
  conservadora para a decisão de gastar.

O subscrito LaTeX saiu desta lista: está feito em `db637ed`, com o raciocínio
registrado abaixo.

## Achados desta sessão que alteraram documentos

| Achado | Impacto | Registrado em |
|---|---|---|
| Endpoint OAI do arXiv mudou | `export.arxiv.org` dá 301 | DOC-02 §3.1 |
| Set `physics` filtra no servidor | 1,2 M em vez de 2,7 M | DOC-02 §3.1 |
| Tabela mestra ocupa ~700 MB, não 150 GB | Cabe em disco comum | DOC-02 §3.1 |
| `primary_location` exclui publicados | Perderia 1,44 M revisados por pares | DOC-02 |
| Chave de junção não está em `ids.arxiv` | 1,5% vs 98,5% de cobertura | `openalex.py` |
| IDs antigos truncados por regex | 41,5% do acervo | teste de regressão |
| **OpenAlex passou a cobrar** | 18 dias grátis ou US$ 1,83 | DOC-02 §3.1 |
| Licenças: 45,9% redistribuível em 2024 | Dimensiona o `PhysCorpus-Open` | ADR-0001 §4 |
| Precisão float64 no verificador | Reprovava toda resposta correta | `numeric.py` |

## Achados de 2026-08-06

| Achado | Impacto | Registrado em |
|---|---|---|
| `.gitignore` sem barra inicial | `corpus/` casava em qualquer nível e engoliu `src/phifm/corpus/` inteiro; `models/` e `checkpoints/` tinham o mesmo defeito | `.gitignore` |
| `SIGALRM` não existe no Windows | O `AttributeError` era engolido pelo `except` de `parse()`, **nenhuma** expressão parseava e o barramento devolvia `INCONCLUSIVE` em tudo | `symbolic.py` |
| `split_symbols` parte identificadores | `hbar → a*b*h*r`, `eps → e*p*s`, `kB → B*k`. Passava porque os dois lados sofriam a mesma mutilação | `symbolic.py` |
| Namespace do SymPy colide com Física | `E` era o número de Euler, `Q`/`N` eram objetos do SymPy, `gamma`/`beta` eram funções especiais | `symbolic.py` |
| `"_" in s` roteava para o LaTeX | `q*E_campo` virava `E_{c}` silenciosamente | `symbolic.py` |
| Termo dominante inverte no infinito | Perto de ponto finito domina a menor potência; no infinito, a maior | `limits.py` |
| **Nada carregava o `.env`** | `base.py` documentava `PHIFM_CONTACT` vindo do `.env`, os coletores liam `os.environ` e não havia carregador — a coleta sairia como `phifm-corpus@localhost`, anônima na prática, sem aviso | `core/env.py` |
| Suspensão do Windows | Equivalente do `caffeinate`: sem `SetThreadExecutionState`, o SO suspende um processo que só fala com a rede | `core/sistema.py` |
| **`Start-Process` não desacopla** | Processo criado por shell entra no job object dele e morre com ele. A 1ª coleta durou 8 min 40 s e morreu **sem traceback**. `Win32_Process.Create` por WMI escapa | `run_harvest.ps1` |
| Layout do snapshot do OpenAlex mudou | `data/works/` → `data/parquet/works/`; 330 GB/250 M obras → **725 GB/510 M** | `openalex_snapshot.py` |
| Snapshot: ~2 h era otimista | Medido **5,6 h** e 155 GB (21% dos bytes, por poda de colunas). Empata com a rota paga em tempo e ganha no custo — mas a margem é comparável, não de ordem de grandeza | `openalex_snapshot.py` |
| `publication_date` é `date` no parquet | Pela API é texto, e o `SCHEMA` compartilhado diz `Utf8`. O polars abortava o `DataFrame` inteiro. **O teste de fumaça não pegou porque as 2 partições sorteadas tinham 0 obras do arXiv — o caminho de escrita nunca rodou** | `test_snapshot_tipos.py` |
| Pool de conexões do `requests` é 10 | Com 16 threads em `prebuscar`, 6 conexões eram descartadas por faixa, cada uma custando um aperto de mão TCP+TLS novo — a latência que a paralelização eliminava, de volta pela porta dos fundos | `openalex_snapshot.py` |
| **Subscrito nomeado virava produto** | `E_{cin}` → `E_{c*(i*n)}`, com `i` e `n` vazando como grandezas livres. E como produto comuta, `\rho_{xy}` e `\rho_{yx}` colapsavam no **mesmo símbolo** | `core/latex/subscritos.py` |
| `v_{0}` e `v_0` eram símbolos diferentes | A forma com chaves não casava com `INEQUIVOCOS`, então a tabela de dimensões era ignorada em silêncio para a notação mais comum | `core/latex/subscritos.py` |

### Subscrito nomeado: o que o commit não conta

`db637ed` traz esta correção, mas a mensagem dele descreve o trabalho anterior
no `symbolic.py` (timeout no Windows, `split_symbols`, namespace `_FISICA`).
Optou-se por não reescrever o histórico, então o raciocínio fica aqui.

**A gravidade não é o subscrito ilegível, é o colapso.** Produto comuta, nome
não. `\rho_{xy}` e `\rho_{yx}` viravam o mesmo símbolo — e resistividade Hall é
antissimétrica (ρ_xy = −ρ_yx). O mesmo para `g_{\mu\nu}` contra `g_{\nu\mu}`.
Ou seja: o parser executava por baixo exatamente a transformação que o DOC-03
§3.2 lista como **rejeitada** — "Normalizar posição de índices" — e que o
canonicalizador se recusa a fazer de propósito. O tratamento preserva a ordem
escrita dos índices, o que é o que separa `g_mu_nu` de `g_nu_mu`.

**Por que a correção ficou em duas camadas, e não só na ingestão.** A
normalização em si é de ingestão (DOC-03 §3), e é lá que mora: produz o
identificador canônico e o mapa de volta ao LaTeX do autor, que é o que
popula o `context["dimensions"]`. Mas `verify/symbolic.parse` aplica **a mesma
função** — importada, não copiada — porque quatro dos cinco consumidores do
barramento (rollout de RLVR, gabarito de benchmark, admissão de sintético e
auto-checagem em inferência) entregam LaTeX que nunca passou pelo pipeline do
DOC-03. Só o filtro de dados passa. Normalizar apenas na ingestão deixaria sem
proteção justamente o RLVR, onde símbolo trocado vira gradiente.

**Achatar sozinho pioraria.** `parse_latex('E_cin')` devolve `E_{c}*(i*n)`, o
que colapsa `E_cin` com `E_cal` em `E_{c}`. Por isso o identificador é trocado
por marcador de subscrito numérico antes do parse — a única forma que o ANTLR
atravessa intacta — e a troca é desfeita nos símbolos depois.

**Fica de fora, declarado no módulo:** índice contravariante (`T^{\mu}_{\nu}`,
que o ANTLR já lia como `T**mu`, **descartando** o subscrito, antes desta
mudança); subscrito com operador (`k_{n+1}`); e `\mathbf`, que o DOC-03 §3.2
trata como semântico e não tipográfico. Corrigir o índice contravariante exige
representar tensor com índices no schema — decisão de dados, não de parser.

## Onde está cada coisa

## Tabela mestra construída — 2026-08-07

```bash
PYTHONPATH=src .venv/Scripts/python.exe scripts/build_spine.py \
    --arxiv data/raw/arxiv_metadata --openalex data/raw/openalex_snapshot
```

| | |
|---|---|
| Registros únicos | **1.595.422** · 0,0% de duplicação por retomada |
| Revisados por pares | 740.823 (46,4%) |
| **Redistribuível** (`train_open`) | **235.795 (14,8%)** — dimensiona o `PhysCorpus-Open`; com o resolvedor de licenças corrigido e reaplicado em 2026-12-23, 237.455 (14,9%) |
| OpenAlex casado | 257.321, com a coleta em curso |

A fração publicável depende fortemente da época, confirmando o ADR-0001 §4:
**0,0% aberto até 2004**, 36,2% em 2020–2024, **48,8% em 2025–2029**.

Previsão de tamanho do DOC-02 §3.1 confirmada: **422 bytes/registro** brutos
contra 516–686 previstos (*corrigido em 2026-12-27*: são 442 bytes/registro brutos em MB decimais; os 422 saíram de MiB lidos como MB).

## Onde está cada coisa

| | Local | Drive | GitHub |
|---|---|---|---|
| Código, docs, testes | ✅ | ✅ | ✅ desde 2026-08-07 — `src/phifm/corpus/` estava fora, ver achados |
| Manifestos | ✅ | ✅ | ✅ |
| Coletas brutas (285 MB) | ✅ | ✅ | ❌ por decisão |
| Tabela mestra consolidada (150 MB) | ✅ | ✅ | ❌ |
| Classificador (59 MB) | ✅ | ✅ | ❌ |
| `.env` | ✅ | ❌ | ❌ recriar |

## Histórico reescrito em 2026-08-07

O `model.pkl` de 56 MB saiu do histórico com `git-filter-repo --path models
--invert-paths`, seguido de force-push. Resultado local: `.git` de **30 MB para
492 KB**, e um clone novo do GitHub traz **463 KB** com os 38 commits
preservados. Cópia de segurança em bundle foi feita antes.

### ⚠️ O force-push NÃO apaga o blob do GitHub

Isto precisa ficar registrado, porque é contraintuitivo e a documentação do
`filter-repo` não enfatiza:

```
$ gh api "repos/sanchezVB/LLM_F-sica/contents/models/subfield-clf/model.pkl?ref=b18743d"
AINDA LÁ: 58.594.000 bytes
```

Os commits antigos ficam **inalcançáveis, não apagados**. O GitHub continua
servindo qualquer um deles por SHA direto até rodar a coleta de lixo dele, e
isso não é acionável pelo lado de cá — só por **pedido ao GitHub Support**. O
tamanho que a API reporta para o repositório segue em ~30 MB por essa razão.

Consequência prática: quem clonar recebe 463 KB, que era o objetivo. Quem tiver
o SHA antigo ainda baixa o blob. Como o arquivo é um classificador treinado e
não um segredo, isso é higiene, não incidente — mas se algum dia entrar uma
credencial no histórico, **force-push não basta**: tem de rotacionar a
credencial e abrir chamado.

### Armadilha ao redor: `git fetch` traz o lixo de volta

Entre o `filter-repo` e o push eu rodei `git fetch origin` para conferir o que
seria substituído. O `.git` voltou de 492 KB para 30 MB na hora, porque o
remoto ainda anunciava a história antiga. Resolvido com:

```bash
git reflog expire --expire=now --all && git gc --prune=now --aggressive
```

Vale para qualquer clone que ainda tenha a história velha: não basta puxar, tem
de expirar o reflog e podar.
