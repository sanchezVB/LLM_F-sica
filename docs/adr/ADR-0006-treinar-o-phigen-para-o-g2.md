# ADR-0006 — O ΦGen deve ser treinado agora, para o portão G2? E dá para fazê-lo sem custo?

**Status:** **Aceito (2026-12-21), opção A.** Decisão do dono do projeto (DOC-12 §3.7.4 item 36). Proposto em 2026-11-18; corrigido em 2026-12-01 e em 2026-12-21 (itens 33 a 35 e 37).
**Contexto:** [DOC-12 §3.7](../03-evaluation/DOC-12-harness-protocolo-estatistico.md) (a regra do G2 e os itens 20–37 do §3.7.4), [DOC-07 §5](../02-models/DOC-07-familia-de-modelos.md) (o ΦGen), [DOC-08 §5](../02-models/DOC-08-pretraining-cpt.md) (a receita do CPT), [DOC-17 §2 e §7](../05-governance/DOC-17-orcamento-cronograma.md) e [DOC-17A](../05-governance/DOC-17A-orcamento-gpu-runpod.md) (custos), [DOC-19 §2 e §8](../05-governance/DOC-19-riscos-validade-cientifica.md) (riscos), [ADR-0001 §7](ADR-0001-decisoes-stage-gate-0.md), [ADR-0003](ADR-0003-phienc-do-zero-ou-cpt.md) e [ADR-0004](ADR-0004-phigen-para-o-assistente.md).
**É** o ADR que o DOC-12 §3.7.10 exige antes do Tier 2 ("O Tier 2 não começa sem um ADR que o autorize ou que revise o G1"). **Não revisa** a regra do G2.

---

## 1. A pergunta

O portão G2 está pronto: a regra foi congelada antes de qualquer treino, e a Qwen3-1.7B-Base e a Qwen3-8B-Base foram medidas por inteiro. Falta o ΦGen, o pré-treino continuado (CPT) de uma dessas bases em Física. O ADR-0004 decidiu que o ΦGen não se treina por causa do assistente; se for treinado, é pela pergunta do G2: raciocínio em Física sem a fonte no prompt.

**Vale treinar o ΦGen agora para tentar o G2? E, como o dono perguntou, dá para treinar sem custo?**

---

## 2. A evidência

### 2.1 O que o G2 exige, medido nas bases

| | Qwen3-1.7B-Base | Qwen3-8B-Base |
|---|---|---|
| G2.1, avg@k: UGPhysics · OlympiadBench · PHYBench · SciBench | 10,0 · 4,3 · 0,1 · 10,6 | 17,8 · 12,3 · 1,1 · 25,3 |
| **Macro de Física** (média simples dos 4) | **~6,3** | **~14,1** |
| G2.3: MMLU sem física · IFEval · EvalPlus | 62,72% · 35,28% · 52,49% | 76,56% · 54,57% · 64,06% |

- **A barra do G2.1.** Para passar com 80% de chance, o ΦGen precisa de **+11,3 a +12,6 pontos de ganho efetivo no macro** sobre a própria base, conforme o cenário (DOC-12 §3.7.4 itens 32, 33, 35 e 37): +11,3 e +11,4 com o ganho uniforme, simulado sem as marcas de memorização nova; com o ganho concentrado em 30% dos itens e as marcas ao acaso, +12,2 na 1,7B e +12,6 na 8B (+12,2 e +12,1 sem as marcas). Se as marcas caírem 3× mais nos itens que ganham, outra hipótese, a barra sobe para **+14,0 a +14,1** com a lista híbrida em vigor (item 35). Com ~+12, a 1,7B teria de ir de ~6,3 a ~18,3, e a 8B de ~14,1 a ~26. *(Faixa corrigida em 2026-12-21: a de 2026-12-01 ia até +13,5, o número de uma amostra por item no ΦGen, que a regra não usa.)*
- **A escala dessa barra.** Qualquer ponto da faixa é mais do que toda a distância entre as duas bases (~7,9 pontos), que vem de ~4,8× mais parâmetros com o mesmo pré-treino de 36 T fichas. O ΦGen-1,7B teria de superar a 8B-base.
- **E sem perder o resto.** Não-inferioridade de 2 pontos no MMLU; o EvalPlus e o IFEval desclassificam se Δ̂ < −2 com o IC inteiro abaixo de 0 (§3.7.7). E sem memorização nova (condição 3, com a lista híbrida da emenda 4).

### 2.2 O que a literatura mostra

Fontes primárias, lidas em 2026-11-18 por um agente de pesquisa, conferidas na fonte em 2026-12-01 e de novo numa revisão adversarial em 2026-12-21, quando esta seção foi reescrita (DOC-12 §3.7.4 item 34). As notas são as dos próprios artigos, em protocolos diferentes do G2, e quase todas são de matemática, não de Física: servem de indicação da ordem de grandeza, não de previsão. As fichas são as consumidas no treino; as únicas vão entre parênteses quando o artigo as dá.

| Treino | Base (MATH antes) | Fichas | Ganho |
|---|---|---|---|
| Minerva (arXiv 2206.14858) | PaLM 8B (1,5) · 62B (4,4) · 540B (8,8) | 164 B · 109 B · 26 B (38,5 B únicas, 21 B delas de arXiv) | MATH **+12,6** · **+23,2** · **+24,8** |
| Llemma 7B (arXiv 2310.10631) | Code Llama 7B (4,5) | 200 B (55 B únicas, 29 B delas de arXiv) | MATH 4,5 → 18,0 (**+13,5**) |
| InternLM2-Math-7B (arXiv 2402.06332) | InternLM2-7B (8,6) | 125 B (31,2 B únicas) | MATH 8,6 → 21,5 (**+12,9**) |
| Rho-1 (arXiv 2404.07965) | Mistral-7B (11,6) · TinyLlama-1.1B (3,2) | 15 B de OpenWebMath | CPT comum: MATH **+10,6** · **−0,8**. Com a perda só nas fichas que o método escolhe (10,5 B e 9 B): **+19,4** · **+10,8** |
| MegaMath (arXiv 2504.02807) | Llama-3.2-1B (4,6) · Llama-3.2-3B (9,2) | 100 B · 50 B | MATH **+4,9** · **+15,9** |
| MathCoder2 (arXiv 2410.08196) | Mistral-7B (13,1) · Llama-3-8B (21,4) · **DeepSeekMath-7B (36,2)** | ~58 B (19,2 B, 3 épocas) | MATH **+23,6** · **+17,0** · **+2,4** |
| Llama-3-SynE (arXiv 2407.18743) | Llama-3-8B (16,2) | ~100 B, ~8 B deles de matemática e 1,5 B de pares sintéticos de pergunta e resposta, num CPT de adaptação ao chinês | MATH **+12,0**; GaoKao de química e de biologia **+18,4** e **+25,7**; SciEval de Física +6,7; MMLU −1,4 |
| DeepSeekMath 7B (arXiv 2402.03300) | DeepSeek-Coder-v1.5 7B (12,5) | 500 B (10% de arXiv) | MATH **+23,7**, aproximado: as duas notas vêm de tabelas diferentes |
| Qwen2-Math (arXiv 2409.12122) | Qwen2 1.5B (21,7) · 7B (44,2) · 72B (51,1) | corpus de ~700 B | MATH **+22,7** · **+6,2** · **+9,4**; no GaoKao Math Cloze, em chinês, **+11,0** e **+17,0** na 7B e na 72B. Aproximados: o CPT parte de checkpoints intermediários da Qwen2 |
| Qwen2.5-Math (arXiv 2409.12122) | Qwen2.5 1.5B (35,0) · 7B (49,8) · 72B (62,1) | corpus de mais de 1 T, com sintéticos | MATH **+14,8** · **+5,6** · **+4,7**, aproximados: as bases vêm de outro relatório (arXiv 2412.15115), no mesmo 4-shot |
| **Só arXiv** (DeepSeekMath, Tab. 8) | DeepSeek-Coder-v1.5 7B (12,5) | 40 B | MATH **−1,0** e **−1,4**; nos outros 7 testes da tabela, de −8,0 (CMATH) a +9,4 (SAT, que tem 32 questões: +9,4 são 3 delas). Na 1,3B, MATH +0,3 e +0,4, e a maior parte dos outros testes caiu, até −15,6 (Gaokao-MathQA) |
| MathPile (arXiv 2312.17120) | Mistral-7B (10,1) | 0,18–4 B | MATH de **−2,6** (o arXiv sozinho, 0,38 B) a **+2,0** (os livros, 0,56 B); nos outros 5 testes de matemática, de −5,5 a +9,1 |
| OctoThinker (arXiv 2506.20512): meio-treino, não só CPT | Llama-3.2-1B (4,3) · Llama-3.2-3B (8,2) · Llama-3.1-8B (21,4) | 200 B, 72,5% de web de matemática reescrita por LLM, e 20 B de decaimento com 30% de QA | OlympiadBench de matemática **+2,1 a +4,6** · **+1,3 a +2,7** · **+1,2 a +8,3** (só a fase de 200 B: +2,1 · +1,3 · +6,2); MATH de +13,9 a +25,6 |
| OmniScience (arXiv 2503.17604) | Llama 3.1 70B (41,4) | 35 B de literatura científica, e depois uma destilação de ~1.000 exemplos | GPQA-Diamond 0,58 → 0,72 (**+14**) contra a mesma destilação sem o CPT; uma medida por braço, e a base não é avaliada depois do CPT |
| MAmmoTH2-8B (arXiv 2405.03548): **pares de pergunta e resposta**, não CPT | Llama-3-8B (21,3) | ~5 B (10 M pares) | TheoremQA **+12,1** (a fonte imprime +12,2), GPQA **+8,0** |

O que essas linhas dizem juntas:
- **Os ganhos de +10 ou mais no MATH vieram de bases com MATH de 1,5 a 35,0 antes do CPT**, com 15 B a mais de 1 T fichas de matemática: web, código, livros, arXiv e sintéticos. Nas bases de ~1B, nem sempre: a MegaMath-1B ganhou +4,9 com 100 B, e o CPT comum do Rho-1 na TinyLlama, −0,8 com 15 B; com a perda só nas fichas que o método escolhe (9 B), a mesma TinyLlama ganhou +10,8.
- **Sobre bases com MATH ≥ 36, o MATH subiu de +2,4 a +9,4** nos casos que achamos: a DeepSeekMath-7B, com o corpus que deu +17,0 na Llama-3-8B; a Qwen2-7B e a 72B; a Qwen2.5-7B e a 72B. O corte de 36 é nosso: a Qwen2.5-1.5B, com 35,0, ganhou +14,8. E, num teste de matemática em chinês, a Qwen2-Math passou de +10 sobre bases fortes (GaoKao Math Cloze: +11,0 na 7B e +17,0 na 72B); a outra prova do GaoKao deu +5,7 e −3,1, e os outros testes da tabela, fora o MATH, de −3,1 a +6,5. No Minerva, o padrão aparece fora do MATH: no MMLU-STEM, a 540B, a mais forte e a que treinou menos (26 B), subiu +5,2, contra +13,6 e +14,8 da 8B e da 62B.
- **A Qwen3 é forte em matemática e tem notas baixas nos testes do G2.** A Qwen3-1.7B-Base faz 43,5 no MATH, abaixo da Qwen2.5-Math-1.5B (49,8). A 8B-Base faz 60,8 (arXiv 2505.09388), acima da Qwen2.5-Math-7B (55,4), que é especializada. No macro de Física do G2, as duas fazem ~6,3 e ~14,1. Não medimos outra base no protocolo do G2, e nenhum número de lá se compara aos dos artigos: não sabemos se essas notas são fracas para estes testes (*corrigido em 2026-12-21, DOC-12 item 37*). O padrão "base forte ganha pouco" foi medido em bases fortes no próprio teste; se ele vale aqui, não sabemos.
- **CPT só em arXiv mexeu pouco, com sinal misto.** No DeepSeekMath, 40 B fichas numa 7B tiraram 1,0 e 1,4 do MATH e baixaram o GSM8K, o MMLU-STEM e o CMATH; o OCW e o Gaokao-MathQA subiram de +0,4 a +4,5, e o SAT, 2 e 3 questões de 32 (+6,3 e +9,4). Na 1,3B, o MATH subiu 0,3 e 0,4, e a maior parte dos outros testes caiu, até −15,6 no Gaokao-MathQA. Os autores concluem que o arXiv "parece ineficaz" e avisam que a conclusão tem limites: não estudaram o arXiv misturado a outros dados, nem modelos maiores. No MathPile, o arXiv sozinho (0,38 B) tirou 2,6 do MATH. Ao mesmo tempo, o arXiv foi boa parte das misturas que deram certo (21 B das 38,5 B do Minerva, 29 B das 55 B do Llemma, 10% das 500 B do DeepSeekMath), e quanto ele contribuiu não foi medido.
- **O corpus que o projeto tem é quase todo de artigos (93%):** ~21,7 B fichas de LaTeX do arXiv (10,54 B do RedPajama e 11,2 B de math e cs) e 14,6 B do peS2o. O resto são 2,62 B de OpenWebMath, o tipo de dado do CPT comum do Rho-1. Tudo estimado por caracteres (§2.4, trava 5).
- **Com poucas fichas, pouco, e com sinal incerto.** No MathPile, com até 4 B, o MATH foi de −2,6 a +2,0, e os outros testes de matemática de −5,5 a +9,1; os autores leem a tabela como melhora geral. No CPT de matemática da Llama-2-7B (arXiv 2405.09673, Tab. S3 e Fig. 1C), o GSM8K do ajuste completo ficou 0,7 a 2,0 pontos acima da base (0,145) até 2 B fichas e subiu a partir de 4 B (0,224; 0,293 aos 20 B). É um experimento só, e o artigo não separa o número de fichas do aquecimento da LR (~0,8 B): as corridas de até 1 B quase não treinam na LR de pico.
- **A matemática transfere pouco para a Física.** No UGPhysics, a Qwen2.5-Math-7B-Instruct faz 22,69 contra 22,55 da Qwen2.5-7B-Instruct (+0,14), e o par de 72B, 39,52 contra 36,22 (+3,3) (arXiv 2502.00334, Tab. 5). Na mesma tabela, a OpenMath2, ajustada só em matemática, fica 3,4 abaixo da Llama-3.1-8B-Instruct (9,05 contra 12,45) e 6,4 abaixo na 70B (21,30 contra 27,68), mas os pares têm pós-treinos diferentes. São modelos de instrução. Os autores escrevem que o treino em matemática rende "ganhos marginais" em Física, e que o treino precisa de conteúdo de Física.
- **Em olimpíada de matemática, a OctoThinker moveu o OlympiadBench de +1,2 a +8,3 pontos**, com ~220 B fichas sobre bases Llama fracas em matemática. É meio-treino: a fase de 200 B, quase toda de web de matemática reescrita por LLM, deu +6,2 na 8B, e o decaimento com QA destilada levou a +8,3. O MATH subiu de +13,9 a +25,6. No MMLU-STEM, a 1B, que parte abaixo do acaso (19,90 com quatro alternativas), subiu de +15,7 a +18,7, e parte disso pode ser aprender o formato; a 3B, de +7,7 (só a fase de 200 B) a +11,1; a 8B, de +7,6 a +9,9.
- **CPT de ciência mexe pouco nos testes de conhecimento.** No AstroLLaMA (arXiv 2409.19750, predição de fichas do modelo base), a Llama-3-8B foi de −0,1 a +0,3, e a 70B, +2,1; as duas 7B antigas, de outro grupo, com LoRA ou com dados de diálogo, −7,0 e −7,8. O SciLitLLM sobre a Qwen2.5-7B (arXiv 2408.15545) foi de +2,1 a +3,0 por benchmark.
- **Em ciência, achamos três casos acima de +10, e nenhum se compara ao G2.** No OmniScience, numa 70B, o CPT de 35 B fichas de literatura científica, o tipo de corpus da opção C, somou 14 pontos no GPQA-Diamond (0,58 → 0,72) a uma mesma destilação de ~1.000 exemplos. É uma medida por braço, sem IC, e o artigo não avalia a base depois do CPT. O que ele isola é o efeito do CPT, não o da destilação. Na Llama-3-SynE, o GaoKao de química e de biologia subiu +18,4 e +25,7, em chinês, num CPT de adaptação ao chinês com 1,5 B fichas de pares sintéticos de pergunta e resposta (241.516 deles de Física), e o SciEval de Física, +6,7; os autores dizem que os sintéticos são muito eficazes no raciocínio científico, o que põe este caso mais perto da opção D que da C. No OCWCourses do Minerva (272 problemas de graduação, entre eles química, astronomia, equações diferenciais, dinâmica e relatividade especial), o CPT deu +6,2, +7,0 e +10,5 na 8B, na 62B e na 540B.
- **Pares de pergunta e resposta renderam muito.** O MAmmoTH2, com ~5 B fichas de pares tirados da web, leva a Llama-3-8B de 20,1 a 32,2 no TheoremQA e de 27,2 a 35,2 no GPQA.
- **Esquecimento.** No CPT de Ibrahim et al. (arXiv 2403.08763; 10B parâmetros, Pile → SlimPajama, LR reaquecida e redecaída), a média de tarefas subiu de 43,45 para 47,53 sem replay e 47,68 com 5%, e a perda na Pile foi de 1,75 para 1,98 sem replay e 1,79 com. É uma mudança de distribuição fraca, não um domínio estreito. A Llama-3-SynE perde 1,4 no MMLU e no MBPP, o que os autores atribuem à adaptação ao chinês. A TinyLlama, com 5 B fichas e LR fixa, cai de 13,4 para 4,6 e 6,8 no MBPP (mesmo artigo, Tab. 7). A margem do G2.3 é de 2 pontos.
- **LoRA.** Em CPT, o LoRA aprende bem menos que o ajuste completo: no GSM8K, 0,202 (r=256) contra 0,293 aos 20 B fichas, e o r=16 fica entre 0,152 e 0,165 em toda a faixa (arXiv 2405.09673).
- **Não achamos CPT publicado com o antes e o depois nos quatro benchmarks do G2.1**, nem números publicados das duas bases Qwen3 neles. O mais perto é o SciGLM, que é ajuste por instruções: na ChatGLM3-6B-Base, ele leva o SciBench de 2,40 a 3,77 e derruba o MBPP de 55,8 para 45,0 (arXiv 2401.07950); na 32B, o SciBench vai de 4,29 a 5,15, e o MBPP, de 58,2 a 56,6.

### 2.3 O que a computação gratuita compra

O plano do repositório é um CPT de **15 B fichas** na 1,7B (ajuste completo, ~24 GB de memória, ~84 h de uma H100, US$ 120–240) e de 20 B na 8B (~128 GB, US$ 850–1.700), precedido de uma varredura obrigatória de 4 LRs de ~1 B fichas cada (DOC-07 §5.3, DOC-08 §5.3).

O que cabe sem dinheiro novo. As vazões da 1,7B são **estimativas**, calibradas na única medida do projeto: o CPT do ModernBERT-base em 2×T4, a 10,5–11,0% de MFU (ESTADO.md). Nenhum gerador foi treinado aqui.

| Caminho | 1 B fichas | 10 B fichas | Viável? |
|---|---|---|---|
| **Kaggle 2×T4**, 1,7B (Adam de 8 bits, FSDP nas 2 placas, checkpoint de ativações; o AdamW pleno não cabe) | 105–350 h de cota, **3,5–12 semanas** | 35–117 semanas | Só piloto, até ~0,5–1 B |
| Kaggle 2×T4, 8B | — | — | **Não**: nem o ajuste completo cabe |
| **TPU do Kaggle**, v5e-8, 1,7B em bf16 (20 h por semana, sessões de 9 h; **está na conta**) | 4–9 h | **2–5 semanas** | Sim, **se** a identidade for verificada e o treino for portado para JAX |
| Colab Pro (já pago), 1,7B em A100 ou L4 | 1,6–2,6 meses | 16–26 meses | Só complemento |
| TPU Research Cloud (Google), se concedido | horas | horas (1,7B) ou 1–2 dias (8B) | Não garantido |
| Referência alugada (premissas do DOC-17A) | US$ 18–22 | **~US$ 200** | Fora da restrição atual do dono |

- **A TPU do Kaggle** é o único caminho grátis na escala do plano. Conferido na conta do dono em 2026-11-18: o menu de acelerador oferece só None, GPU T4 x2 e **TPU v5e-8**, e a cota é de 20 h por semana, com sessões de até 9 h. Mas o Kaggle avisa que "algumas aceleradoras, como as TPUs, exigem verificação de identidade", e a conta ainda não fez essa verificação (Persona). Treinar nela exige portar o laço para JAX (MaxText ou EasyDeL): segundo a documentação lida em 2026-11-18, o PyTorch/XLA foi descontinuado em favor do TorchTPU. E a conversão HF ↔ Orbax da Qwen3-1.7B não está na tabela do MaxText (a 0,6B, a 4B e a 8B estão).
- **O TRC** é o único programa gratuito aberto a pesquisador independente: "qualquer um pode manifestar interesse", e os convites saem aos poucos, sem garantia. Os de créditos do Google, da AWS e da NVIDIA pedem vínculo de docente ou pós-graduando. A TPU é grátis por tempo limitado, num projeto do Google Cloud, mas o que não é TPU (VMs pequenas, armazenamento) se paga, ainda que pouco. Em troca, pede-se compartilhar a pesquisa (artigo, código aberto ou blog) e dar retorno ao Google.
- **O bônus do Colab Pro não está ativo.** A cota de GPU da conta é de 30 h por semana (2 h 38 usadas na semana da conferência). O Kaggle dá +15 h por semana a quem vincula uma conta Colab Pro, no editor de notebook (File → Link to Colab), numa "promoção por tempo limitado", e essas horas não gastam as unidades do Colab.

### 2.4 As travas que não custam GPU

Antes de qualquer ΦGen medido, há trabalho e decisões que nenhuma GPU resolve:

1. **O G1 não foi vencido.** O G1.1 e o G1.2 passaram; o G1.3 ficou impossível pelo ADR-0003, o G1.4 foi adiado e o G1.5 está parcial. O DOC-17 §7 manda parar e diagnosticar antes de gastar no Tier 2. Essas falhas são da linha do encoder e da reprodutibilidade do corpus: nenhuma delas é sobre a pergunta do ΦGen.
2. **Os pareceres jurídicos.** O ADR-0001 §7 pede, "antes do Tier 2", um parecer sobre o direito de treinar no Brasil, onde a Lei 9.610/98 não tem exceção explícita de mineração de texto, e outro sobre a compatibilidade entre NC e Apache-2.0. Não há registro de que tenham sido feitos.
3. **A varredura de descontaminação do §3.7.9 B não tem código.** Ela é pré-condição: sem ela, o ΦGen não é medido.
4. **Não há código de CPT.** `src/phifm/training/cpt/` está vazio. O único laço de pré-treino treina encoder por MLM, em DDP, e aborta quando o run não cabe na sessão, em vez de gravar e retomar na seguinte.
5. **O corpus está incompleto.** Existem as fatias de Física do S3 (~27,75 B fichas estimadas por caracteres ÷ 4, nunca contadas com o tokenizer do Qwen3) e 11,2 B de LaTeX de math e cs. Faltam o corpus de replay (OQ-31 do DOC-08), o material didático e o sintético do DOC-06. O peS2o não tem equações. O RedPajama perde 16,6% delas, e a fatia provavelmente inclui os ~2,9% de artigos NC, o que não foi conferido.
6. **O tokenizer não pode mudar.** O DOC-05 §9 prevê estender o vocabulário para o CPT, mas o G2 exige o tokenizer idêntico ao da base (§3.7.5). Um ΦGen medido no G2 fica com o vocabulário do Qwen3.
7. **Medir o ΦGen exige uma emenda** (o braço e o GGUF dele), e cada tamanho tem um acesso só ao teste.

---

## 3. O que a evidência diz, e o que ela não diz

**Diz:**
- **Dá para treinar sem custo, mas só a 1,7B**, e em uma de duas escalas:
  - a de piloto, nas T4 do Kaggle, até ~0,5–1 B fichas, ao longo de semanas de cota;
  - a do plano, só pela TPU v5e-8 do Kaggle, que está na conta, depois de verificar a identidade e portar o treino para JAX, ou pelo TRC, se concedido.

  A 8B não cabe no grátis, salvo pelo TRC.
- **Na escala de piloto, a literatura viu pouco no MATH, e o resto com sinal incerto.** Com 0,56 e 0,87 B fichas, o MATH subiu +2,0 e +1,6, e os outros cinco testes de matemática da mesma tabela foram de −4,3 a +9,1 (MathPile, livros e StackExchange; os autores leem a tabela como melhora geral). O GSM8K do ajuste completo ficou perto da base até 2 B, num experimento só, em que o aquecimento da LR dura ~0,8 B e as corridas de até 1 B quase não treinam na LR de pico. Esperar +11 num macro de Física difícil com 0,5–1 B fichas seria esperar mais do que qualquer resultado publicado que achamos nessa escala.
- **Na escala do plano, a literatura não decide.** Os ganhos de +10 ou mais no MATH vieram de bases fracas nele, com 15 B a mais de 1 T fichas; o Rho-1 chegou a +10,6 com 15 B, a escala da opção C. Sobre bases com MATH ≥ 36, o MATH subiu de +2,4 a +9,4, mas esse padrão foi medido em bases fortes no próprio teste, e não sabemos se a Qwen3, com notas baixas nos testes do G2, é fraca neles. A matemática transfere pouco para a Física. O CPT só em arXiv, que é a maior parte do corpus que existe, deu sinal misto sozinho e não foi testado misturado. O único CPT em literatura científica com ganho grande que achamos (OmniScience) foi medido depois de uma destilação, numa 70B.
- **Com a receita de CPT em texto cru, não sabemos prever o G2.1.** A barra é mais alta que a distância entre as duas bases, e nenhum caso publicado mede esta régua. "Não demonstrado" é um resultado possível, legítimo e publicável, mas não é o que o portão pede.

**Não diz:**
1. **Nada foi medido nesta régua.** Nenhum CPT publicado tem o antes e o depois nos quatro benchmarks do G2.1, e o projeto não tem âncora própria. O único análogo é o CPT do encoder no ADR-0003: 0,4 B fichas compraram +0,010 de nDCG@10, contra +0,069 de só trocar a base.
2. **As vazões da 1,7B em T4 e em TPU são estimativas**, com uma faixa de ~3×. Só encoders foram medidos.
3. **A vazão na TPU v5e-8 não foi medida.** Ela está na conta, mas a faixa de 4–9 h por bilhão de fichas é suposição (MFU de 25–55%).
4. **A rota com mais ganho por ficha não foi avaliada:** dados de Física com solução, como pergunta e resposta, derivações ou destilação. Ela esbarra no "ganho de formato" (§3.7.6), no risco de memorização (condição 3) e na fronteira entre CPT e pós-treino (§3.7.1), que pede regra própria com braço de controle. O OmniScience não avalia a base depois do CPT: não sabemos se o G2, que mede a base, veria esse efeito.
5. **Se "base forte ganha pouco" vale para a Física da Qwen3.** Ela é forte em matemática e tem notas baixas nos testes do G2 (macro ~6,3 e ~14,1), sem comparação que diga se são fracas. Os casos de base forte que achamos são fortes no próprio teste.
6. **Onde caem as marcas de memorização nova de um ΦGen.** Com o ganho concentrado e elas ao acaso, a barra fica em +12,2 e +12,6; com elas 3× mais nos itens que ganham, em ~+14 (DOC-12 item 35). Nada mediu isso.

---

## 4. As opções

| | O quê | Custo | O que compra |
|---|---|---|---|
| **A** | **Não treinar o ΦGen agora.** O G2 fica publicado como instrumento e linha de base: a regra congelada, as duas bases medidas, as sondas lacradas e o poder | US$ 0, sem cota | Um resultado completo, que já existe. O Tier 2 fica fechado até algo da §6 mudar |
| **B** | **Piloto grátis na 1,7B, só no dev.** ~0,5–1 B fichas, com regra de parada escrita antes, sem tocar o teste | US$ 0. Semanas de cota (T4) ou uma sessão (TPU). Semanas de engenharia: o código de CPT e a retomada entre sessões, ou o porte para JAX. As travas 2, 3 e 5 antes | A primeira medida "fichas → ganho" em Física numa régua congelada, que a literatura não tem: publicável mesmo se der pouco, que é o que a literatura viu nessa escala |
| **C** | **O CPT do plano (10–15 B fichas) de graça**, pela TPU do Kaggle ou pelo TRC | US$ 0 se a TPU ou o TRC existirem. O porte para JAX e todas as travas | A tentativa real do G2.1. Não sabemos prever o resultado (§3): o Rho-1 ganhou +10,6 no MATH com 15 B, sobre uma base fraca, e o OmniScience mostrou efeito do CPT em literatura científica, medido depois de uma destilação |
| **D** | **Mudar a receita** para dados de Física com solução (pergunta e resposta, derivações, destilação) | Uma regra nova antes do treino (a fronteira com o pós-treino, o ganho de formato, a memorização) e as licenças desses dados | A rota dos maiores ganhos com pares de pergunta e resposta que achamos (MAmmoTH2). No OmniScience, o ganho veio do CPT feito antes da destilação. Muda o que o G2 mede |
| **E** | **Alugar GPU**, como o DOC-07 planejava | ~US$ 200 por 10 B fichas na 1,7B; ~US$ 1.700 por 20 B na 8B | Tempo. É contra a restrição atual do dono |

---

## 5. Recomendação

**Opção A.** Não treinar o ΦGen agora, e publicar o G2 como instrumento e linha de base. *(Razões reescritas em 2026-12-21, DOC-12 §3.7.4 itens 34 e 37. As que pesam mais são as travas e a computação. A literatura entra em três delas: o piloto grátis fica onde ela viu pouco, com as ressalvas de cada caso; na escala do plano, ela não diz se a barra é alcançada; e o CPT só em arXiv, a maior parte do corpus que existe, deu sinal misto.)*

**Decisão (2026-12-21):** o dono aceitou a opção A, com a literatura corrigida (DOC-12 §3.7.4 item 36).

Por quê:
- **Antes de qualquer ΦGen medido, há quatro travas que não custam GPU:** os pareceres jurídicos, o código da varredura, o código de CPT e o corpus que falta. Elas valem para qualquer opção de B a E.
- **O gratuito só chega ao piloto,** a não ser pela TPU v5e-8 do Kaggle, que está na conta mas pede a verificação de identidade e o porte do treino para JAX, ou pelo TRC, que não é garantido.
- **O piloto grátis fica onde a literatura viu pouco.** Com 0,56 e 0,87 B fichas, o MATH subiu +2,0 e +1,6 (MathPile, livros e StackExchange; com até 4 B, de −2,6 a +2,0), e os outros cinco testes de matemática da mesma tabela foram de −4,3 a +9,1, que os autores leem como melhora geral. Num CPT de matemática, o GSM8K do ajuste completo ficou 0,7 a 2,0 pontos acima da base até 2 B fichas e subiu a partir de 4 B (Biderman et al., um experimento só). O aquecimento da LR dura ~0,8 B, e as corridas de até 1 B quase não treinam na LR de pico; o artigo não separa isso do número de fichas.
- **A barra é alta, e a literatura não diz se a escala do plano a alcança.** O G2.1 pede de +11,3 a +12,6 pontos de ganho efetivo num macro de Física, conforme o cenário, e ~+14 se as marcas de memorização nova caírem 3× mais nos itens que ganham: mais do que a distância entre as duas bases. Medido na base, sem pós-treino, os ganhos de +10 ou mais no MATH vieram de bases fracas nele; sobre bases com MATH ≥ 36, um corte nosso, o MATH subiu de +2,4 a +9,4. Fora do MATH, passaram de +10 o MMLU-STEM do Minerva-8B e do 62B e o OCWCourses da 540B, sobre bases fracas em matemática; o MMLU-STEM da OctoThinker-1B, que parte abaixo do acaso, e da 3B, em 2 de 4 ramos; um teste de matemática em chinês, sobre bases fortes, em que a outra prova do mesmo exame deu +5,7 e −3,1; e o GaoKao de química e de biologia da Llama-3-SynE, sobre a Llama-3-8B, num CPT com pares sintéticos (§2.2). A Qwen3 é forte em matemática e tem notas baixas nos testes do G2, sem comparação que diga se são fracas.
- **O corpus que existe é quase todo de artigos**, e o CPT só em arXiv deu sinal misto em matemática, sem teste misturado a outros dados.
- **O que já existe é completo e publicável:** a regra congelada antes de qualquer treino, as duas bases medidas e a régua calibrada pelo poder.

**O que pesa contra.** O Rho-1 ganhou +10,6 no MATH com 15 B fichas (+19,4 escolhendo as fichas). É a escala da opção C, mas sobre uma base fraca (11,6). A Qwen2.5-Math-1.5B ganhou +14,8 sobre uma base com 35,0 no MATH, com mais de 1 T fichas. No OmniScience, numa 70B, o CPT de 35 B fichas de literatura científica, o tipo de corpus da opção C, somou 14 pontos no GPQA-Diamond a uma mesma destilação; o artigo não avalia a base depois do CPT. Na OctoThinker-8B, medida na base, só a fase de 200 B, quase toda de web de matemática, deu +6,2 no OlympiadBench de matemática; com QA destilada no decaimento, +8,3. No Minerva, sobre bases fracas em matemática, o MMLU-STEM subiu +13,6 e +14,8 na 8B e na 62B, e o OCWCourses, +10,5 na 540B, com 26 B a 164 B fichas. E a Qwen3, forte em matemática, tem notas baixas nos testes do G2; se for fraca neles, o argumento da base forte perde força, mas não temos comparação que diga isso. Nenhum desses casos cabe na computação gratuita, e nenhum mede esta régua, mas eles impedem dizer que treinar levaria a "não demonstrado".

**O que já foi conferido, e o que fica com o dono, sem custo, para manter a opção C aberta:**
1. **Conferido em 2026-11-18:** a conta tem a TPU v5e-8, com 20 h por semana. A GPU está em 30 h por semana, sem o bônus do Colab.
2. **Se quiser a TPU:** verificar a identidade no Kaggle (Settings → Identity verification, pela Persona). É um passo do dono, com um serviço de terceiros.
3. **Se quiser +15 h de GPU por semana:** vincular o Colab Pro no editor de notebook (File → Link to Colab). Também é do dono, porque autoriza o acesso entre as contas.
4. **Decidir se pede o TRC.** O pedido é do dono: exige uma conta e um projeto no Google Cloud, onde o que não é TPU se paga, e o compromisso de compartilhar a pesquisa. A concessão não é garantida.

**Se o dono preferir treinar mesmo assim**, a ordem é esta:
1. os pareceres do ADR-0001 §7;
2. o código da varredura do §3.7.9 B e do CPT;
3. a opção B, com a regra de parada escrita antes e medida só no dev, sem gastar o acesso ao teste;
4. a C, só se o piloto mostrar no dev um ganho que projete o limiar.

---

## 6. O que reabriria esta decisão

- **Computação na escala do plano a custo zero:** o TRC concedido, ou a TPU v5e-8 da conta liberada (identidade verificada), com o porte para JAX feito e a vazão medida. A opção C passaria a custar só engenharia.
- **Um CPT publicado com o antes e o depois** em UGPhysics, OlympiadBench, PHYBench ou SciBench, sobre uma base forte, com ganho grande e fichas alcançáveis.
- **Um piloto (opção B) que mostre no dev** um ganho que projete a barra do §2.1.
- **A decisão de escrever a regra da rota com dados de solução** (opção D), com braço de controle (§3.7.1).

---

## 7. O que fica publicado, qualquer que seja a decisão

- **O protocolo:** o DOC-12 §3.7, o `g2.yaml`, o `g2_congelamento.json`, as 4 emendas e o livro de acessos.
- **As medidas das duas bases**, em agregados: G2.1, G2.3, as sondas S1/S2 com as listas lacradas por hash, e o poder recalculado.
- **Os achados de método:**
  - a S2 de 13 fichas marca no UG e no OlympiadBench o mesmo que no nulo, ou menos (1,7B: 37,3% e 36,4% contra 37%; 8B: 44,5% e 43,2% contra 49%). Ela depende do tamanho do resto da solução e do tipo da resposta, e isso não foi comparado entre os benchmarks: os números não mostram que as marcas nos outros sejam acaso. O que ela mede não foi isolado, e a relação com o acerto não foi demonstrada (DOC-12 itens 33 e 37);
  - com 4 slots, 42% das gerações gulosas do `llama-server` mudaram; com 1 slot, servidor novo e a mesma ordem, uma repetição do dev deu as mesmas 785 gerações, num motor e numa GPU;
  - o lacre por compromisso de hash.
- **O código da medida e as gerações por hash.** As gerações ficam fora do git.

**Achados nos documentos de plano, para corrigir se o Tier 2 seguir:**
- o DOC-08 §5.2 decai a LR até 10% do pico, e o §5.4 a leva a ~0;
- o CPT da 8B tem 20 B fichas no DOC-07 §5.3 e 40 B no DOC-17A;
- o DOC-17A dá ~US$ 400–800 para o CPT de 1,5B na §4 e +US$ 120–240 na §8.2;
- a extensão de tokenizer do DOC-05 §9 é incompatível com o G2.
