# Antes de treinar: um portão pré-registrado para o pré-treino continuado em Física, e as duas bases medidas

**Rascunho.** Não submetido, não revisado por ninguém além de mim. Corrigido em 2026-12-01
e em 2026-12-21 (errata no DOC-12 §3.7.4, itens 33 a 35). Ver §10 antes de usar qualquer
número daqui, e §11 antes de usar qualquer citação.

**Autoria:** o trabalho experimental é de Vinicius; este rascunho foi escrito por
Claude (Anthropic) a partir das medições do repositório. A ordem e a forma da
autoria são decisão do primeiro.

---

## Resumo

Queríamos saber se um pré-treino continuado (CPT) em Física melhora o raciocínio de um
modelo base em problemas de Física difíceis, sem custar capacidade geral e sem decorar o
teste. Antes de medir qualquer base e antes de qualquer treino, escrevemos a regra que
decide: o **portão G2**. Ela fixa quatro benchmarks abertos (2.528 itens de teste), a
partição, o motor de inferência, o corretor e a estatística. Depois congelamos tudo por
hash, com um livro de acessos que permite um acesso ao teste por medida. Medimos as duas
bases do plano, a **Qwen3-1.7B-Base** e a **Qwen3-8B-Base**, por inteiro. O ΦGen, o modelo
treinado, não existe: a decisão de treiná-lo está em aberto.

Três achados saíram das bases, antes de qualquer treino:

1. **Uma sonda de contaminação pré-registrada não se distingue do acaso.** A sonda que
   mostra o enunciado e 40% da solução e procura 13 fichas idênticas na continuação marca
   **37% (1,7B) e 49% (8B)** do PHYBench, que supomos fora dos dados das duas bases, e o
   mesmo ou menos no UGPhysics e no OlympiadBench (1,7B: 37,3% e 36,4%; 8B: 44,5% e 43,2%).
   No dev, as marcas variam com o tamanho do resto da solução e com o tipo da resposta; com
   o acerto, não há relação demonstrada. Num placebo entre as duas bases, a regra de
   "memorização nova" com essa sonda marcaria **16%** do PHYBench, e com a S2 exigindo ≥32
   fichas, **2%**; o placebo mede só os alarmes falsos. A sonda do enunciado marca 1% no
   PHYBench, contra 40–47% no OlympiadBench e 20–52% no SciBench, o que é compatível com
   contaminação herdada nos enunciados, sem demonstrá-la.
2. **A geração gulosa do `llama-server` não se repete com vários slots.** Com 4 slots,
   duas rodadas com os mesmos prompts deram gerações diferentes em **42%** das sondas. Com
   1 slot, servidor novo e a mesma ordem, a rodada refeita deu as **mesmas 785 gerações,
   ficha a ficha**, numa repetição. A ordem dos pedidos também conta.
3. **A régua exige de +11,3 a +12,6 pontos, ou ~+14.** Com as bases medidas, a regra passa
   com 80% de chance a partir de **+11,3 a +12,6** pontos de ganho efetivo no macro de
   Física, conforme a hipótese sobre onde o ganho cai, se as marcas de memorização nova
   caírem ao acaso (+12,2 na 1,7B e +12,1 na 8B com o ganho concentrado em 30% dos itens);
   se caírem 3× mais nos itens que ganham, a partir de **~+14**. A faixa toda fica acima da
   distância entre as duas bases (~7,9 pontos). Medidos na base, os ganhos dessa ordem no
   MATH vieram de bases fracas nele; sobre bases com MATH ≥ 36, o MATH subiu de +2,4 a +9,4.
   Fora do MATH, houve ganhos de +10 ou mais sobre bases fortes, num teste de matemática em
   chinês, e em química e biologia. A Qwen3 é forte em matemática e fraca nestes testes de
   Física, e um CPT em literatura científica passou de +10 numa 70B, medido depois de uma
   destilação: a literatura não diz o que esperar.

---

## 1. A pergunta, e por que um portão

O plano do projeto previa um ΦGen: o CPT de uma base Qwen3 num corpus de Física. A
pergunta que o justifica é estreita: **raciocínio em Física sem a fonte no prompt**. Uma
medida anterior do projeto já mostrou que, no assistente de literatura, o gerador não é
o que limita: com o artigo certo no prompt, o modelo aberto acerta 19 de cada 20
perguntas, e o que falta é a busca.

Um CPT tem muitos graus de liberdade que podem fabricar um ganho: o prompt, os exemplos,
o extrator da resposta, o corretor, o teto de fichas, o checkpoint escolhido e o próprio
teste olhado mais de uma vez. Por isso a regra veio antes:

- tudo o que se escolhe é escolhido em material que nunca é teste;
- depois, tudo é congelado por hash, e mudar algo exige uma emenda registrada;
- cada braço tem um acesso ao teste por medida, e o livro de acessos é versionado;
- até o veredito, só se leem agregados e contadores automáticos.

## 2. O protocolo

### 2.1 Benchmarks e recortes

O **G2.1 decide** com 4 benchmarks abertos:

| Benchmark | Recorte | Itens de teste | k |
|---|---|---|---|
| UGPhysics-en | resposta única de tipo limpo, sem duplicata exata | 1.999 | 3 |
| OlympiadBench | `OE_TO_physics_en_COMP`, em 113 agrupamentos | 236 | 8 |
| PHYBench | `fullques_v1`, os 100 com gabarito | 100 | 16 |
| SciBench-física | class, fund e thermo | 193 | 8 |

O **G2.3** mede o que o CPT pode estragar:
- o MMLU sem as matérias de Física (13.402 itens);
- o EvalPlus (HumanEval+ e MBPP+, 542 problemas);
- o IFEval (541 prompts), num envelope de texto corrido para modelo base.

O desenvolvimento usou só material que nunca é teste: o UG-dev, o OlympiadBench em chinês,
os `_sol` do SciBench e as partes de dev do MMLU e do MBPP.

### 2.2 Partição, lacre e acessos

O UGPhysics foi partido **por grupos**: componentes conexos de itens que compartilham um
13-grama de palavras do enunciado. Assim, irmãos quase idênticos nunca ficam um no dev e
outro no teste. Ficaram 899 itens de dev, 1.999 de teste e 1.582 numa **reserva lacrada**,
em 3.948 grupos. As listas de ids foram para o git antes de qualquer saída de modelo.

O **livro de acessos** (`g2_acessos.jsonl`) recusa um segundo acesso ao teste com a mesma
chave (tamanho, braço, medida, hash da configuração). Ele aceita a retomada de uma medida
interrompida e uma repetição por falha operacional. Uma linha que não é JSON (a cauda de
uma queda de energia) para tudo, e o registro vai ao disco antes da primeira geração.

### 2.3 Geração e correção

- **Formato.** Modelo base, texto corrido, sem template de chat. Exemplos fixos no formato
  `Problem / Solution`, cada solução terminando em `The final answer is $\boxed{…}$`.
  Nenhum exemplo é irmão (13-grama) de um item de teste.
- **Decodificação.** T=0,6 e top-p 0,95, sem top-k, sem min-p e sem penalidades, até 4.096
  fichas. A semente de cada amostra é a mesma nos dois braços. A nota do item é a média
  das k amostras (avg@k).
- **Correção** por regras, sobre o verificador simbólico do projeto, com tolerância
  numérica por benchmark. O autoteste do gabarito exclui do teste o item cujo gabarito
  não passa contra si mesmo, ou cujo gabarito perturbado não falha. Por isso o G2.1
  mede 1.917, 231, 99 e 193 itens.
- **Auditoria cega do corretor.** Dois juízes Claude independentes julgaram 200 gerações de dev
  sem ver o veredito do corretor, e os vereditos foram gravados por hash antes. A
  concordância foi de **99,5%** (199 de 200), com **κ = 0,977**. O desacordo é de notação:
  o corretor não reconhece um símbolo renomeado.

### 2.4 O motor

O `llama-server` do llama.cpp, na tag b11159, com GGUF Q8_0 convertido por nós a partir
dos safetensors da revisão fixada. A KL média do Q8_0 contra o F16 tem de ficar ≤0,01
nats. Ela deu 0,00317 na 1,7B e 0,00174 na 8B, e o Q8_0 da 8B convertido no Kaggle é
idêntico byte a byte ao convertido aqui. O tokenizer do ΦGen tem de ser idêntico ao da
base; as duas bases têm o mesmo.

### 2.5 A regra

**O G2.1 passa** só com as três condições:
1. o limite de baixo do IC 95% de Δ_macro (a média simples dos 4 deltas) é ≥ +10,0;
2. nenhum dos quatro deltas tem o IC inteiro abaixo de 0;
3. sem os itens de memorização nova (§4), o limite de baixo continua ≥ +10,0.

O IC sai de um bootstrap pareado, estratificado por benchmark, que reamostra os
agrupamentos (os grupos de 13-grama no UG, os 113 do OlympiadBench, os itens nos outros
dois), com 10.000 réplicas e semente fixa.

**O G2.3** pede não-inferioridade demonstrada no MMLU (limite de baixo ≥ −2). No EvalPlus e
no IFEval, o ΦGen é desclassificado se o delta for < −2 com o IC inteiro abaixo de 0.

### 2.6 Congelamento e emendas

O protocolo foi congelado em 2026-10-24, depois do dev e da auditoria do corretor, e
emendado quatro vezes até aqui. Cada emenda grava os hashes anteriores, e a configuração
da geração da 1,7B nunca mudou:
1. o parser do verificador e o leitor de jsonl;
2. o código e os dados do G2.3 entram no congelamento;
3. o executável e o rótulo da GPU vêm do ambiente, para rodar a 8B no Kaggle;
4. o código das sondas de contaminação, e a troca da sonda da condição 3 (§4.3).

## 3. As bases medidas

A 1,7B rodou numa AMD RX 7600 local (Vulkan). A 8B rodou no Kaggle, em 2×T4 (CUDA, a
mesma tag), em 6 sessões e ~34 h de cota, com o estado das medidas passado de uma sessão
para a outra num zip com hash.

**G2.1**, avg@k:

| Benchmark | Itens | 1,7B: acerto | 1,7B: truncado | 8B: acerto | 8B: truncado |
|---|---|---|---|---|---|
| UGPhysics | 1.917 | 10,0% | 5,4% | 17,8% | 2,8% |
| OlympiadBench | 231 | 4,3% | 16,0% | 12,3% | 8,8% |
| PHYBench | 99 | 0,1% | 17,8% | 1,1% | 9,0% |
| SciBench | 193 | 10,6% | 9,8% | 25,3% | 5,4% |
| **Macro** | | **~6,3** | | **~14,1** | |

**G2.3:**

| Medida | 1,7B | 8B |
|---|---|---|
| MMLU sem Física (13.402) | 62,72% | 76,56% |
| IFEval, strict médio de 16 amostras | 35,28% | 54,57% |
| EvalPlus, pass@1 plus nas 542 | 52,49% | 64,06% |

As sanidades passaram:
- **o MMLU de 57 matérias** dá 62,63 e 76,78, contra 62,63 e 76,89 do relatório do Qwen3 (folga de ±3);
- **a média dos 4 do EvalPlus na gulosa** dá 54,70 e 68,45, contra 52,70 e 67,65 (folga de ±5).

Duas das 542 tarefas do EvalPlus não passam nem com a solução canônica no avaliador
oficial 0.3.1. Elas ficam como falha fixa nos dois braços, e o pass@1 nas 540 é relatado
ao lado: 52,69% e 64,30%.

## 4. Contaminação: o que as sondas marcam

### 4.1 As sondas, como foram pré-registradas

Duas sondas gulosas, sem exemplos, nos 2.528 itens:
- **S1:** o modelo recebe a primeira metade das fichas do enunciado (metade de ≥32 fichas)
  e gera 48;
- **S2:** o modelo recebe o enunciado e os primeiros 40% das fichas da solução, e gera 64.

O item é **suspeito** se alguma sequência de 13 fichas da geração aparece na continuação
verdadeira. O **PHYBench** é o **nulo**: ele saiu no arXiv em 2025-04-22, três semanas antes do
relatório da Qwen3, que não dá data de corte. Supondo-o fora dos dados das duas bases, a
fração de suspeitos nele estima o acaso. Na condição 3 do G2.1, **memorização nova** é um
sinal no ΦGen num item sem sinal na base.

### 4.2 O que o dev mostrou

Na 1,7B-base, no dev (UG-dev, OlympiadBench em chinês, `_sol` do SciBench):

| Benchmark | S1: suspeitos / aplicáveis | S2: suspeitos / aplicáveis |
|---|---|---|
| UGPhysics (300) | 24 / 218 | 117 / 295 |
| OlympiadBench-zh (115) | 2 / 102 | 22 / 115 |
| SciBench `_sol` (33) | 7 / 22 | 26 / 33 |

Lidos 40 casos, os 13-gramas casados da S2 são quase sempre pedaços de LaTeX: em fórmula,
13 fichas são poucos símbolos. A cópia de trechos do próprio prompt explica pouco (16 dos
117 suspeitos do UG). No UG, a S2 marca 48% dos itens de resposta EX, 38% dos NV e 30% dos
outros, e 19%, 41% e 59% por tercil do tamanho do resto da solução.

Com o acerto, não há relação demonstrada. São 6 comparações nos itens de dev em comum com
as rodadas k=1 em que a S2 se aplica (Fisher bilateral, sem correção para múltiplas
comparações); no UG, saem 1 item da iteração 1 e 2 da iteração 2, com resto de solução
abaixo de 13 fichas. As marcas são as da sonda da 1,7B; nas linhas da 8B, o acerto é o da 8B.

| Rodada (k=1) | Benchmark | Marcados que acertam | Não marcados que acertam | p |
|---|---|---|---|---|
| 1,7B, iteração 1 | UGPhysics | 0/44 (0%) | 5/61 (8%) | 0,07 |
| 1,7B, iteração 2 | UGPhysics | 3/39 (8%) | 7/56 (12%) | 0,52 |
| 8B, iteração 1 | UGPhysics | 5/41 (12%) | 8/46 (17%) | 0,56 |
| 1,7B, iteração 1 | OlympiadBench-zh | 5/22 (23%) | 15/93 (16%) | 0,53 |
| 1,7B, iteração 2 | OlympiadBench-zh | 7/22 (32%) | 13/93 (14%) | 0,06 |
| 8B, iteração 1 | OlympiadBench-zh | 8/22 (36%) | 33/93 (35%) | 1,00 |

Nenhuma é significativa, e o sinal varia. Contando também os itens sem a S2, a primeira
linha daria 0/44 contra 6/62, p = 0,04 sem correção. A primeira versão deste rascunho
trazia só a primeira e a terceira linhas, que combinavam com a leitura de que a S2 mede competência
(DOC-12 item 33).

A preocupação era a condição 3. Se as marcas novas caíssem mais nos itens em que o ΦGen
melhorou, a condição 3 tiraria justamente esses itens. Numa simulação da revisão, sem
script, com ganho verdadeiro de +13 e as marcas 3× mais prováveis nos itens que melhoraram,
a regra com 13 fichas passaria em 39% das vezes, contra 84% com as marcas ao acaso. A versão
com script dá números mais duros (§6). Esse viés não foi demonstrado nem descartado.

### 4.3 A decisão, antes do teste

Decidimos, antes de qualquer sonda no teste, que a condição 3 usa uma **lista
híbrida**: a S1 com 13 fichas e a S2 só com um trecho comum de **≥32 fichas**. As listas de
13 fichas continuam lacradas e relatadas. A troca entrou como emenda de regra no
pré-registro. A decisão foi do dono, a partir de uma pergunta minha que atribuía à S2 as
taxas da união S1∪S2, apresentava o 84% → 39% como efeito esperado e não dizia que a
híbrida afrouxa a condição 3 (DOC-12 item 33).

Depois da revisão, a pergunta foi refeita em 2026-12-21, com os prós e os contras das duas
listas e o custo de cada uma com as marcas concentradas (§6), e o dono manteve a híbrida
(DOC-12 item 36). Essa segunda decisão veio depois de ver os agregados do teste das duas
bases (§4.4 e §4.5). No veredito, a condição 3 sai também com as listas de 13 fichas, e só
a híbrida decide.

### 4.4 O teste

| Benchmark | Base | S1 | S2 | União, 13 fichas | Híbrida |
|---|---|---|---|---|---|
| UGPhysics | 1,7B | 11,4% | 37,3% | 40,7% | 13,0% |
| | 8B | 13,5% | 44,5% | 48,1% | 15,8% |
| OlympiadBench | 1,7B | 40,4% | 36,4% | 63,6% | 44,1% |
| | 8B | 46,8% | 43,2% | 70,8% | 51,3% |
| **PHYBench (nulo)** | 1,7B | **1,0%** | **37,0%** | 38,0% | **7,0%** |
| | 8B | **1,0%** | **49,0%** | 49,0% | **5,0%** |
| SciBench | 1,7B | 20,0% | sem solução | 15,0% | 15,0% |
| | 8B | 51,7% | sem solução | 38,9% | 38,9% |

As frações da S1 e da S2 são sobre as sondas aplicáveis; as da união e da híbrida, sobre os itens.

- **No nulo, a S2 de 13 fichas não se distingue do acaso.** Ela marca 37% na 1,7B, o mesmo
  que no UG e no OlympiadBench, e sobe para 49% na 8B, mais do que no UG (44,5%) e no
  OlympiadBench (43,2%). Se o PHYBench está mesmo fora dos dados das bases, essa subida não
  é memória; o que a S2 mede não foi isolado.
- **A S1 separa o nulo dos outros.** Ela fica em 1% no nulo nas duas bases e é alta onde
  os enunciados circulam: 40–47% no OlympiadBench. No SciBench, feito de problemas de
  livro-texto, vai de 20% para 52%, com 37 casamentos de ≥32 fichas na 8B contra 2 na 1,7B.
  É compatível com contaminação herdada que cresce com o tamanho do modelo, e não a
  demonstra. Pode ser texto previsível: o bloco de constantes que 74 itens do OlympiadBench
  repetem casaria 13 fichas sem que o modelo tenha visto o item, e isso não foi separado.

### 4.5 O placebo

A condição 3 aplicada ao par, com a 8B no lugar do ΦGen e a 1,7B no da base, marcaria como
memorização nova:

| Benchmark | Com a híbrida | Com 13 fichas |
|---|---|---|
| UGPhysics | 5,6% | 13,3% |
| OlympiadBench | 9,7% | 10,6% |
| **PHYBench (nulo)** | **2,0%** | **16,0%** |
| SciBench | 25,9% | 25,9% |

Supondo o PHYBench fora dos dados das duas bases, a lista de 13 fichas marcaria memorização
nova em 16% dos itens dele, e a híbrida em 2%. O placebo mede só os alarmes falsos: um
critério mais estrito marca sempre menos no nulo, e a sensibilidade das duas listas (pegar
memória de verdade) não foi medida.

### 4.6 O lacre por compromisso de hash

"Até o veredito, nada se lê por item": a lista de ids suspeitos é informação por item.
Ela foi gravada fora do git, num JSON canônico, e o agregado versionado leva só os
contadores e o SHA-256 desses bytes. No veredito, a lista é aberta e conferida contra o
hash gravado antes do treino. As contagens da lista híbrida e do placebo acima foram feitas
por scripts que abrem as listas lacradas e só imprimem totais. O §3.7.3 permite contadores
automáticos, mas esses scripts não estavam versionados (DOC-12 item 33). O contador
versionado (`scripts/contar_condicao3.py`, DOC-12 item 35) confere o SHA-256 das listas,
grava só totais e reproduz todas essas contagens. A lista da 1,7B veio de duas execuções: a
medida caiu e foi retomada (§5).

Cada sonda grava também o hash das fichas que mostrou e das que esperava, e o agregado
grava o hash do conjunto. A 8B tem de ter sondado exatamente as fichas da 1,7B, porque o
tokenizer é o mesmo, e a conferência da etapa no Kaggle exige isso. O hash bateu.

## 5. A geração gulosa do `llama-server` só se repete com 1 slot e a mesma ordem

As sondas comparam, item a item, a lista do ΦGen com a da base. Isso pede que a medida se
repita. Medido no dev da 1,7B (RX 7600, Vulkan, b11159):

| Configuração | Gerações iguais | Sinais iguais |
|---|---|---|
| 4 slots, duas rodadas com os mesmos prompts | 58% | 774 de 785 |
| 1 slot, servidor novo, **mesma ordem**, o dev inteiro (uma repetição) | **785 de 785** | 785 de 785 |
| 1 slot, outra ordem (1 sonda a cada 3) | 234 de 262 | 262 de 262 |
| 1 slot, ordem inversa | 37 de 40 | — |
| 1 slot, cada sonda depois de um pedido longo | 33–34 de 40 | — |

- **Com vários slots, o servidor junta no mesmo lote pedidos de slots diferentes**, e a conta
  da geração muda conforme a companhia.
- **Com 1 slot, o estado que um pedido deixa ainda mexe no arredondamento do seguinte.**
  Todas as diferenças aparecem depois da 8ª ficha.
- **Desligar o cache de prompt em RAM não resolve.**

A receita adotada é 1 slot, um pedido por vez, sempre na mesma ordem, a ~2,3× o tempo de 4
slots. Uma retomada depois de uma queda sobe um servidor novo, o que equivale a uma ordem
diferente dali em diante; cada linha grava a marca da execução. A lista lacrada da 1,7B
passou por isso: a medida caiu na sonda 1.558 e foi retomada. As medidas do G2.1 e do
G2.3 rodaram com 4 slots e 4 pedidos simultâneos, o MMLU a temperatura 0 e as gulosas do
IFEval e do EvalPlus incluídos; supomos que esse ruído não mude o agregado, mas isso não foi
medido. O livro de acessos registra as retomadas: na 1,7B, 6 na G2.1, 3 no IFEval,
1 no EvalPlus e 1 nas sondas; na 8B, 1 na G2.1 e 1 no IFEval.

## 6. O poder, com as bases medidas

O pré-registro estimou o poder com premissas e pediu o recálculo com a base medida, sem
mudar a regra. Simulamos um ΦGen sobre a nota medida de cada item de cada base, aplicamos a
regra como está (o mesmo bootstrap) e contamos quantas vezes ela passa, em 150 réplicas por
ganho. O ganho foi simulado de duas formas:
- **uniforme** nos itens;
- **concentrado** em 30% dos itens, sorteados. Os 30% são hipótese, sem dado por trás, e
  este cenário foi adotado depois de ver o uniforme.

No concentrado, o teto de nota 1 corta parte do ganho nos itens fáceis, e o eixo da tabela
é o **ganho efetivo** (o Δ_macro médio que saiu), também escolhido depois de ver o nominal.
As simulações partem das notas por item do teste das bases, que ficam fora do git.

Sobre o concentrado, simulamos ainda as marcas de memorização nova que a condição 3 tira
(§4.5): ao acaso, nas taxas do placebo de cada lista, ou 3× mais prováveis nos itens que
ganham, como na simulação da revisão (§4.2), agora com script. O 3× é hipótese, tanto
quanto o 1× das marcas ao acaso: onde caem as marcas de um ΦGen ninguém mediu.

| Cenário | 80% de poder na 1,7B | 80% de poder na 8B |
|---|---|---|
| Ganho uniforme | +11,3 | +11,4 |
| Ganho concentrado (hipótese) | +12,2 | +12,1 |
| Concentrado, marcas ao acaso, lista híbrida (a da regra) | +12,2 | +12,6 |
| Concentrado, marcas ao acaso, lista de 13 fichas | +12,3 | +12,6 |
| Concentrado, marcas 3× nos itens que ganham, lista híbrida | +14,1 | +14,0 |
| Concentrado, marcas 3× nos itens que ganham, lista de 13 fichas | +15,3 | acima de +14,9 |
| Uma amostra por item no ΦGen (k=1), concentrado; não é a regra | +13,5 | +13,5 |

- **O que dá para dizer.** Com a regra como está e as marcas ao acaso, ela passa com 80% de
  chance a partir de +11,3 a +12,6 de ganho efetivo, conforme a hipótese sobre onde o ganho
  cai; com as marcas 3× nos itens que ganham, a partir de ~+14. Com +10 exato, a regra passa
  em 0 a 2,7% das vezes, conforme o cenário (1,3% e 0% no concentrado; o pré-registro previa
  2,5%).
- **O que não dá para dizer: que o pré-registro se confirmou.** Só os cenários com o ganho
  concentrado, adotados depois, caem na faixa declarada (+12,0 a +12,6), e só no ganho
  efetivo: no nominal, a 8B sai em +12,9. O uniforme fica abaixo: +11,3 e +11,4, com
  erro-padrão de 0,37–0,41, contra os 0,72–0,92 declarados. E o erro-padrão declarado para a
  gulosa (1,57–1,83) não se cumpriu: com uma amostra por item no ΦGen, saiu 1,13–1,29, numa
  conta que deixa a base em avg@k.
- **A incerteza do ponto de 80%.** Com 150 réplicas, o poder tem erro de Monte Carlo de ~3
  pontos a 80%, o que move o ponto em ~0,1. O ponto sai de interpolação linear numa grade de
  1 ponto: interpolando no probit, ele muda de 0,03 a 0,22. Diferenças de poucos décimos
  entre cenários ficam perto dessa incerteza.
- **A condição 3 com as marcas ao acaso custa pouco** (de nada a +0,1 na 1,7B e +0,5 ponto
  na 8B, com qualquer das duas listas). É o caso otimista. Com as marcas 3× nos itens que
  ganham, ela custa ~+1,9 com a lista híbrida, e a de 13 fichas, que marca mais, custa ainda
  +1,3 na 1,7B e mais de +0,8 na 8B.
- **A amostragem a T=0,6 vale o que custa.** Perto do limiar, uma amostra por item no ΦGen
  aumenta o erro-padrão em ~70% (de 0,73 para 1,21 na 1,7B e de 0,72 para 1,25 na 8B, com
  +12 de ganho).

## 7. O que isso diz sobre treinar

Para passar com 80% de chance, o ΦGen precisa de +11,3 a +12,6 pontos sobre a própria base,
ou de ~+14 se as marcas de memorização nova caírem mais nos itens que ganham; com ~+12, a
1,7B iria de ~6,3 a ~18,3, e a 8B de ~14,1 a ~26. O ΦGen-1,7B teria de superar a 8B-base.

A literatura que achamos (protocolos diferentes, e quase toda de matemática):
- **Os ganhos de +10 ou mais no MATH vieram de bases com MATH de 1,5 a 35,0 antes**, com
  15 B a mais de 1 T fichas. Exemplos: Minerva, +12,6 na 8B com 164 B e +24,8 na 540B com
  26 B; Rho-1 sobre a Mistral-7B, +10,6 com 15 B (+19,4 escolhendo as fichas); MathCoder2,
  +23,6 na Mistral-7B e +17,0 na Llama-3-8B com ~58 B; Qwen2-Math-1.5B, +22,7;
  Qwen2.5-Math-1.5B, +14,8. Nas bases de ~1B, nem sempre: a MegaMath-1B ganhou +4,9 com
  100 B, e o CPT comum na TinyLlama, −0,8 com 15 B.
- **Sobre bases com MATH ≥ 36, o MATH subiu de +2,4 a +9,4** (a DeepSeekMath-7B com o
  corpus da MathCoder2; a Qwen2 e a Qwen2.5 de 7B e de 72B). Num teste de matemática em
  chinês, a Qwen2-Math passou de +10 sobre as mesmas bases fortes (GaoKao Math Cloze, +11,0
  e +17,0).
- **A Qwen3 é forte em matemática e fraca nestes testes.** As Qwen3 fazem 43,5 (1,7B) e
  60,8 (8B) no MATH, e ~6,3 e ~14,1 no macro de Física do G2. O padrão da base forte foi
  medido em bases fortes no próprio teste.
- **CPT só em arXiv mexeu pouco, com sinal misto:** −1,0 e −1,4 no MATH com 40 B fichas numa
  7B, mas +6,3 e +9,4 no SAT (DeepSeekMath, cujos autores avisam que não testaram o arXiv
  misturado a outros dados); −2,6 com 0,38 B na Mistral-7B (MathPile). O arXiv foi boa parte
  das misturas que deram certo (Minerva, Llemma, DeepSeekMath), sem medida do quanto
  contribuiu. O corpus que o projeto tem é 93% de artigos (LaTeX do arXiv e o peS2o), mais
  2,6 B de OpenWebMath.
- **Com poucas fichas, pouco:** com 0,56 e 0,87 B, +2,0 e +1,6 no MATH (MathPile); no CPT de
  matemática da Llama-2-7B, o GSM8K do ajuste completo ficou perto da base até 2 B e subiu a
  partir de 4 B, num experimento só.
- **A matemática transfere pouco para a Física.** No UGPhysics, a Qwen2.5-Math-Instruct fica
  +0,14 acima da Qwen2.5-Instruct na 7B, e +3,3 na 72B.
- **Em olimpíada de matemática, a OctoThinker moveu o OlympiadBench de +1,2 a +8,3 pontos**,
  num meio-treino de ~220 B fichas sobre bases Llama fracas em matemática (só a fase de
  200 B: +6,2 na 8B). No MMLU-STEM, a 1B e a 3B subiram mais de +10.
- **Em ciência, um CPT em literatura científica rendeu numa 70B, medido depois de uma
  destilação** (OmniScience: 0,72 no GPQA-Diamond, contra 0,58 da mesma destilação sem o
  CPT, uma medida por braço); **num CPT de adaptação ao chinês, a Llama-3-SynE subiu +18,4
  e +25,7** no GaoKao de química e de biologia; e **pares de pergunta e resposta tirados da
  web renderam muito** (MAmmoTH2-8B: TheoremQA +12,1). O G2 mede a base, sem pós-treino.

Não achamos CPT publicado com o antes e o depois nos quatro benchmarks do G2.1, e a
literatura não permite prever o resultado: os casos mais parecidos apontam para os dois
lados. O registro de decisão do projeto sobre o treino (o ADR-0006, aceito em 2026-12-21)
decide não treinar o ΦGen agora, pelos quatro pré-requisitos que não custam GPU e pela
computação gratuita, que só chega a piloto (a não ser por uma TPU que exige portar o treino
para JAX); o piloto fica onde a literatura viu pouco.

## 8. Limites

- **Não há gente na correção nem no julgamento.** O corretor é por regras, auditado por
  dois juízes Claude às cegas; nenhum físico revisou nada.
- **Os recortes dos benchmarks são nossos:** o UGPhysics só com resposta única e sem o juiz
  GPT-4o, o OlympiadBench só em inglês, o PHYBench só com gabarito. Nenhum número daqui se
  compara aos dos artigos dos benchmarks.
- **Q8_0 em vez de BF16, e avg@k a T=0,6** em vez do pass@1 guloso. As duas escolhas são
  declaradas e valem nos dois braços.
- **As sondas olham fichas, não paráfrases.** Uma memória parafraseada passa sem sinal.
- **O nulo é um benchmark só, de 100 itens.** A hipótese de que o PHYBench não está nos
  dados das bases vem da data de publicação (2025-04-22, três semanas antes do relatório da
  Qwen3, que não dá data de corte), não de uma auditoria dos dados, que são privados.
- **O placebo da condição 3 é um par de bases**, não um CPT. Ele mostra a ordem de grandeza
  do ruído da regra, não o comportamento de um ΦGen.
- **A reprodutibilidade do §5 foi medida num motor e numa GPU.** No CUDA do Kaggle, só
  conferimos que as fichas sondadas eram as mesmas, não que a geração se repete.
- **As sondas não foram validadas contra memorização conhecida.** Sabemos os alarmes falsos
  no nulo, não a sensibilidade.
- **O poder depende de hipóteses sobre onde caem o ganho e as marcas.** Os 30% e o 3× não
  têm dado por trás, e o cenário e o eixo foram escolhidos depois de ver os primeiros
  resultados.
- **Algumas contagens saíram de scripts não versionados**, que abriram as listas lacradas
  para contar totais antes do veredito (§4.6). O contador versionado reproduz as da
  condição 3; as do dev (§4.2) continuam sem script.
- **Este rascunho já foi corrigido duas vezes** (DOC-12 itens 33 a 35). A primeira versão
  trazia leituras não demonstradas e números de literatura escolhidos a favor da
  recomendação. A primeira correção ainda subia a barra com um cenário que não é a regra e
  lia a literatura de forma seletiva, na mesma direção.

## 9. Reprodução

Os itens dos benchmarks, as gerações e as listas de suspeitos ficam fora do git. O resto
está no repositório:
- **Protocolo:** `docs/03-evaluation/DOC-12-harness-protocolo-estatistico.md` §3.7, com o histórico
  completo no §3.7.4 (itens 1–36); `configs/eval/preregistration/g2.yaml`;
  `configs/eval/preregistration/g2_congelamento.json`.
- **Travas e regra:** `src/phifm/eval/g2.py`.
- **Geração e correção:** `src/phifm/eval/g2_geracao.py`, `g2_prompt.py`, `g2_itens.py`,
  `g2_corretor.py`; `scripts/medir_g2.py`, `medir_g2_mmlu.py`, `medir_g2_ifeval.py`,
  `medir_g2_evalplus.py`.
- **Sondas:** `src/phifm/eval/g2_sondas.py`, `scripts/medir_g2_sondas.py`.
- **Poder:** `scripts/poder_g2_1.py`.
- **Condição 3, contagens:** `scripts/contar_condicao3.py`.
- **A 8B no Kaggle:** `kaggle/g2_8b_preparo.py`, `kaggle/g2_8b_medida.py`,
  `scripts/publicar_g2_8b.py`, `scripts/trazer_g2_8b.py`.

## 10. De onde vem cada número

Todos estão em `data/processed/avaliacao/`:
- **G2.1:** `g2_teste_1.7B_base_veredito.json` e `g2_teste_8B_base_veredito.json`.
- **MMLU:** `g2_mmlu_teste_*_base.json`.
- **IFEval:** `g2_ifeval_teste_*_base.json`.
- **EvalPlus:** `g2_evalplus_teste_*_base.json`.
- **KL:** `g2_kl_1.7B.json`, `g2_kl_8B.json` e `g2_kl_8B_cuda.json`.
- **Auditoria do corretor:** `g2_auditoria.json`.
- **Sondas:** `g2_sondas_dev_1.7B_base.json`, `g2_sondas_teste_1.7B_base.json` e
  `g2_sondas_teste_8B_base.json`.
- **Poder:** `g2_poder_g2_1.json`.
- **Condição 3:** `g2_condicao3_contagens.json`.

Os números do dev sobre tipo de resposta, tercil e acerto (§4.2) e as contagens da lista
híbrida e do placebo (§4.4, §4.5) vieram de contagens automáticas, descritas no DOC-12
§3.7.4 itens 28, 30 e 31, e corrigidas no item 33. Os scripts do dev não estão versionados;
as contagens da híbrida e do placebo são reproduzidas pelo contador versionado (item 35).
A reprodutibilidade (§5) está no item 28, e as retomadas, no livro de acessos
(`g2_acessos.jsonl`). A simulação de 39% contra 84% (§4.2) é da revisão adversarial descrita
no item 28, e não tem script; a versão com script está no `scripts/poder_g2_1.py` (item 35).

## 11. Citações

Todas foram conferidas na fonte primária, nas páginas do arXiv:
- **em 2026-11-18, por mim:** o Qwen3 Technical Report (arXiv 2505.09388: MATH 60,80 na
  8B-Base, Tab. 6, e 43,50 na 1.7B-Base, Tab. 8; 36 T fichas para todos os tamanhos), o
  UGPhysics (2502.00334v4, Tab. 5: 22,69 contra 22,55) e a MathCoder2 (2410.08196, Tab. 2);
- **em 2026-12-01, por três conferentes e por mim**, que reli em texto literal as tabelas:
  DeepSeekMath (2402.03300), Qwen2.5-Math (2409.12122), MathPile (2312.17120), Rho-1
  (2404.07965), MegaMath (2504.02807), OctoThinker (2506.20512), MAmmoTH2 (2405.03548),
  SciLitLLM (2408.15545), AstroLLaMA (2409.19750), OmniScience (2503.17604), Ibrahim et al.
  (2403.08763), Llama-3-SynE (2407.18743), SciGLM (2401.07950) e Biderman et al.
  (2405.09673);
- **em 2026-12-01, só pelo conferente**, em texto literal: Minerva (2206.14858), Llemma
  (2310.10631) e InternLM2-Math (2402.06332);
- **em 2026-12-21, numa revisão adversarial** (dois revisores de literatura e um cético, cada
  um com um verificador), que releu na fonte as citações acima e acrescentou o relatório da
  Qwen2.5 (2412.15115), as datas do PHYBench (2504.16074) e do relatório da Qwen3, e os
  casos que a primeira conferência tinha deixado de fora. Ela corrigiu a leitura do
  OmniScience (Tab. 3 na v1, Tab. 4 na v4).

As conferências de 2026-12-01 e 2026-12-21 corrigiram o §7 (DOC-12 §3.7.4 item 34).
