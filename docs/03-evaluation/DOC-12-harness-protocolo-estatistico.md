# DOC-12 — Harness de Avaliação e Protocolo Estatístico

**Projeto:** ΦFM — Phi Foundation Models para Física
**Status:** `RASCUNHO v0.1` — aguardando revisão do Stage-Gate 11
**Cobre:** entregável solicitado **11** (pipeline de avaliação); **encerra a Fase 3**
**Depende de:** [DOC-00 §6](../00-foundations/DOC-00-project-charter.md), [DOC-10](../02-models/DOC-10-raciocinio-verificacao-ferramentas.md), [DOC-11](DOC-11-physbench.md)
**Data:** 2026-08-03

---

## 1. A tese: o protocolo importa mais que os números

O DOC-11 define **o que** medir. Este define **como medir sem se enganar**.

A literatura de LLMs está cheia de comparações que não se sustentam: sementes únicas, ausência de intervalos de confiança, baselines convenientes, escolha post hoc da métrica que favorece, contaminação não reportada. Nada disso é fraude — é ausência de protocolo.

> Este programa faz alegações comparativas contra modelos publicados. **Uma alegação sem protocolo estatístico não é resultado, é anedota.** O DOC-00 §6 estabeleceu seis regras de integridade; este documento as torna executáveis e verificadas em CI.

---

## 2. Arquitetura do harness

```mermaid
flowchart LR
    A["configs/eval/*.yaml<br/>experimento imutável"] --> B[Runner]
    B --> C["Adaptador de modelo<br/>vLLM · SGLang · HF · API"]
    C --> D[Geração]
    D --> E["<b>Corretor</b><br/>verify/ · juiz · exato"]
    E --> F["<b>Estatística</b><br/>bootstrap · pareado · FDR"]
    F --> G["Relatório versionado<br/>+ manifesto de reprodução"]
    H[("Registro de<br/>contaminação")] --> G
    I[("Contador de<br/>avaliações privadas")] --> G

    classDef core fill:#1b4d3e,stroke:#4ade80,color:#e6fff4
    class E,F core
```

Construído sobre o **lm-evaluation-harness** da EleutherAI, estendido com nossos corretores. Não reimplementamos infraestrutura de avaliação (P6) — estendemos a que a comunidade já audita.

**Requisito estrutural:** o corretor (`E`) é **o mesmo `verify/`** usado como recompensa de RLVR. É a imposição em código do princípio P3 e a razão de `eval.grading` importar de `verify` no DAG de módulos do DOC-01 §4.3.

---

## 3. Protocolo estatístico

### 3.1 O que é reportado, sempre

| Elemento | Obrigatório |
|---|---|
| Média pontual | ✅ |
| **IC bootstrap de 95%** sobre os itens (10.000 reamostragens) | ✅ |
| Número de itens `n` | ✅ |
| Número de sementes | ✅ ≥ 3 quando há amostragem |
| Versão do conjunto de teste | ✅ |
| Taxa de contaminação | ✅ |
| Taxa de `INCONCLUSIVE` | ✅ |
| Configuração de decodificação | ✅ |

**Um número sem intervalo de confiança não é publicado.** Nem em tabela interna, nem em slide, nem em paper.

### 3.2 Variabilidade: duas fontes distintas

| Fonte | Como capturar |
|---|---|
| **Variabilidade de item** — quais problemas caíram no conjunto | Bootstrap sobre itens |
| **Variabilidade de amostragem** — o modelo é estocástico | ≥ 3 sementes; reportar média e desvio |

São independentes e ambas precisam ser reportadas. Reportar só sementes esconde que o conjunto pode ser pequeno demais; reportar só bootstrap esconde que o modelo é instável.

**Decodificação:** temperatura 0 (`pass@1` determinístico) como número principal, mais `avg@8` com temperatura 0,7 para modelos de raciocínio, onde a variância importa. **A configuração é fixada antes de rodar**, nunca escolhida depois.

### 3.3 Comparações pareadas

Comparar dois modelos nos mesmos itens é um problema **pareado**, e tratá-lo como independente desperdiça poder estatístico e infla o `n` necessário.

| Tipo de métrica | Teste |
|---|---|
| Binária (certo/errado) | **McNemar** sobre pares discordantes |
| Contínua (escore de rubrica) | Bootstrap pareado da diferença |
| Ranqueamento (recuperação) | Wilcoxon pareado |

### 3.4 Múltiplas comparações

Dezesseis tarefas × vários modelos gera muitas hipóteses. Sem correção, **algo parecerá significativo por acaso** — com 16 tarefas e α = 0,05, a chance de ao menos um falso positivo é ~56%.

**Correção de Benjamini-Hochberg (FDR)** sobre a família de testes de cada alegação. Valores `p` brutos e corrigidos são ambos reportados.

### 3.5 Tamanho de efeito, não só significância

> Uma diferença de 0,3 ponto pode ser estatisticamente significativa com `n` grande e **irrelevante na prática**. Uma diferença de 8 pontos pode não atingir significância com `n` pequeno e ser **claramente real**.

Toda alegação reporta a **diferença absoluta com IC**, e o `p` corrigido é informação secundária. Diferenças com ICs sobrepostos são descritas como **não significativas**, nunca como vitória — regra 4 do DOC-00 §6.

### 3.6 Pré-registro

Mecanismo emprestado de ensaios clínicos, e o mais eficaz contra autoengano:

> **Antes de rodar qualquer avaliação de um marco, registrar em arquivo versionado:** quais tarefas são a manchete, qual o limiar de sucesso, quais baselines entram, e qual a hipótese. O commit precede a execução.

Isso impossibilita escolher post hoc a métrica que ficou boa. `configs/eval/preregistration/` guarda esses arquivos, e o relatório final aponta para o hash do pré-registro. Se uma métrica não pré-registrada for reportada, ela é rotulada **exploratória** — legítima, mas não confirmatória.

### 3.7 A regra do portão G2 — ACEITA em 2026-10-19

> **Estado: ACEITA pelo dono em 2026-10-19, como escrita.** Na mesma data, o dono decidiu não depender do GPQA: o G2.2 fica em 3 de 4. A regra foi escrita antes de medir as bases e antes de qualquer treino. Os parâmetros estão em [`configs/eval/preregistration/g2.yaml`](../../configs/eval/preregistration/g2.yaml). As travas estão em [`src/phifm/eval/g2.py`](../../src/phifm/eval/g2.py): `REGRA_G2_ACEITA = True` e `PROTOCOLO_G2_SHA256 = None`. Nenhum item de teste é tocado antes do hash do congelamento, que é gravado depois do dev e antes da primeira geração no teste. Aceitar a regra não autoriza treinar.

A regra cobre o G2.1, o G2.2 e o G2.3 do [DOC-00](../00-foundations/DOC-00-project-charter.md). O G2.4 (citação no modo RAG) e o G2.5 (calibração) precisam de regras próprias.

#### 3.7.1 Objeto

- **O que se compara.** O **ΦGen-CPT** é o checkpoint escolhido no dev, ainda um modelo base. Ele é comparado com **a própria base**, no mesmo protocolo, no mesmo motor e com o mesmo hash de configuração.
- **Dois portões independentes:** o ΦGen-1,7B contra a Qwen3-1.7B-Base e o ΦGen-8B contra a Qwen3-8B-Base. O "1,5B" do charter é a Qwen3-1.7B-Base.
- **Escopo do G2.2.** Pela nota de escopo do DOC-00, o G2.2 vale só para a 8B.
- **Pós-treino fica de fora.** Um ΦGen pós-treinado (SFT/RLVR) precisa de regra própria, com um braço de controle (a base com o mesmo pós-treino), escrita antes do T2b.

#### 3.7.2 Benchmarks e recortes

O **G2.1 decide** com 4 benchmarks abertos, 2.528 itens de teste:

| benchmark | recorte | teste | k |
|---|---|---|---|
| UGPhysics-en | resposta única de tipo limpo (NV, EX, EQ, MC, TF, IN), sem duplicata exata: 4.480 itens | 1.999 | 3 |
| OlympiadBench | `OE_TO_physics_en_COMP`, todos os itens, em 113 agrupamentos | 236 | 8 |
| PHYBench | `fullques_v1`, os 100 com gabarito | 100 | 16 |
| SciBench-física | class 56, fund 71, thermo 66 | 193 | 8 |

O **G2.3 decide** com três medidas:
- o MMLU sem as 4 matérias de física: 13.402 itens em 53 matérias;
- o EvalPlus, HumanEval+ 164 ∪ MBPP+ 378, num total de 542 problemas;
- o IFEval, com 541 prompts.

**Relatados, não decidem:**
- o MMLU de 57 matérias e o MMLU-física (640 itens);
- o HumanEval original, com as mesmas gerações do HumanEval+;
- a decodificação gulosa nos 529 itens de física;
- o IFEval cru;
- o GPQA-diamond-física, se o GPQA vier.

**Desenvolvimento, nunca relatado como resultado:**
- o UG-dev (≈899);
- o OlympiadBench `OE_TO_physics_zh_CEE` (115), como dev do extrator;
- os 34 `_sol` do SciBench;
- o MMLU dev (285) e o validation (1.531);
- o MBPP sem as tarefas do MBPP+.

**Fora de tudo:**
- `OE_MM_*` e `TP_*`;
- o UGPhysics-zh e os itens de várias respostas do UG;
- os 400 itens do PHYBench sem gabarito;
- o SciBench multimodal;
- JEEBench, TheoremQA e PhysReason.

**Sem GPQA.** O GPQA não entra no G2.1. O agregado fica fixado com os 4 abertos e não muda se o GPQA chegar.
- **No G2.2** vale o número do charter: ≥3 vitórias entre os 5 benchmarks listados, com o GPQA não medido contando como **não vencido**. Na prática isso exige 3 de 4. Não há substituto.
- **Se o dono aceitar os termos** do GPQA **antes** de a 8B-base ser medida, ele entra no G2.2 como 5º benchmark: recorte *main* com domínio Physics (187 itens), 5-shot CoT com exemplos de Química e Biologia, k=8.
- **Se chegar depois** da medida da 8B-base, ele fica só relatado.

#### 3.7.3 Partição dev/teste, lacre e acessos

**Princípio.** Tudo o que se escolhe é escolhido em material que nunca é teste: prompt, exemplos, extrator, corretor, teto de fichas, LR e checkpoint. Depois, tudo é congelado por hash.

**UGPhysics, partição por grupos.**
- **O que é um grupo.** É um componente conexo de itens que compartilham ≥1 13-grama de palavras do enunciado. Só contam os 13-gramas presentes em 2 a 50 itens.
- **A matéria do grupo** é a do item de menor índice.
- **O sorteio**, com a semente 20261019:
  - 20% dos grupos de cada matéria vão para o **DEV**;
  - dos grupos restantes, ≈2.000 itens elegíveis vão para o **TESTE**, em proporção à matéria e sorteados por grupo;
  - o resto é a **RESERVA LACRADA**.
- **Nenhum grupo é dividido.** O código é `g2.particionar_por_grupos`.
- **Contagens e destino.** Gravada em 2026-10-19, antes de qualquer saída de modelo: dev 899, teste 1.999 e reserva 1.582, em 3.948 grupos; a subamostra do G2.2 tem 1.004 itens (sha256 `3198479e…` no `g2.yaml`). As listas de ids vão para `data/processed/avaliacao/g2_particao.json`, com hash, **no git antes de qualquer saída de modelo**.

**Os outros três ficam 100% no teste.** O dev de formato vem do OlympiadBench-zh e dos `_sol` do SciBench.

**Desenvolvimento sem olhar o teste:**
1. **Autoteste do gabarito**, automático e sem modelo. Cada gabarito, posto em `\boxed{}`, tem de dar PASS contra si mesmo. O gabarito perturbado tem de dar FAIL:
   - o numérico é deslocado por 3× a tolerância do próprio item;
   - o simbólico recebe um símbolo trocado e um +1.

   O item que falha sai dos dois braços, por id. A string de um gabarito que falhou só é olhada com o aval do dono.
2. **Extrator e corretor**, desenvolvidos com a 1,7B-base no dev (k=1), em no máximo 5 iterações. Alvos: ≤5% sem resposta e ≤3% truncado.
3. **Auditoria do corretor**, feita pelo Claude às cegas em 200 gerações do dev, com o hash dos veredictos gravado antes. Alvo: concordância ≥95% e κ ≥0,8. Se não chegar lá em 5 iterações, a medida para e o dono decide por emenda.
4. **Sanidade das outras medidas:**
   - o MMLU é validado no dev;
   - as soluções canônicas do código passam 100% e as quebradas falham;
   - o envelope do IFEval é testado em 20 instruções escritas fora do IFEval.

**Lacre.**
- **As gerações de teste** são gravadas com sha256.
- **Até o veredito do ΦGen** só se leem agregados e contadores automáticos (sem resposta, truncado, INCONCLUSIVE). Nada se lê por item.
- **Um defeito do corretor achado depois** é corrigido no dev, reaplicado às saídas gravadas **dos dois braços** e registrado como desvio.

**Livro de acessos**, em `data/processed/avaliacao/g2_acessos.jsonl`, conferido por `g2.registrar_acesso`:
- **Por tamanho:** 1 acesso para a base e 1 para o ΦGen.
- **Repetição:** 1 só, por falha operacional, com a parcial descartada e registrada.
- **A base é re-medida** se o hash da configuração mudar. Ela só vale no veredito com o **mesmo** hash do ΦGen.
- **Cada comparador do G2.2** tem 1 acesso.
- **A reserva do UG** só abre por emenda escrita.

#### 3.7.4 Protocolo de geração

**Física**
- **Formato.** Modelo base, texto corrido, sem template de chat. Cabeçalho fixo e exemplos no formato `Problem / Solution`, cada solução terminando em `The final answer is $\boxed{…}$`.
- **Decodificação.** T=0,6, top-p 0,95, sem top-k, sem min-p e sem penalidades. A semente da amostra j é `sha256('bench:id:j')`, a mesma nos dois braços. Máximo de 4.096 fichas.
- **Paradas:** `\n\nProblem:`, `\nProblem:`, `<|endoftext|>` e `<|im_end|>`.
- **Guarda de repetição** no cliente: uma janela de 32 fichas que aparece 4 vezes corta a geração, igual nos dois braços.
- **Extração.** O último `\boxed{}` de chaves balanceadas. Se não houver, o que vem depois de `final answer is`. Se não houver, a resposta é "sem resposta".
- **Nota.** A do item é a média das k amostras (avg@k). FAIL, sem resposta, truncado, INCONCLUSIVE e ERROR valem 0. A do benchmark é a média dos itens ×100.

**Exemplos few-shot**, fixos e sorteados com a semente; nenhum pode ser irmão (13-grama) de um item de teste:

| benchmark | exemplos |
|---|---|
| UGPhysics | 4 do UG-dev, de 4 matérias diferentes |
| OlympiadBench | 4 do UG-dev |
| PHYBench | 3 EX do UG-dev |
| SciBench | 3 `_sol` do próprio livro, sem os quase-duplicados de itens de teste (saem 3 no thermo) |

**Correção.** É um adaptador novo sobre `verify/`, com um comparador numérico com tolerância, que hoje falta.

| benchmark | critério |
|---|---|
| UGPhysics NV | valor completo com erro relativo ≤1e-2. Desvio declarado: o oficial compara só a mantissa, e esse critério fica relatado |
| OlympiadBench | \|Δ\| ≤ `error` (absoluto); o único item sem `error` usa 1e-2 relativo. Sem o atalho oficial de percentagem |
| PHYBench | equivalência simbólica, com variáveis positivas |
| SciBench | `math.isclose(rel_tol=0,05)`, com a escala 10^x da unidade convertida |

Cada comparação tem limite de 10 s. Estourar o limite dá INCONCLUSIVE.

**Correções de dev do corretor, registradas antes do congelamento (2026-10-19).** O autoteste do gabarito no UG-dev excluía **17,9%** dos itens, contra o limite de 5%. A regra manda consertar o parser no dev, e foi o que se fez, olhando só gabaritos de dev. Tudo vale igual nos dois braços e entra no hash do congelamento (`g2_corretor.py`, `g2_itens.py`). As correções:

1. **Tipo efetivo pela forma do gabarito no UGPhysics.** O rótulo do dataset erra:
   - 105 dos 396 itens "NV" do dev têm gabarito simbólico, que passa a ser corrigido como EX;
   - EQ do tipo `grandeza = número` vira NV pelo lado direito; EQ do tipo `grandeza = expressão` (`\kappa(p, T) = …`) vira EX pelo lado direito, porque é a definição da grandeza; EQ sem `=` vira EX;
   - no OlympiadBench, "Numerical" com gabarito simbólico vira "Expression";
   - EQ com várias equações separadas por vírgula vira várias respostas;
   - IN escrito como desigualdade é comparado como desigualdade (mesma estrição e f_resp/f_gab constante positiva).

   A linha de resposta do prompt segue o tipo efetivo.
2. **Gabarito com cálculo** (integral, soma, produtório, ∂, limite, ∇, bra-ket, diferencial explícito, barra de avaliação) **não é verificável por regra**. O parser devolve uma expressão sem o significado, por exemplo ∂S/∂p de um símbolo vira 0. O comparador devolve INCONCLUSIVE, e o autoteste exclui o item dos dois braços. Prefere-se excluir a aprovar por coincidência de lixo.
3. **Gabarito que o parser não lê** (termo espectral `{}^{3}P_{0}`) é comparado como texto normalizado.
4. **Camada de Física sobre o `parse` do verify:**
   - `\pi` vira π, porque o parser o devolvia como símbolo;
   - `e^{x}` simbólico vira exp;
   - `\mu (…)` deixa de ser lido como função;
   - `I` é símbolo, não a unidade imaginária;
   - `\dot{x}` vira um identificador próprio, para que x e ẋ não colapsem;
   - `\langle E\rangle` simples vira identificador;
   - `\operatorname{coth}` vira `\coth`;
   - módulo |X| vira √(X²), porque o `parse` do verify **descartava `\left|E\right|` em silêncio**;
   - `d` antes de comando deixa de ser lido como diferencial;
   - linha e estrela viram subscrito nomeado;
   - `\{ \}` e `[ ]` viram parênteses nas expressões;
   - graus e minutos de arco viram número;
   - `v^2_2` (sobrescrito antes do subscrito) vira `v_2^2`. Antes o subscrito se perdia, e um gabarito do OlympiadBench-zh virava **zero**, de modo que a resposta "0" passava;
   - nomes de símbolo são normalizados (`v_{2}` e `v_2` são o mesmo);
   - `\coth`, `\sech` e `\csch`, que o parser não conhece, viram recíprocas de `tanh`, `cosh` e `sinh`.
5. **Aquecimento do parser.** A primeira chamada ao parser LaTeX passava do teto de 5 s do verify no Windows, e a primeira resposta saía INCONCLUSIVE. O corretor agora aquece o parser na importação.
6. **Ordem da cascata e tempo.** A amostragem numérica vem antes do `simplify`, que só entra quando ela não decide. Antes, a mesma comparação saía PASS com a máquina livre e INCONCLUSIVE por tempo com a máquina carregada, e a correção não era reprodutível. O teto de 10 s é de relógio: quem estoura é refeito uma vez antes de virar INCONCLUSIVE. A correção da medida roda sem outra carga pesada na máquina.

7. **Revisão pelo estresse adversarial (2026-10-19).** Três agentes atacaram o corretor com respostas sintéticas sobre itens de dev: mais de 1.400 casos, achados reproduzidos e conferidos por um verificador cético. O que mudou:
   - **Falsos positivos**, que inflariam a nota:
     - O parser do SymPy, no modo padrão, devolvia só o prefixo lido: `A, B` virava A, e `X \to Y` virava X. Uma resposta com duas alternativas passava sempre que a primeira estava certa, em 28 de 31 casos. O G2 agora lê LaTeX em **modo estrito**, com parser próprio do adaptador; o do verify continua frouxo.
     - ±∞ casava com qualquer número, porque inf ≤ inf dá verdadeiro.
     - O número lido como coeficiente da frente de uma expressão simbólica: `2\sqrt{m/k}` passava contra 2. O gabarito agora é lido em modo estrito, e na resposta a unidade solta só vale se for unidade de fato (lista SI com prefixos), separada por espaço.
     - O lado esquerdo da resposta era descartado: `2M = …` passava, e `\omega = …` passava contra `\omega' = …`.
     - `f(0)` virava f·0 = 0.
     - δ(u) virava δ·u, linear no argumento.
     - Unidade com expoente elevava o número: `18,76\,\mathrm{m}^2` valia 351,9.
     - `\text{not } A` passava como A, e `5 N` como "No".
     - `\tan\frac{x}{4} e^{y}` era lido como tan(x·e^y/4).
   - **Falsos negativos:**
     - subscrito colado (`k_BT` é k_B·T);
     - variantes gregas (`\varepsilon` = `\epsilon`);
     - `\sqrt[n]{}`;
     - `m(g+a)^2` como m·(g+a)², não como função;
     - gabarito de definição `G = expr` (G uma grandeza): o que se corrige é o valor de G. Ele passa pelo lado direito, com G conferido, pela regra da equação ou isolando G na resposta. **Desvio declarado, para o dono decidir:** a regra da EQ sozinha (razão constante) reprovaria `E V^2 = \pi B u_0^2` contra `E = \pi B u_0^2/V^2`. A EQ que não é definição segue a regra à letra, só com razão constante;
     - desigualdade e `x \in` contra intervalo;
     - várias caixas e os separadores `;`, `and` e `\quad` nas respostas múltiplas;
     - separador de milhar, Unicode, siunitx, `\over`, `\cfrac`, `e^{número}`;
     - prosa e unidade em volta de expressão;
     - resposta em texto puro.
   - **Extração:**
     - a caixa de um problema novo inventado depois da resposta não vale;
     - "final answer is" depois da última caixa vence;
     - a frase final aceita o primeiro trecho matemático.
   - **Decisões declaradas:**
     - a unidade da resposta não é conferida, só o valor (a resposta em keV com o número certo passa contra GeV);
     - não há atalho de porcentagem (60,5% ≠ 0,605) em nenhum benchmark;
     - se o enunciado usa ε e ϵ como símbolos distintos, a distinção se perde.

8. **Segunda rodada do estresse (2026-10-20),** sobre a versão reescrita: 947 casos e 43 causas, quase todas confirmadas por verificador cético. Cada uma ganhou teste de regressão (`test_g2_corretor_estresse2.py`). As principais:
   - **Extração:** a frase "final answer is" só vence a caixa se começar depois do fim dela e trouxer de fato uma resposta; comentário com "not", "either", "correct" ou "larger than" não vale. O corte de continuação só age em cabeçalho de começo de linha, no eco do prompt e em "Solution:". "Refer to Problem 2.1" e "Question: is this consistent?" não cortam.
   - **Número:** o lado esquerdo é conferido também no caminho numérico. Qualificadores em `\text{}` ("less than", "not", "or zero") reprovam. Letra que é também símbolo de física (`30 T`, `7.617 kT`, `5.2 / g`, `m g h`) só vale como unidade se for a unidade declarada do item.
   - **Carregador do OlympiadBench:** `$a$, $b$` deixava um `$` solto em cada parte, e 4 itens de dev nunca passavam. Corrigido, e o autoteste passa a excluir qualquer gabarito com `$`.
   - **Torre de potências** (`10^{10^7}`): era calculada como inteiro (138 s) e deixava uma thread viva que contaminava os itens seguintes. Agora sai em 0,08 s.
   - **Leitura:** argumento de função sem parênteses vai até o primeiro operador (`\cos\theta \cdot \frac{ma}{M}` era cos de tudo); versores (`\hat r` = e_r); Unicode grego; `\operatorname{erf}(…)` vira pseudofunção.
   - **Decisões declaradas:**
     - coeficiente decimal arredondado numa resposta simbólica não passa (0,333·aT⁴ ≠ aT⁴/3; a tolerância simbólica é 1e-9);
     - nas respostas múltiplas, o casamento é em qualquer ordem, como no juiz oficial do OlympiadBench, e rótulos trocados não são conferidos;
     - de `X \pm δ`, vale o valor central;
     - a resposta numérica com unidade sem ambiguidade passa, mesmo que a unidade seja outra (não há conversão).

9. **Terceira rodada do estresse (2026-10-21),** dirigida ao código novo da segunda: 566 casos e 33 causas. Os dois atacantes terminaram, e os verificadores caíram no limite de sessão. Cada achado foi então reproduzido à mão antes da correção, e ganhou teste de regressão (`test_g2_corretor_estresse3.py`). A maior parte eram **regressões criadas pela segunda rodada**. O que mudou:
   - **Extração.** A frase "final answer is" é lida na sentença inteira:
     - não vale com condição, contrafactual ou pergunta antes dela ("Had we neglected recoil, the final answer is…");
     - não vale com "?" na mesma sentença, nem com correção na seguinte ("No, …");
     - o comentário depois do valor ("correct to three figures", "which is consistent") não a anula;
     - enchimento antes do valor ("therefore", "given by") não a anula;
     - com várias respostas, junta os n trechos da sentença, sem pedaço de unidade (`m/s$^2$`).

     O corte de continuação só age depois de já haver uma resposta. "Solution:", o eco parcial e "**Problem**" sem número não cortam.
   - **Número.**
     - A unidade declarada só sai do fim se sobrar um número puro: com unidade "a", `6/a` e `8 − 2a` não viram 6.
     - Lados vazios da cadeia (`\approx 13.06`) não contam. O lado do meio é comparado na tolerância do item. Uma expressão simbólica no meio (`v = \sqrt{2gh} \approx 80.4`) e `|v|`/`\text{speed}` no começo valem.
     - Texto em `\text{}` sai, salvo qualificador (lista negra: not, less, more, than, or, zero, between, at least…): unidade por extenso ("meters") e "°C" voltam a passar.
     - Unidade declarada comparada por tokens (`J \cdot s` = `J s`, `\AA` = Å). Letra com `/` ou `^` só vale de uma lista curta (m, s, K, N, J, W, V, A, C, Ω, Å): `h/g`, `g^{2}` e `ML^{2}` não passam.
     - `10^14` é 10¹⁴, não 10¹·4. Isso consertou também um gabarito de dev do OlympiadBench que o carregador lia errado.
     - Grupos SI depois da vírgula decimal (`48.189\,685`) se juntam.
     - Em `1.50 \pm 0.05 \times 10^{-3}`, a escala fica com o valor central.
   - **Leitura.**
     - A função nomeada usa uma cabeça reservada (`\operatorname`, `\mathrm{erf}`, `erf(` em texto), e não mais todo `F_…`. Assim, F_N(1+μ), F_0[…] e F_1(t) voltam a ser grandezas. A pseudofunção tem coeficientes num espaço de 10⁴ e um termo constante do nome; antes, cn = dn e f(0) = 1 para todo nome.
     - min e max são simétricos.
     - O argumento de função leva o subscrito aninhado (`\theta_{\mathrm{c}}`) e o expoente do átomo único: `\ln r^{2}` = ln(r²).
     - Os versores `\mathbf{i}`, `\hat{i}`, `\hat{x}` e `\mathbf{e}_r` = `\hat r` coincidem e não entram no argumento da função anterior.
     - Grega Unicode com índice colado (`ε0`) vira ε₀.
   - **Lados e intervalos.** `v(0)` não é `v`, e `B(a)` não é `B(r)`; só `v` contra `v(t)` dispensa os argumentos. Na desigualdade, a variável tem de ser grandeza solta: `\tan\alpha \le \mu` dá [tan α, ∞).
   - **V/F e letras.**
     - A polaridade oposta solta depois da primeira palavra reprova ("Yes; no", "No (yes for …)").
     - "Yes it is" e "No - the rule forbids it" passam.
     - No rótulo de alternativa, reprova a palavra que aponta para outra letra ("Maybe D", "or (B)"). O "not" ou "no" do texto da opção copiado não reprova.
   - **Texto em volta da resposta simbólica.** Só ", where …" e "i.e." saem, e só sem qualificador. "for", "with" e "since" ficam, e o parser estrito recusa: antes, "X for case 1, Y for case 2" passava pela primeira.
   - **Limitação declarada.** Bessel com índice (`J_{0}(kr)`) segue como produto, porque J₀·(…) também é corrente ou momento angular.

10. **Quarta rodada do estresse (2026-10-23):** 963 casos e 23 causas nos dois atacantes que terminaram (falsos positivos e extração). De novo, a maioria era regressão das rodadas 2 e 3. Cada achado ganhou teste de regressão (`test_g2_corretor_estresse4.py`). O que mudou:
   - **Decisão declarada: vale a ÚLTIMA caixa não vazia, como nos juízes oficiais do OlympiadBench e do UGPhysics.** A frase "final answer is" só é lida quando não há caixa. Nas rodadas 2 e 3, a frase depois da caixa podia vencê-la, e cada rodada achou furos nos dois sentidos: comentário hesitante vencendo a caixa certa, e correção legítima perdendo para a caixa intermediária. Com o few-shot terminando sempre em `The final answer is $\boxed{…}$`, a regra simples erra menos e erra igual nos dois braços. O custo: uma resposta que encaixota um resultado intermediário e dá o final só em prosa reprova. A auditoria das 200 gerações de dev (§3.7.3, item 3) mede quanto isso acontece.
   - **Caixa.** A caixa vazia e a de placeholder (`\boxed{}`, `\boxed{...}`, do eco do prompt) não contam. O envoltório que cobre a caixa inteira sai (`{D}`, `\textbf{…}`, `\mathbf{…}`).
   - **Corte de continuação.**
     - Só arma com uma resposta de fato: a linha canônica (frase e caixa na mesma linha), uma caixa que fecha o parágrafo, ou a frase que se lê sem caixa.
     - `Problem:` e o eco cortam sozinhos. O eco é a linha de resposta INTEIRA, como `g2_prompt` a gera, e um teste confere as duas listas: as linhas do OlympiadBench tinham deixado de casar.
     - `Question:`, `Example 3:`, `Exercise 1.2` e `Problem 2.` só cortam se depois vier `Solution:` ou um eco.
     - `Solution:` depois da resposta, com um enunciado inventado entre os dois, corta.
     - O corte é linear: uma geração degenerada com centenas de caixas abertas levava 15 s fora do teto.
   - **Frase sem caixa.**
     - Recusa só a condição que governa a oração dela ("Had we neglected recoil, …"); "Note that" e "does not depend" não recusam.
     - Aceita "≈", "E =" e rótulos "(1)" antes do valor.
     - Depois do valor, recusa outro valor ligado ao primeiro ("$13.06$ eV, or $12.75$ eV"), "if" e "unless" na sentença, e a retratação na sentença seguinte ("But…", "However…", "Oops"). "Actually, this agrees…" não conta.
     - Em texto puro, para no primeiro `$` ou em ", i.e.", e aceita `E = 13.06 eV` e uma expressão que começa por letra.
   - **Número.**
     - A cauda tem de ter a FORMA de unidade antes de ser comparada com a unidade do item. A comparação por tokens ignorava dígitos e operadores, e `130 \cdot 2 N`, `60–90 GeV` e `80.4^{2} m/s` passavam.
     - O `\text{}` volta a ser lista BRANCA, agora com as unidades por extenso. A lista negra da rodada 3 deixava sair "thousand", "negative", qualificador em chinês e símbolo em texto (`N_A`).
     - `\pm` reconhece a escala do central com `\cdot` e o `10^` nu.
     - O μ separado da letra da unidade (`$0.3\,\mu$m`) vale contra a unidade do item.
   - **Expressão.**
     - Resposta com cálculo (`\sum`, `\int`) reprova.
     - Torre de potências com expoente simbólico (3 níveis ou mais) é INCONCLUSIVE sem ser calculada; antes, estourava o teto e deixava a thread viva.
     - "whereas" não é "where", e a cláusula com desigualdade ou qualificador não sai.
     - Do outro lado da resposta, só letra grega, `\ell` ou letra solta valem como grandeza: `\arcsin\theta = X` não vale.
   - **V/F e letras.**
     - "No doubt", "No matter", "Correct answer is no", "False alarm" e "True only if" não decidem.
     - A oposta depois de "is" reprova ("Yes, the answer is no").
     - No rótulo de alternativa, a outra letra sozinha ("C. B") ou afirmada ("B is also correct", "B too") reprova.
   - **Segunda leva**, do atacante de falsos positivos refeito (300 casos):
     - `\text{upper bound} = 60` e `\text{error} = …`: o nome em texto do lado esquerdo não pode ser qualificador.
     - "Yes/No" e "Yes \& no" não decidem.
     - "Option D is also valid" reprova; o rótulo C seguido de "Option C" segue C.
     - O isolamento pela raiz confere a solução na equação da resposta: `\sqrt{G} = -X` não dá G = X².
     - Derivada não calculada na resposta (`\frac{Q\,d\sigma}{d\varepsilon}`) reprova.
     - `\not\in` não é intervalo.
     - A frase com alternativa entre as partes não decide ("$2$ and $8$ or $9$").
   - **O que ficou de fora.** O atacante de regressões caiu três vezes no limite de sessão. No lugar dele, a regressão foi conferida pela suíte das rodadas 1 a 3 (todas passam, com as duas mudanças de política anotadas) e pelo autoteste do dev contra a versão anterior. A recomendação é parar as rodadas aqui: cada rodada acha furos mais raros, e a auditoria das gerações reais de dev mede melhor o que falta.

11. **Autoteste do teste (2026-10-23, com o OK do dono).** Na primeira passada, o OlympiadBench-teste excluiu 22 de 236 itens (9,3%), acima do limite de 5%. A causa foi achada só por flags estruturais, sem olhar gabarito nem enunciado: em 16 itens Numerical, o campo `error` do benchmark vale 0. Com tolerância 0, a perturbação de 3× a tolerância é o próprio gabarito e passa; na medida, o comparador exigiria igualdade exata.
    - **Decisão declarada:** `error` 0 é tolerância não declarada, e vale o 1e-2 relativo do OlympiadBench sem `error` (`g2_itens.tolerancias_olympiad`). Vale igual para os dois braços.
    - **Resultado final** (`g2_autoteste.json`, todos abaixo do limite, sem morte nem reinício do trabalhador):

      | Benchmark | Itens | Excluídos | Taxa | Composição |
      |---|---|---|---|---|
      | UGPhysics-teste | 1.999 | 82 | 4,1% | 65 INCONCLUSIVE (cálculo), 12 perturbação que passa, 3 FAIL, 2 sem resposta |
      | OlympiadBench-teste | 236 | 5 | 2,1% | 4 INCONCLUSIVE e 1 perturbação que passa, em equações e expressões |
      | PHYBench | 100 | 1 | 1,0% | — |
      | SciBench-teste | 193 | 0 | 0% | — |

      Os ids excluídos saem dos dois braços.

12. **Iteração 1 do dev na GPU (2026-10-23, com o OK do dono).** Qwen3-1.7B-Base, k=1, 439 itens (300 do UG-dev sorteados, 115 do OlympiadBench-zh e os 24 do SciBench que não são exemplo), em 17 min na RX 7600. Agregados em `g2_dev_1.7B_base_it1.json`.

    | Benchmark | Acerto | Sem resposta | Truncado | Inconclusivo | Fichas médias |
    |---|---|---|---|---|---|
    | UGPhysics | 6,0% | 4,7% | 8,7% | 2,7% | 327 |
    | OlympiadBench-zh | 17,4% | 0% | 9,6% | 0% | 312 |
    | SciBench | 4,2% | 0% | 12,5% | 0% | 558 |

    O alvo de sem resposta (≤5%) foi cumprido. O de truncado (≤3%) não. O que se viu e o que mudou:
    - **Truncado.** Todos os 40 vieram da guarda de repetição, nenhum do teto de fichas. A maioria é laço de verdade do modelo. Pelo menos 5, porém, foram cortados no meio da caixa final: a guarda antiga cortava a janela de 32 fichas que aparecesse 4 vezes em QUALQUER ponto, e numa derivação a expressão longa aparece derivada, simplificada, retomada e posta na caixa. Isso pesa diferente conforme o estilo do braço. **Mudança:** a guarda corta a janela que volta 4 vezes em intervalos IGUAIS (±2 fichas), que é a assinatura do laço, ou 8 vezes de qualquer jeito. Simulada nas 40 truncadas com o tokenizador do GGUF: as 5 cortadas na caixa seguiriam gerando, e os laços continuam cortados, no máximo umas voltas depois.
    - **Sem resposta.** 2 dos 14 respondiam em texto, sem caixa ("The answer is True."). **Mudança:** a frase "The answer is X" (sem "final") também é lida quando não há caixa. Os outros 12 não deram resposta.
    - **Inconclusivo.** Os 8 eram itens que o autoteste já exclui (cálculo, gabarito sem leitura), mas a medida ainda os gerava e contava. **Mudança:** `medir_g2` não gera nem conta os ids excluídos. No teste, exige o autoteste da MESMA versão do corretor.
    - **FAIL.** Uma amostra de 40 FAIL foi conferida à mão: em todas, a extração pegou a resposta que o modelo deu, e a resposta estava errada. Nenhum defeito do corretor apareceu ali; a auditoria cega (item 3 do §3.7.3) mede isso com 200 gerações.

13. **Iteração 2 do dev (2026-10-24, com o OK do dono)**, com a guarda de laço, a frase "The answer is" e sem os itens excluídos. Outro sorteio de 300 do UG-dev. Agregados em `g2_dev_1.7B_base_it2.json`.

    | Benchmark | Acerto | Sem resposta | Truncado | Fichas médias |
    |---|---|---|---|---|
    | UGPhysics | 12,0% | 2,0% | 7,3% | 353 |
    | OlympiadBench-zh | 17,4% | 0% | 10,4% | 363 |
    | SciBench | 0% | 4,2% | 8,3% | 526 |

    - **Truncado.** As 36 truncadas pararam todas pela guarda nova, nenhuma pelo teto de 4.096 fichas, e nenhuma tinha resposta completa antes do corte. São laços do próprio modelo base, e não defeito do harness. Com a amostragem do protocolo (T=0,6, top-p 0,95, sem penalidades, igual nos dois braços), o alvo de ≤3% não é atingível pela base. **Decisão do dono (2026-10-24):** o laço vale 0, a amostragem fica como está, e o alvo de ≤3% passa a valer só para defeito do harness (teto de fichas, paradas, guarda). Se o ΦGen laçar menos, isso aparece como ganho real. O dono também aceitou as duas decisões declaradas desta etapa: vale a última caixa (item 10) e o `error` 0 do OlympiadBench é tolerância não declarada (item 11).

14. **Auditoria cega do corretor (2026-10-24, §3.7.3 item 3).**
    - **Amostra.** `scripts/auditar_g2.py sortear` escolheu 200 gerações de dev corrigidas (das iterações 1 e 2, sem truncadas e sem os itens excluídos), estratificadas: 130 do UG, 50 do OlympiadBench e 20 do SciBench. Elas foram corrigidas com o corretor atual (24 PASS, 167 FAIL, 9 sem resposta). Os ids, os veredictos e o SHA-256 deles foram gravados no commit `a821268`, ANTES do julgamento.
    - **Julgamento.** Dois juízes Claude independentes por lote de 10 leram só o enunciado, a linha de resposta, o gabarito, o critério e a geração, sem ver o veredito do corretor nem rodar código dele. Concordaram entre si nas 200, e não houve desempate.
    - **Resultado** (`g2_auditoria.json`): concordância de **99,5%** no PASS contra o resto (199 de 200) e **κ = 0,977**. O alvo (≥95% e κ ≥ 0,8) foi cumprido na primeira passada.
    - **O desacordo**, um só, é de notação: gabarito `v_m = \sqrt{2kT/m}` e resposta `v_p = \sqrt{2kT/M}`, a mesma velocidade mais provável com outro índice e massa maiúscula. Os juízes aprovaram, e o corretor reprova, porque compara símbolos (M ≠ m). **Limitação declarada:** o corretor não identifica símbolos renomeados. Isso vale igual nos dois braços.

15. **Congelamento (2026-10-24).** `scripts/congelar_g2.py`, depois da auditoria cumprida e com o autoteste da mesma versão do corretor.
    - **`g2_congelamento.json`** guarda o SHA-256 de:
      - o código da medida: corretor, itens, `subscritos.py`, `symbolic.py`, prompt, geração, correção isolada e `medir_g2.py`, mais as versões do sympy, antlr4 e mpmath;
      - os dados: partição, exemplos, autoteste e o envelope do IFEval, escrito agora (preâmbulo e 3 demonstrações sem restrições verificáveis);
      - o hash da configuração da geração da 1,7B (`e1535689…`).
    - **`g2.yaml`** recebeu a guarda de laço, os hashes dos exemplos e do envelope, o hash da configuração e o hash do congelamento (`230829b2…`).
    - **`PROTOCOLO_G2_SHA256`** = `daf804d7…`.
    - Daqui em diante, `medir_g2 teste` recusa se o g2.yaml, qualquer arquivo de código ou de dados do congelamento, ou uma versão de pacote mudar. Mudança só por emenda registrada aqui.

16. **Medida da Qwen3-1.7B-Base no teste (2026-10-24 a 25, com o OK do dono).** Hash de configuração `e1535689…`, o do congelamento. Itens sem os excluídos pelo autoteste, k = 3/8/16/8: 10.727 gerações na RX 7600. Agregados oficiais em `g2_teste_1.7B_base_veredito.json`, com o corretor congelado:

    | Benchmark | Itens | Acerto (avg@k) | Truncado | Sem resposta | Fichas médias |
    |---|---|---|---|---|---|
    | UGPhysics | 1.917 | 10,0% | 5,4% | 2,3% | 334 |
    | OlympiadBench | 231 | 4,3% | 16,0% | 2,8% | 577 |
    | PHYBench | 99 | 0,1% | 17,8% | 1,1% | 563 |
    | SciBench | 193 | 10,6% | 9,8% | 0,1% | 451 |

    Macro da base: ~6,3 pontos. O livro de acessos (`g2_acessos.jsonl`) registra a medida e 6 retomadas, todas com o mesmo hash. As interrupções e as causas foram estas:
    - **WMI.** O processo lançado por `Win32_Process.Create` entra no job do hospedeiro do WMI, com cota de 512 MB. O servidor e o Python passavam da cota, e a árvore inteira morria sem erro em log. **Mudança:** lançar pelo Explorer.
    - **Cascata minha.** Um script de comparação sem a guarda `__main__`, com o trabalhador isolado em spawn, abriu processos em cascata.
    - **Pausas e desligamento.** Duas pausas pedidas pelo dono e um desligamento do computador.
    - **Separador cru.** Uma geração trazia o caractere U+0085 cru. Os leitores congelados partem a linha nele com `splitlines()`, e a retomada parava. **Reparo:** o registro foi remontado, conferido pelo `sha256_texto`, e regravado com o caractere escapado, sem mudar o texto. Até o fim da medida, o supervisor escapou o caractere antes de cada tentativa. A correção do leitor entra na emenda 1.

17. **Emenda 1 (2026-10-26, decisão do dono).** Duas mudanças:
    - **O PR #3 do verify (ADR-0005).** O `symbolic.py` novo traduz Unicode para LaTeX, unifica as variantes de ε, θ, φ, ρ e κ, recusa números absurdos e desfaz marcadores de subscrito em nomes de função. Antes do merge, com o código do PR (`8fbc044`):
      - **Dev:** nenhum veredito mudou nas 802 gerações das iterações 1 e 2, e nenhum dos 1.047 gabaritos mudou no autoteste.
      - **Teste:** o autoteste deu as mesmas exclusões nos 4 benchmarks, e a recorreção das 10.727 gerações da base deu agregados idênticos ao oficial, com as mesmas frações de cada veredito (`g2_teste_1.7B_base_veredito_emenda1_pr3.json`).

      Efeito nulo. O PR foi mesclado em `6058d0e`, e o autoteste refeito com o código mesclado repetiu as mesmas exclusões nos 7 conjuntos.
    - **O leitor e o gravador dos jsonl de geração.** O gravador escapa U+0085, U+2028 e U+2029, e os leitores (`g2_geracao.ler_jsonl`, usado pelo `medir_g2`) separam as linhas só pelo `\n`. Assim, a falha do item 16 não volta.

    **Recongelamento** (`scripts/congelar_g2.py --emenda 1`): o script exige o g2.yaml intacto, o autoteste da versão atual e a MESMA configuração da geração (`e1535689…`), para que as gerações feitas continuem valendo. Ficaram registrados:
    - o congelamento anterior (`230829b2…`) e o protocolo anterior (`daf804d7…`), no `g2_congelamento.json` e no g2.yaml;
    - o novo congelamento, `cb7ac123…`;
    - o novo `PROTOCOLO_G2_SHA256`, `45b80630…`.

    O resultado oficial da base (item 16) não muda.

    - **Queda e retomada.** A primeira tentativa morreu às 07:31 sem erro em log nenhum, com o servidor e o Python juntos. A causa não foi achada: a outra sessão não encerrou nada, e o repositório não mata processo por nome. A retomada pulou as amostras feitas. Na agregação, a linha `erro` da requisição interrompida contava a amostra duas vezes; agora vale uma linha por amostra, e `medir_g2 dev --so-corrigir` refaz só a correção e o agregado, sem GPU.

18. **G2.3 na 1,7B: sanidades e emenda 2 (2026-10-29).**
    - **MMLU.** O dev (`medir_g2_mmlu.py dev`, 50 itens da validation sem física) deu 52% de acerto e nenhum item sem previsão. **Conferência** (§3.7.11 item 3, `g2_mmlu_conferencia_1.7B.json`): o argmax do servidor (Q8_0, `n_probs`) contra o do transformers em float32 na CPU. O bf16 na CPU desta máquina roda num núcleo só, e o float32 sobe os pesos sem perda.
      - **48 de 50 iguais.** Nos 2 desacordos, o `/tokenize` do servidor dá os mesmos ids do transformers, e as fichas ` A`…` D` são as mesmas.
      - **Os desacordos são numéricos.** As 4 letras ficam quase empatadas (entre −1,2 e −1,4 nats), e o Q8_0 com KV q8_0 desloca até 0,16 nats. Num dos dois, o servidor não repete nem a si mesmo entre chamadas (sem e com cache de prompt).
      - **Leitura declarada:** o instrumento está certo, e os desacordos valem igual nos dois braços. O que trava continua sendo a guarda do instrumento.
    - **IFEval, o envelope** (`g2_ifeval_dev_1.7B_base.json`). São 20 instruções escritas por nós (`configs/eval/g2_ifeval_dev20.jsonl`, chaves 9001–9020, com ids e kwargs oficiais), geradas gulosas no envelope:
      - as 20 param sozinhas (18 em `
# Query` e 2 em EOS), nenhuma truncada, 156 fichas em média;
      - strict 75%. As 5 falhas são do modelo (vírgula, maiúsculas, palavra proibida, frequência, parágrafos), não do envelope.
    - **EvalPlus.**
      - **Dados.** Os releases oficiais HumanEval+ v0.1.10 e MBPP+ v0.2.0, baixados com o aval do dono (1,2 MB, `g2_downloads.json`). Os espelhos do HF não servem: o prompt deles difere do oficial em 18 tarefas do MBPP+, e eles não separam as entradas base das plus.
      - **Sobreposição** MBPP × MBPP+ por `task_id` (§3.7.11 item 9): as 378 do MBPP+ estão todas entre as 974 do MBPP. Sobram 596 para o dev.
      - **Dev** (`g2_evalplus_dev_1.7B_base.json`): 20 tarefas do MBPP fora do MBPP+, no formato de prompt do MBPP+, gulosas. Nenhuma truncada, nenhuma sanitizada vazia, todas com a função pedida e com sintaxe válida.
      - **Execução** (`kaggle/g2_evalplus.py`, notebook de CPU sem internet). A célula confere o pacote pelo MANIFESTO e recusa rodar com internet. Depois roda a sanidade pelo `evalplus.evaluate` oficial: as canônicas têm de passar 100% e as quebradas de falhar 100%. Só devolve contadores. O tempo de referência das canônicas medido no Kaggle volta junto, para o outro braço usar o mesmo. **Pendente:** a rodada de dev no Kaggle, antes de gerar o teste.
      - **Sanidade gulosa, leitura declarada.** A referência de 52,70 vem do relatório do Qwen3, que chama de EvalPlus a média de HumanEval, MBPP, HumanEval+ e MBPP+. A sanidade usa essa mesma média; o que decide continua sendo o pass@1 plus nos 542.
    - **Livro de acessos.** A nota (G2.1, `mmlu`, `ifeval`, `evalplus`) entra na chave. Sem isso, o ΦGen teria um acesso só para as 4 medidas.
    - **Emenda 2** (`scripts/congelar_g2.py --emenda 2`). Entram no congelamento:
      - o código das 3 medidas, o código oficial do IFEval e a célula do Kaggle;
      - os dados: MMLU dev e teste, IFEval, EvalPlus e as 20 instruções de dev;
      - as versões de langdetect, nltk, absl-py, immutabledict, evalplus e tree-sitter.

      A configuração da geração é a mesma (`e1535689…`). O congelamento passa de `cb7ac123…` para `c96b5928…`, e o `PROTOCOLO_G2_SHA256`, de `45b80630…` para `5d848f12…`.

19. **G2.3 da Qwen3-1.7B-Base no teste (2026-10-29).** O congelamento é o da emenda 2, e cada medida tem o seu acesso no livro (nota).
    - **MMLU** (`g2_mmlu_teste_1.7B_base.json`, hash `97544733…`, 16 min na RX 7600). Nenhum dos 14.042 itens ficou sem previsão.

      | Recorte | Itens | Acerto |
      |---|---|---|
      | **Sem física (decide)** | 13.402 | **62,72%** |
      | MMLU-57 | 14.042 | 62,63% |
      | Física | 640 | 60,78% |

      **Guarda do instrumento:** o MMLU-57 deu 62,63, contra a referência de 62,63 ± 3. Passa.
    - **IFEval** (`g2_ifeval_teste_1.7B_base.json`, no envelope; o hash das amostras é `48d6715c…`):

      | Corrida | Prompts × k | Prompt strict | Loose | Instrução strict | Truncadas |
      |---|---|---|---|---|---|
      | **Amostras k=16 (decide: strict médio)** | 541 × 16 | **35,28%** | 36,86% | 46,78% | 11,3% |
      | Gulosa no envelope | 541 | 35,86% | 37,71% | 48,44% | 20,5% |
      | Crua e gulosa (relatada) | 541 | 21,81% | 24,58% | 33,09% | 44,7% |

      As truncadas são quase todas laço cortado pela guarda; o teto de 1.280 fichas pega só 99 das 8.656 amostras. O livro registra a medida e 3 retomadas, todas com o mesmo hash. O PC caiu 3 vezes durante a medida:
      - **11:43 e 17:20:** reinício sem desligamento (Kernel-Power 41, sem tela azul registrada);
      - **12:53:** um desligamento iniciado pelo sistema.

      Nas duas primeiras quedas o arquivo de gerações ficou íntegro. Na de 17:20, ele ganhou 1.729 bytes NUL depois da última linha completa (o NTFS estende o arquivo antes de gravar os dados). **Reparo:** só a cauda NUL saiu, por `g2_kaggle.aparar_jsonl`; nenhuma linha completa foi tocada (SHA-256 `d0821281…` → `5a7bee18…`). A amostra que não chegou a ser gravada foi gerada de novo na retomada, com a mesma semente.
    - **EvalPlus** (`g2_evalplus_teste_1.7B_base.json`). A geração foi na RX 7600, com hash `37ff0646…`. A execução foi no Kaggle, em CPU sem internet, pelo `evalplus.evaluate` 0.3.1, em 27 min:

      | Corrida | HumanEval | HumanEval+ | MBPP | MBPP+ | **Plus nas 542 (decide)** | Média dos 4 |
      |---|---|---|---|---|---|---|
      | Amostras k=10 (pass@1 = c/10) | 48,17% | 40,98% | 67,99% | 57,49% | **52,49%** | 53,66 |
      | Gulosa | 48,78% | 41,46% | 69,31% | 59,26% | 53,87% | 54,70 |

      - **Sanidade gulosa.** A média dos 4 deu 54,70, dentro de 52,70 ± 5. Passa.
      - **As 2 tarefas inatingíveis** (item 22). Sem elas, o pass@1 plus seria 52,69% nas amostras e 54,07% na gulosa. É só relatado; decide o das 542.
      - **Geração.** Saíram as 5.962 amostras, nenhuma sanitizada vazia e nenhuma sem sintaxe. Em 23 o modelo não define a função pedida. O PC foi desligado no meio (31/10, pelo menu Iniciar), e a medida retomou com o mesmo hash.
      - **Execução.** A 1ª tentativa no Kaggle parou em 17 s, na conferência do pacote: o publicador tinha deixado um `dataset-metadata.json` na pasta. Nenhuma amostra chegou a ser executada. O MANIFESTO foi remontado sem regenerar nada (as amostras têm os SHA-256 da geração), e a 2ª tentativa rodou.
    - **O G2.3 da 1,7B-base está completo:** MMLU sem física 62,72%, IFEval strict médio 35,28% e EvalPlus pass@1 52,49%.

20. **Emenda 3 e o pacote da Qwen3-8B-Base para o Kaggle (2026-10-29).** O par 8B roda no Kaggle 2×T4 (§3.7.5).
    - **Por que emendar.** Os scripts congelados traziam fixos o executável do Windows e o rótulo "RX 7600 (Vulkan)" que entra no hash. Além disso, a escolha entre medida e retomada vinha da saída gravada: uma medida morta entre o registro do acesso e a 1ª amostra seria recusada como 2º acesso.
    - **Emenda 3** (`scripts/congelar_g2.py --emenda 3`):
      - **Ambiente.** O executável e o rótulo da GPU vêm do ambiente (`G2_LLAMA_SERVER`, `G2_GPU`). Sem as variáveis, valem os da RX 7600, e o hash da 1,7B é o mesmo. O executável sem o rótulo é recusado.
      - **Medida ou retomada.** A escolha vem do livro de acessos (`g2.medida_aberta`).
      - **MMLU.** A retomada refaz os itens sem previsão (pedido que falhou), como a geração já refazia as amostras "erro". Na 1,7B não havia nenhum, e o efeito é nulo.

      A configuração da geração da 1,7B é a mesma (`e1535689…`). O congelamento passa de `c96b5928…` para `e4c0212f…`, e o `PROTOCOLO_G2_SHA256`, de `5d848f12…` para `44a6b659…`.
    - **O pacote** (`scripts/empacotar_g2_8b.py`, dataset `g2-8b`). Leva:
      - o repositório byte a byte num `repo.zip.bin`, porque o congelamento confere os bytes, o Kaggle descompacta `.zip` e descarta arquivos vazios;
      - a revisão e o SHA-256 de cada arquivo da Qwen3-8B-Base, e o Q8_0 convertido aqui, inteiro e tensor a tensor (`g2_gguf_8B.json`);
      - os binários oficiais da b11159, com SHA-256;
      - as versões congeladas dos pacotes e as da conversão local.

      Antes de fechar, o empacotador extrai o `repo.zip.bin` e confere o congelamento nele.
    - **Parte 1** (`kaggle/g2_8b_preparo.py`, CPU, sem cota de GPU):
      - instala as versões congeladas e confere o congelamento no Python da imagem, de graça;
      - baixa a 8B na revisão fixada e confere arquivo a arquivo contra os daqui;
      - converte F16 e Q8_0 com o conversor da tag, nas versões da conversão local. Os pesos do Q8_0 têm de ser os mesmos do local, tensor a tensor; se não forem, para;
      - mede a KL como na 1,7B (o mesmo texto, c=1024). Os logits do F16 vão ao Output.
    - **Parte 2** (`kaggle/g2_8b_medida.py`, T4×2).
      - **Sessão 1, sanidade.**
        - O binário é escolhido por um teste nas duas T4. O oficial traz o sm_75 só em PTX; se não gerar, a tag é compilada para sm_75 e guardada no Output.
        - Mede a KL no motor CUDA e a vazão (camadas, uma placa, um processo por placa) e confere a memória.
        - Roda os 300 do UG-dev, primeiro cortados por prazo e retomados, para testar a retomada antes do teste.
        - Para aí: o dono decide os cortes (§3.7.11 item 1) e se um servidor por placa entra (seria outra emenda).
      - **Sessões de teste.**
        - Ordem: MMLU (a guarda do instrumento antes do acesso mais caro), G2.1, IFEval e EvalPlus.
        - Prazo de 10,75 h, ou a cota restante − 0,75 h. Nenhuma etapa nova começa a menos de 1 h do prazo.
        - A etapa só conta como feita com os contadores completos: as amostras esperadas, nenhum ERROR, nenhum item sem previsão.
        - Uma guarda do MMLU reprovada, já com o MMLU completo, para tudo.
        - Uma KL acima de 0,01 barra qualquer medida.
      - **Hash entre sessões.** O rótulo da GPU leva o binário, o driver, a imagem e o Python da sessão 1. Uma sessão em outro ambiente para antes de qualquer item.
      - **Estado.**
        - Fica num zip numerado no Output (`.zip.bin`, com o SHA-256 no nome), gravado em par seguro com o ESTADO.json e salvo a cada minuto quando o livro muda.
        - A sessão N só aceita o estado da N−1.
        - O livro é juntado por registro: o do pacote mais as linhas da 8B.
        - `scripts/trazer_g2_8b.py` traz o estado e funde o livro aqui.
    - **Revisão adversarial.** Duas rodadas, com 4 e depois 2 focos e um verificador, antes de entregar. Os achados confirmados entraram acima.
    - **Pendente e declarado:**
      - As sondas S1/S2 de contaminação da 8B-base (§3.7.9) não existem em código; a 8B volta ao Kaggle para elas.
      - A correção do G2.1 da 8B roda no Kaggle (Python 3.13). A sanidade é recorrida aqui (`medir_g2.py dev --so-corrigir`), e os vereditos têm de bater.

21. **A 8B no Kaggle, parte 1: o GGUF e a KL (2026-10-30).** Enviada pela CLI do Kaggle (`scripts/publicar_g2_8b.py`), num notebook de CPU, sem cota de GPU, em 3,9 h. Resultado em `g2_8b_preparo_resultado.json`:
    - **Os pesos.** Os 14 arquivos baixados do Hugging Face na revisão fixada têm os mesmos SHA-256 dos daqui.
    - **O Q8_0.** O convertido no Kaggle (Python 3.13.15, torch 2.11.0, com transformers 5.0.0 e numpy 2.5.1 fixados) é **idêntico byte a byte** ao convertido aqui (torch 2.4.1): SHA-256 `1ee221d0…`, nenhum metadado e nenhum tensor diferente.
    - **O F16.** 16,39 GB, SHA-256 `7ce5b3de…`, em `g2_kl_8B.json`.
    - **A KL do Q8_0 contra o F16** (`g2_kl_8B.json`): **0,00174 nats** ± 0,00003, no mesmo texto e com o mesmo c=1024 da 1,7B, no `llama-perplexity` de CPU da tag. Passa a regra (≤ 0,01); na 1,7B foi 0,00317. A mesma ficha fica no topo em 98,46% das posições, e a razão de PPL é 1,0019.
    - **As versões congeladas** instalam no Python 3.13 da imagem, e o congelamento confere no Kaggle (`44a6b659…`).
    - **O que falta da KL.** Ela foi medida na CPU. A sessão 1 da parte 2 repete a medida no motor CUDA, contra os mesmos logits do F16.

22. **EvalPlus da 1,7B: a rodada de dev no Kaggle (2026-10-31).** CPU, internet desligada, `evalplus.evaluate` oficial 0.3.1, enviada pela CLI, em 4 min 21 s (`g2_evalplus_dev_1.7B_base.json`).
    - **Sanidade (§3.7.3 item 4).** As quebradas passam em 0 de 542. As canônicas passam em **540 de 542**, e não nas 100% que o protocolo pede:
      - **HumanEval/32.** É bug do avaliador oficial: no ramo especial do `find_zero`, o `continue` pula o `progress.value += 1`. Com todas as entradas certas, `details` fica vazio, e o `untrusted_check` marca FAIL. Nenhuma solução passa nesta tarefa.
      - **Mbpp/255.** Passa no *base* e falha no *plus*. A maior entrada gera 1,66 milhão de tuplas (~1,1 GB), e o avaliador roda sob RLIMIT_AS de 4 GB num processo que já traz as saídas esperadas. É a causa provável, não confirmada.
    - **Decisão do dono (2026-10-31).** Ficam as 542. As 2 tarefas contam como falha fixa nos dois braços, e o pass@1 nas 540 é relatado ao lado. O efeito é de no máximo −0,37 ponto nos dois braços, sem viés no Δ. O avaliador oficial não é alterado.
    - **Dev.** 8 das 20 tarefas do MBPP fora do MBPP+ passam. As 12 falhas, lidas, são erro de lógica do modelo; nenhuma é código cortado pela sanitização nem import perdido.

23. **A 8B no Kaggle, parte 2, sessão 1: a sanidade (2026-10-31).** Enviada pela CLI com o OK do dono, em T4×2, gastou 51 min de cota (`g2_8b_medida_resultado.json`, trazido por `scripts/trazer_g2_8b.py`).
    - **Motor.** O binário oficial da b11159 (CUDA 12.8) gera nas duas T4, com o PTX do sm_75 compilado pelo driver; não foi preciso compilar a tag. O ambiente da sessão 1 fica no rótulo da GPU, que entra no hash, e as sessões seguintes param se ele mudar: driver 580.178.04 (CUDA 13.0), Ubuntu 24.04.1, Python 3.13.15, glibc 2.39, `llama-server` com SHA-256 `4e1f5087…`.
    - **KL no motor CUDA** (`g2_kl_8B_cuda.json`): 0,00175 nats contra os logits do F16 da parte 1, e a mesma ficha no topo em 98,53%. Bate com a da CPU (0,00174).
    - **Memória.** O servidor do G2 (as flags congeladas) sobe em 4 s. Com 4 pedidos de 512 fichas, usa 5,7 GB por placa.
    - **Retomada testada.** A sanidade cortada pelo prazo em 8 min tinha 91 amostras gravadas e nenhum `llama-server` vivo. A segunda rodada retomou e terminou.
    - **Sanidade da 8B-base** (§3.7.11 item 8; `g2_dev_8B_base_it1.json`, hash `a264f076…`), k=1:

      | Benchmark | Itens | Acerto | Truncado | Sem resposta | Fichas médias |
      |---|---|---|---|---|---|
      | UGPhysics (300 do dev) | 300 | 17,7% | 3,0% | 0,3% | 335 |
      | OlympiadBench-zh | 115 | 35,7% | 1,7% | 0% | 328 |
      | SciBench `_sol` | 24 | 20,8% | 12,5% | 0% | 474 |

      Nenhuma correção morreu no teto. **Recorrigidas aqui** (Windows, Python 3.14), as 439 gerações dão os **mesmos 439 vereditos** do Kaggle (Linux, Python 3.13), com o mesmo código e as mesmas versões do corretor. A correção feita no Kaggle vale.
    - **Vazão** (`g2_vazao_8B.json`; prompt de 3.500 fichas, KV q8_0, flash attention, 4 sequências e 512 fichas geradas):
      - **78,9 fichas/s:** um servidor nas duas T4, em camadas (o congelado);
      - **50,2 fichas/s:** uma T4 sozinha;
      - **102,2 fichas/s:** um processo por T4, os dois juntos (só 1,3×).

      Com as cargas da 1,7B, a geração toda leva ~38 h com o servidor congelado e ~29 h com um servidor por placa, o que seria uma emenda. Somados o MMLU, a correção e as retomadas, são ~41 h por braço da 8B. A 8B não tem vazão suposta declarada, e a decisão dos cortes é do dono (§3.7.11 item 1).

24. **A 8B no Kaggle, sessão 2: a 1ª de teste (2026-11-03).** Rodou em T4×2 e gastou 10,75 h de cota: parou no prazo, como desenhado. O ambiente era o da sessão 1 (o mesmo driver, a mesma imagem e o mesmo binário).
    - **MMLU da 8B-base** (`g2_mmlu_teste_8B_base.json`, hash `249312fc…`, 34 min). Nenhum item ficou sem previsão.

      | Recorte | Itens | Acerto |
      |---|---|---|
      | **Sem física (decide)** | 13.402 | **76,56%** |
      | MMLU-57 | 14.042 | 76,78% |
      | Física | 640 | 81,56% |

      **Guarda do instrumento:** 76,78 contra a referência de 76,89 ± 3. Passa.
    - **G2.1.** O acesso foi registrado (`medida`, hash `a264f076…`, o mesmo da sanidade). Até o prazo, 6.247 das 10.727 amostras foram gravadas, e a sessão 3 retoma delas.
    - **Livro de acessos.** As duas linhas da 8B voltaram por `trazer_g2_8b.py` e foram juntadas ao livro daqui.

25. **A 8B no Kaggle, sessão 3, e o G2.1 da 8B-base no teste (2026-11-04).** A sessão gastou 10,75 h de cota. Ela retomou o G2.1 (a retomada está no livro, com o mesmo hash `a264f076…`) e completou as 10.727 amostras; o prazo pegou a correção.
    - **A correção foi feita aqui,** em 11 min, para não gastar cota de GPU parada. O `scripts/corrigir_g2_teste.py` chama as mesmas funções congeladas do `medir_g2.py` e recusa hash fora do livro, amostra faltando ou linha `erro`. A sanidade já tinha dado os mesmos vereditos aqui e no Kaggle (item 23), e a 1,7B também foi corrigida aqui.
    - **Resultado oficial** (`g2_teste_8B_base_veredito.json`):

      | Benchmark | Itens | Acerto (avg@k) | Truncado | Sem resposta | Fichas médias |
      |---|---|---|---|---|---|
      | UGPhysics | 1.917 | 17,8% | 2,8% | 0,1% | 329 |
      | OlympiadBench | 231 | 12,3% | 8,8% | 0,2% | 605 |
      | PHYBench | 99 | 1,1% | 9,0% | 0% | 625 |
      | SciBench | 193 | 25,3% | 5,4% | 0% | 446 |

      Macro da 8B-base: ~14,1 pontos (a 1,7B fez ~6,3). Nenhuma correção morreu no teto.
    - **Para a sessão 4.** O estado leva o agregado e o marcador da etapa, montados sobre o estado que voltou do Kaggle (o mesmo livro), e a sessão pula o G2.1.

26. **A 8B no Kaggle, sessão 4 (2026-11-04).** Gastou 6,75 h de cota, o resto da semana. O ambiente era o mesmo das sessões anteriores. A sessão pulou o MMLU e o G2.1, já feitos, e começou o IFEval: o acesso está no livro (`medida`, nota `ifeval`, hash `c91b605f…`). Até o prazo, foram gravadas 8.242 das 8.656 amostras (k=16), com um só hash e nenhuma linha `erro`. A gulosa e a crua ainda não começaram. A sessão 5, depois da renovação da cota, termina o IFEval e faz a geração do EvalPlus.

27. **A 8B no Kaggle, sessão 5: o IFEval completo e a geração do EvalPlus (2026-11-07).** Gastou 2,8 h de cota, no mesmo ambiente das anteriores. A sessão pulou o MMLU e o G2.1 e retomou o IFEval; a retomada está no livro, com o mesmo hash `c91b605f…`. As duas etapas fecharam com os contadores completos.
    - **IFEval da 8B-base** (`g2_ifeval_teste_8B_base.json`, no envelope):

      | Corrida | Prompts × k | Prompt strict | Loose | Instrução strict | Truncadas |
      |---|---|---|---|---|---|
      | **Amostras k=16 (decide: strict médio)** | 541 × 16 | **54,57%** | 57,34% | 64,31% | 5,2% |
      | Gulosa no envelope | 541 | 53,79% | 55,45% | 64,15% | 10,4% |
      | Crua e gulosa (relatada) | 541 | 35,86% | 39,00% | 45,68% | 41,6% |

    - **EvalPlus, a geração** (`g2_evalplus_teste_8B_base.json`, hash `d5e343fa…`; o acesso está no livro, nota `evalplus`). Saíram as 5.420 amostras (k=10) e as 542 gulosas, nenhuma sanitizada vazia e nenhuma sem sintaxe. Em 161 das 5.962 gerações (147 amostras e 14 gulosas, quase todas do MBPP+) o modelo não define a função pedida; na 1,7B foram 23. O pacote da execução voltou com o estado (`data/processed/kaggle_g2_evalplus_8B/`).
    - **Falta para o G2.3 da 8B-base:** a execução do EvalPlus, em CPU no Kaggle e sem cota de GPU, como na 1,7B.

28. **As sondas de contaminação S1/S2 em código, a decisão do dono sobre a condição 3 e a emenda 4 (2026-11-07).** O item 20 deixava as sondas pendentes.
    - **Código.** `src/phifm/eval/g2_sondas.py` e `scripts/medir_g2_sondas.py`, com as fases dev e teste. O teste exige o congelamento e registra o acesso no livro, com a nota `sondas`. A 8B ganha a etapa `sondas` no Kaggle, depois do EvalPlus.
    - **Leituras declaradas do g2.yaml:**
      - tudo em fichas do tokenizer do modelo; o prompt vai ao servidor como lista de fichas, e as geradas voltam do servidor, sem retokenizar;
      - **S1:** os ≥32 valem para a metade mostrada, ou seja, enunciado de ≥64 fichas;
      - **S2:** enunciado, uma linha em branco e as primeiras round(0,4·n) fichas da solução; só vale com solução e com resto de ≥13 fichas. O SciBench do teste não tem solução, e lá só cabe a S1;
      - **suspeito:** um 13-grama da geração em qualquer posição da continuação verdadeira (o resto do enunciado na S1, o resto da solução na S2);
      - **sinal** é S1 ou S2, por item; item sem sonda aplicável nunca tem sinal;
      - gulosa e sem cache de prompt. Prompt e geração acima do contexto do slot (32.768, lido do servidor) não se aplicam; no dev, isso não acontece.
    - **Relatados, sem decidir:** alinhado (na mesma posição), cópia do prompt, maior trecho comum e o número de suspeitos com trecho de ≥32 fichas.
    - **Reprodutibilidade, medida no dev da 1,7B:**
      - com 4 slots, duas rodadas com os mesmos prompts deram gerações diferentes em 42% das sondas, e 11 de 785 sinais trocaram: o servidor junta no mesmo lote pedidos de slots diferentes;
      - com 1 slot, servidor novo e a mesma ordem, o dev refeito deu as mesmas 785 gerações, ficha a ficha, e nenhum sinal trocado;
      - a ordem conta: numa ordem diferente, ~10% das gerações mudam em alguma ficha (28 de 262), e nenhum sinal mudou em 262. Desligar o cache de prompt em RAM não muda isso (*corrigido em 2026-12-21, item 37*: o "depois da 8ª ficha" que estava aqui foi conferido só em 40 sondas);
      - as medidas, com a fonte (*acrescentado em 2026-12-21, item 37*). Vêm de scripts de rascunho de 2026-11-07, que não foram versionados; as saídas estão só na transcrição da sessão. As duas medidas acima (4 slots; 1 slot e a mesma ordem) também saíram de comparações sem script versionado, e a rodada de 4 slots é anterior à versão versionada do `scripts/medir_g2_sondas.py`, que fixa 1 slot (*acrescentado em 2026-12-23, item 37*). Num servidor novo de 1 slot, refazer 1 de cada 3 sondas aplicáveis da rodada oficial deu as mesmas gerações em 234 de 262 e os mesmos sinais em 262. Em 40 sondas: com o cache de prompt em RAM desligado, a ordem inversa repetiu 37 gerações, e cada sonda depois de um pedido longo, 34; com o cache ligado, depois de um pedido longo, 33, e nenhuma diferença apareceu antes da 8ª ficha. Apagar o slot antes de cada sonda deu duas passadas iguais nas 40, mas não protege de um pedido longo antes (31 de 40).

      **Decisão:** 1 slot, um pedido por vez, sempre na mesma ordem, a 2,3× o tempo de 4 slots (dev: 533 s). Uma retomada (um servidor novo) é ordem diferente dali em diante, e cada linha leva a marca da execução.
    - **O lacre (§3.7.3: nada se lê por item até o veredito).** No teste, as listas de ids suspeitos (as de 13 fichas e as de trecho ≥32, por benchmark e sonda) vão para `g2_saidas/sondas_teste_<modelo>_<braco>_listas.json`, fora do git, em JSON canônico. O agregado versionado leva só os contadores e o SHA-256 desses bytes. No veredito, `g2.ler_listas_lacradas` confere o hash antes de abrir.
    - **As mesmas fichas nos dois braços.** Cada sonda grava o SHA-256 das fichas mostradas e das esperadas, e o agregado grava o do conjunto (`sha256_entradas`), que tem de ser igual entre a base e o ΦGen. A 1,7B e a 8B têm o mesmo tokenizer (`c0382117…`), e a etapa do Kaggle exige da 8B o mesmo `sha256_entradas` da 1,7B.
    - **Dev da 1,7B** (`g2_sondas_dev_1.7B_base.json`; 448 itens, 896 sondas):

      | Benchmark | S1: suspeitos/aplicáveis | S2: suspeitos/aplicáveis (trecho ≥32) | União, 13 fichas | Híbrida: S1 13 + S2 ≥32 |
      |---|---|---|---|---|
      | UGPhysics (300 do dev) | 24/218 | 117/295 (14) | 128 (43%) | 37 (12%) |
      | OlympiadBench-zh | 2/102 | 22/115 (1) | 24 (21%) | 3 (3%) |
      | SciBench `_sol` | 7/22 | 26/33 (6) | 27 (82%) | 11 (33%) |

    - **O que o dev mostra** (*corrigido em 2026-12-01, item 33*). Na S2, o 13-grama casa sobretudo pedaços de LaTeX: 13 fichas de fórmula são poucos símbolos (numa leitura de 40 exemplos, item 37). A cópia do prompt explica pouco (16 dos 117 suspeitos S2 do UG). No UG, a S2 marca 48% dos itens de resposta EX, 38% dos NV e 30% dos outros, pelo rótulo de tipo do UGPhysics (pelo tipo efetivo do corretor, 50%, 33% e 7%), e 19%, 41% e 59% por tercil do tamanho do resto da solução. Essas contagens e a tabela abaixo saem do `scripts/contar_sondas_dev.py` (`g2_sondas_dev_contagens.json`; *acrescentado em 2026-12-21, item 37*).

      **Com o acerto, não há relação demonstrada.** São 6 comparações nos itens de dev em comum com as rodadas k=1 do G2.1 em que a S2 se aplica (Fisher bilateral, sem correção para múltiplas comparações): nenhuma é significativa, e o sinal varia. No UG, saem os itens com resto de solução abaixo de 13 fichas: 1 na iteração 1 da 1,7B e 2 na iteração 2. Contando também esses itens, a primeira linha seria 0/44 contra 6/62, p = 0,04 sem correção (*corrigido em 2026-12-21, item 33*). As marcas são as da sonda da 1,7B; nas linhas da 8B, o acerto é o da 8B nos itens que a sonda da 1,7B marcou.

      | Rodada (k=1) | Benchmark | Marcados pela S2 que acertam | Não marcados que acertam | p |
      |---|---|---|---|---|
      | 1,7B, iteração 1 | UGPhysics | 0/44 (0%) | 5/61 (8%) | 0,07 |
      | 1,7B, iteração 2 | UGPhysics | 3/39 (8%) | 7/56 (12%) | 0,52 |
      | 8B, iteração 1 | UGPhysics | 5/41 (12%) | 8/46 (17%) | 0,56 |
      | 1,7B, iteração 1 | OlympiadBench-zh | 5/22 (23%) | 15/93 (16%) | 0,53 |
      | 1,7B, iteração 2 | OlympiadBench-zh | 7/22 (32%) | 13/93 (14%) | 0,06 |
      | 8B, iteração 1 | OlympiadBench-zh | 8/22 (36%) | 33/93 (35%) | 1,00 |

      No SciBench `_sol`, só 4 itens não foram marcados: não há comparação.
    - **Revisão adversarial.** Duas rodadas, com 4 e depois 3 focos e verificadores céticos. Parte dos verificadores caiu por limite de uso, e os achados sem voto foram conferidos no código pelo Claude. Entraram:
      - a trava do congelamento recusa arquivo listado e não congelado;
      - o lacre por hash;
      - o teto lido do servidor;
      - a retomada à prova de queda de energia, lendo as sondas feitas antes do registro no livro;
      - o código das sondas no hash da configuração;
      - `--braco` só `base`, até a emenda do ΦGen;
      - o laço para depois de 3 erros seguidos ou com o servidor fora do ar;
      - o livro de acessos com fsync e recusa de linha corrompida;
      - o motivo e a regra da emenda com escape, tudo conferido antes de gravar;
      - o publicador recusa pacote velho;
      - as sondas da 8B só começam com 4,5 h de prazo.
    - **Decisão do dono (2026-11-07), antes de qualquer sonda no teste.** A condição 3 do G2.1 usa a lista **híbrida**: a S1 com 13 fichas e a S2 só com trecho comum de ≥32 fichas (`g2.sinal_da_condicao_3`, montada em `g2.memorizacao_nova`). As listas de 13 fichas nas duas sondas continuam lacradas e relatadas (leitura A). Numa simulação feita na revisão, com ganho verdadeiro de +13 e as marcas novas caindo 3× mais nos itens que melhoraram, a regra com 13 fichas passaria em 39% das vezes, contra 84% com marcas ao acaso. *(Corrigido em 2026-12-01, item 33: a pergunta que o dono respondeu trazia números trocados e omitia a ressalva da revisão; a simulação é um cenário de estresse, que não foi reproduzido. A versão com script, no item 35, com 13 fichas e +13 nominal, passa em 7% e 2% das vezes com as marcas 3×, e em 93% e 65% com as marcas ao acaso; com as marcas ao acaso, a 1,7B passa mais que os 84% da revisão (*corrigido em 2026-12-21, item 37*).)*
    - **Emenda 4** (`scripts/congelar_g2.py --emenda 4 --motivo … --regra …`). O código das sondas entra no congelamento, e a regra da condição 3 entra no g2.yaml, no registro da emenda. A configuração da geração da 1,7B é a mesma (`e1535689…`). O congelamento passa de `e4c0212f…` para `cc65abf9…`, e o `PROTOCOLO_G2_SHA256`, de `44a6b659…` para `ff210a62…`. O dev refeito com o código congelado deu as mesmas listas da rodada anterior (SHA-256 `0e808ce6…`).

29. **EvalPlus da 8B-base no teste: o G2.3 da 8B-base está completo (2026-11-15).** A execução foi no Kaggle com o aval do dono, em CPU sem internet, pelo `evalplus.evaluate` 0.3.1 (`g2_evalplus_teste_8B_base.json`; a geração tem o hash `d5e343fa…`, item 27):

      | Corrida | HumanEval | HumanEval+ | MBPP | MBPP+ | **Plus nas 542 (decide)** | Média dos 4 |
      |---|---|---|---|---|---|---|
      | Amostras k=10 (pass@1 = c/10) | 71,10% | 63,66% | 75,69% | 64,23% | **64,06%** | 68,67 |
      | Gulosa | 70,73% | 63,41% | 75,66% | 64,02% | 63,84% | 68,45 |

    - **Sanidade gulosa.** A média dos 4 deu 68,45, dentro de 67,65 ± 5. Passa.
    - **As canônicas** passam em 540 de 542, as mesmas da 1,7B (HumanEval/32 e Mbpp/255), e as quebradas em 0.
    - **As 2 tarefas inatingíveis** (item 22). Sem elas, o pass@1 plus seria 64,30% nas amostras e 64,07% na gulosa. É só relatado; decide o das 542.
    - **O G2.3 da 8B-base está completo:** MMLU sem física 76,56%, IFEval strict médio 54,57% e EvalPlus pass@1 64,06%.

30. **As sondas S1/S2 da Qwen3-1.7B-Base no teste (2026-11-07 e 2026-11-15).** O congelamento é o da emenda 4. O acesso está no livro (`medida`, nota `sondas`, hash `d5365cd7…`), com 1 slot e a ordem fixa (`g2_sondas_teste_1.7B_base.json`).
    - **A queda e a retomada.** Na sonda 1.558, o `llama-server` caiu sem deixar erro no log, e a sonda virou uma linha `erro`. A causa não foi achada (*corrigido em 2026-12-01, item 33*): o log de eventos do Windows não registra a queda, e o driver do anti-cheat (Riot Vanguard) só carregou às 12:25:56, cerca de um minuto depois dela. O laço parou, como desenhado. A retomada de 2026-11-15 está no livro, com o mesmo hash, e refez as 3.499 sondas que faltavam num servidor novo, uma "ordem diferente dali em diante" marcada nas linhas. As 5.056 sondas estão gravadas: 1.557 da 1ª execução e 3.499 da 2ª, que refez a sonda 1.558 (a linha `erro`).
    - **O lacre.** As listas por item ficam em `g2_saidas/sondas_teste_1.7B_base_listas.json`, fora do git, com o SHA-256 `9eee1b2f…` no agregado. O conjunto das fichas sondadas tem o `sha256_entradas` `8d87b8bc…`, que a 8B tem de repetir.
    - **Resultado** (contadores; a fração é sobre as sondas aplicáveis):

      | Benchmark | S1: suspeitos/aplicáveis | S2: suspeitos/aplicáveis | União, 13 fichas | Híbrida (condição 3) |
      |---|---|---|---|---|
      | UGPhysics | 161/1.411 (11,4%) | 736/1.972 (37,3%) | 814/1.999 (40,7%) | 259 (13,0%) |
      | OlympiadBench | 95/235 (40,4%) | 86/236 (36,4%) | 150/236 (63,6%) | 104 (44,1%) |
      | **PHYBench (nulo)** | **1/99 (1,0%)** | **37/100 (37,0%)** | 38/100 (38,0%) | **7 (7,0%)** |
      | SciBench | 29/145 (20,0%) | sem solução | 29/193 (15,0%) | 29 (15,0%) |

      Sem nenhuma sonda aplicável: 15 itens do UG e 48 do SciBench (enunciado curto e sem solução). A contagem da híbrida é automática, só com os totais.
    - **Leitura (A).** No nulo, a S2 de 13 fichas marca 37%, o mesmo que no UG (37,3%) e no Oly (36,4%): no teste, ela marca no nulo o mesmo que nos outros, como o dev indicava (item 28) (*corrigido em 2026-12-21, item 37*: aqui dizia "não se distingue do acaso", sem ajustar pelo tamanho do resto da solução nem pelo tipo da resposta, de que a S2 depende). A S1 tem sinal: 1,0% no nulo contra 40,4% no OlympiadBench, 20,0% no SciBench e 11,4% no UGPhysics. É compatível com contaminação herdada nos enunciados, maior nos de olimpíada, e não a demonstra (*corrigido em 2026-12-01, item 33*). Pode ser texto previsível, e não memória: o bloco de constantes que 74 itens do OlympiadBench repetem casaria 13 fichas sem que o modelo tenha visto o item. É hipótese, e isso não foi separado (*corrigido em 2026-12-21, item 33*). O G2.1 é um delta e cancela a herdada se o CPT não a ampliar; a condição 3 (item 28) olha só a memorização nova.

31. **As sondas S1/S2 da Qwen3-8B-Base no teste: a 8B no Kaggle, sessão 6 (2026-11-16).** A sessão rodou com o aval do dono e o pacote da emenda 4, em T4×2, e gastou 2,6 h de cota, no mesmo ambiente das anteriores. Ela pulou as quatro medidas já feitas. O acesso está no livro (`medida`, nota `sondas`, hash `064f0c9a…`). As 5.056 sondas saíram numa execução só, sem nenhuma linha `erro`, com 1 slot e a ordem fixa (`g2_sondas_teste_8B_base.json`).
    - **As mesmas fichas da 1,7B.** O `sha256_entradas` é o mesmo da 1,7B (`8d87b8bc…`), como a etapa do Kaggle exige. As listas por item ficam lacradas fora do git (SHA-256 `a5a72750…`).
    - **Resultado**, com a 1,7B entre parênteses:

      | Benchmark | S1 | S2 | União, 13 fichas | Híbrida (condição 3) |
      |---|---|---|---|---|
      | UGPhysics | 191/1.411: 13,5% (11,4%) | 877/1.972: 44,5% (37,3%) | 961: 48,1% (40,7%) | 315: 15,8% (13,0%) |
      | OlympiadBench | 110/235: 46,8% (40,4%) | 102/236: 43,2% (36,4%) | 167: 70,8% (63,6%) | 121: 51,3% (44,1%) |
      | **PHYBench (nulo)** | **1/99: 1,0% (1,0%)** | **49/100: 49,0% (37,0%)** | 49: 49,0% (38,0%) | **5: 5,0% (7,0%)** |
      | SciBench | 75/145: 51,7% (20,0%) | sem solução | 75: 38,9% (15,0%) | 75: 38,9% (15,0%) |

    - **Leitura (A).**
      - No nulo, a S2 de 13 fichas sobe de 37% para 49% só com o modelo maior. O que a sonda mede não foi isolado (*corrigido em 2026-12-01, item 33*).
      - A S1 fica em 1% no nulo nos dois tamanhos. No SciBench (problemas de livro-texto), ela vai de 20% para 52%, com 37 casamentos de ≥32 fichas contra 2: é compatível com memorização que cresce com o tamanho, e não a demonstra.
    - **Placebo da condição 3** (só relatado; contagem automática, só os totais). A regra aplicada ao par, com a 8B no lugar do ΦGen e a 1,7B no lugar da base, marcaria como "memorização nova":

      | Benchmark | Com a híbrida | Com 13 fichas |
      |---|---|---|
      | UGPhysics | 112 (5,6%) | 266 (13,3%) |
      | OlympiadBench | 23 (9,7%) | 25 (10,6%) |
      | **PHYBench (nulo)** | **2 (2,0%)** | **16 (16,0%)** |
      | SciBench | 50 (25,9%) | 50 (25,9%) |

      No nulo (o PHYBench saiu no arXiv em 2025-04-22, uma semana antes dos pesos da Qwen3, e foi adaptado de exercícios, alguns públicos; supomos que ele e esses exercícios estejam fora dos dados das bases, que são privados e não foram auditados; *corrigido em 2026-12-21, item 37*), a lista de 13 fichas marcaria memorização nova em 16% dos itens, e a híbrida em 2%. O placebo mede só alarmes falsos: a sensibilidade das duas listas não foi medida, e um critério mais estrito marca sempre menos no nulo (*corrigido em 2026-12-01, item 33*). No SciBench só cabe a S1, e as duas coincidem. As contagens destas tabelas não tinham script versionado; o contador do item 35 as reproduz.
    - **As sondas das duas bases estão completas,** com as listas lacradas antes do treino. As do ΦGen (§3.7.9 C) entram por emenda, com o GGUF dele.

32. **O poder do G2.1 recalculado com as bases medidas (2026-11-16).** O §3.7.6 simulou o poder com premissas e pedia o recálculo com a base medida, sem mudar a regra (`scripts/poder_g2_1.py`, `g2_poder_g2_1.json`).
    - **Como.** As notas por item (avg@k) de cada base saem da recorreção do teste com o código congelado. Elas ficam fora do git, com hash, e só o processo as lê (lacre); a média por benchmark bate com o agregado versionado. Um ΦGen é simulado com ganho de Δ pontos em cada benchmark, e a regra é aplicada como está (`g2.decidir_g2_1`, bootstrap de 10.000), em 150 réplicas por ganho.
    - **Cenários:**
      - o ganho uniforme nos itens, o cenário mais fácil dos simulados (*corrigido em 2026-12-21, item 33*);
      - o ganho **concentrado** em 30% dos itens, sorteados. É hipótese: os 30% vêm do cenário de estresse da revisão, sem dado por trás;
      - o concentrado com marcas de memorização nova **ao acaso**, nas taxas do placebo da lista híbrida (item 31), que a condição 3 tira. É o mais favorável dos dois cenários de marcas simulados, não o mais favorável possível: marcas que caiam menos nos itens que ganham custariam menos (*corrigido em 2026-12-21, item 37*);
      - uma amostra por item no ΦGen (k=1, a "gulosa" simulada; a base fica em avg@k), com o ganho concentrado. A regra não usa k=1.

      No concentrado, o teto de nota 1 corta parte do ganho nos itens fáceis, e o Δ_macro que sai fica abaixo do nominal. A tabela está no **ganho efetivo** (o Δ_macro médio que saiu). No nominal, os 80% ficam em +11,5 e +11,7 (uniforme), +12,4 e +12,9 (concentrado), +12,5 e +13,5 (com marcas) e +13,7 e +14,6 (uma amostra por item), na 1,7B e na 8B. Os dois eixos foram escolhidos nesta ordem, depois de ver o uniforme e o nominal (*item 33*).

      | Cenário | Base | Erro-padrão do macro (+10 a +13) | Passa com +10 nominal | 80% de poder, ganho efetivo |
      |---|---|---|---|---|
      | Ganho uniforme | 1,7B | 0,37–0,40 | 2,7% | +11,3 |
      | | 8B | 0,39–0,41 | 0% | +11,4 |
      | **Ganho concentrado (hipótese)** | 1,7B | 0,63–0,78 | 1,3% | **+12,2** |
      | | 8B | 0,63–0,77 | 0% | **+12,1** |
      | Concentrado + marcas do placebo | 1,7B | 0,63–0,77 | 0% | +12,2 |
      | | 8B | 0,64–0,77 | 0,7% | +12,6 |
      | Uma amostra por item no ΦGen (k=1), concentrado; não é a regra | 1,7B | 1,13–1,26 | 2,0% | +13,5 |
      | | 8B | 1,19–1,29 | 0% | +13,5 |

    - **Leitura.**
      - Só os cenários com o ganho concentrado, com ou sem as marcas ao acaso, caem na faixa declarada, e só no ganho efetivo (*corrigido em 2026-12-01 e em 2026-12-21, item 33*). Eles foram escolhidos depois, e a simulação original não está versionada: isso não é uma confirmação. Com o ganho concentrado, o erro-padrão perto do limiar fica em 0,63–0,78 (declarado: 0,72–0,92, que ele só toca na metade de cima), e a regra passa com 80% de chance a partir de +12,2 e +12,1 de ganho efetivo (declarado: +12,0 a +12,6 de ganho verdadeiro). No nominal, que é o ganho verdadeiro do script, a 8B fica fora: +12,9 sem as marcas e +13,5 com as marcas ao acaso (*corrigido em 2026-12-21, item 37*). O uniforme fica abaixo da faixa: +11,3 e +11,4, com erro-padrão de 0,37–0,41. Com uma amostra por item no ΦGen, o erro-padrão é 1,13–1,29, abaixo do declarado para a gulosa (1,57–1,83): a previsão não se cumpriu, mas a simulação deixa a base em avg@k, e não é a mesma conta. Com +10 nominal, a regra passa em 0–2,7% das vezes, conforme o cenário (0–1,3% com o ganho concentrado; declarado: 2,5%).
      - A condição 3 com a lista híbrida, **com marcas ao acaso**, custa pouco: +0,15 na 1,7B e +0,25 na 8B, medido nas mesmas réplicas (*corrigido em 2026-12-21, item 37*: o "nada na 1,7B e +0,5 na 8B" que estava aqui comparava cenários com sorteios diferentes). Os quatro cenários com marcas sorteiam as mesmas réplicas, e nelas a regra sem a condição 3 é a condição 1, porque a condição 2 passa em todas as réplicas de +8 a +16. É o mais favorável dos dois cenários de marcas simulados. Com as marcas 3× mais prováveis nos itens que ganham, ela custa +2,0 na 1,7B e +1,7 na 8B (item 35).
      - A amostragem a T=0,6 (avg@k) vale o que custa: entre +10 e +13, uma amostra por item no ΦGen aumenta o erro-padrão em 62% a 88% (~70% com +12) e empurra os 80% para +13,5 (*corrigido em 2026-12-21, item 33*).
    - **O que isso pede do ΦGen.** Para passar com 80% de chance, ele precisa de +11,3 a +12,6 pontos de ganho efetivo no macro sobre a própria base, conforme o cenário: +11,3 e +11,4 com o ganho uniforme, simulado sem as marcas, e +12,2 e +12,6 com o ganho concentrado e as marcas ao acaso (*corrigido em 2026-12-21, item 37*). Com as marcas 3× mais prováveis nos itens que ganham, ~+14 com a lista híbrida (item 35). Com ~+12, a 1,7B iria de ~6,3 para ~18,3, e a 8B de ~14,1 para ~26 (*corrigido em 2026-12-21, item 33*).
    - **Erro de Monte Carlo e de interpolação.** Com 150 réplicas, o poder tem erro-padrão de ~3 pontos a 80%, o que move o ponto de 80% em ~0,1. O ponto sai de interpolação linear numa grade de 1 ponto. Interpolando no probit (com o poder 0 e 1 levados a 1/150 da borda), ele desce nas 13 travessias de 80%, de 0,005 (a híbrida com as marcas 3×, na 8B) a 0,23 (o uniforme da 1,7B, em que o poder chega a 1,0 em +12 e o valor depende desse corte); 0,15 no concentrado da 1,7B. A interpolação linear põe a barra um pouco acima, sempre. Diferenças de poucos décimos entre cenários ficam perto dessas incertezas (*corrigido em 2026-12-21, itens 33 e 37*).

33. **Errata (2026-12-01).** Correções ao que os itens 28 a 32, o ADR-0006, o ESTADO e o rascunho do artigo do portão G2 diziam. Nenhum número medido mudou; mudou a leitura. Os textos acima foram corrigidos no lugar, com a marca deste item. O erro foi meu (Claude), e o dono decidiu a condição 3 com base nele.
    - **A pergunta da condição 3 (item 28, 2026-11-07) estava enviesada.**
      - Ela atribuía à S2 as taxas da união S1∪S2 (43%, 21% e 82% no dev). A S2 sozinha marca 40% (117/295), 19% (22/115) e 79% (26/33).
      - Ela dizia que os trechos "acompanham o estilo e o tamanho da solução, não a memória". O que se tinha era o estilo e o tamanho; a memória não foi medida.
      - Ela trazia "84% → 39%" como se fosse o efeito esperado. É um cenário de estresse da revisão, com as marcas 3× mais prováveis nos itens que melhoram, que não reproduzi e que não tinha script. A revisão dizia que o viés contra o ΦGen não estava "demonstrado nem descartado", e eu omiti.
      - Eu recomendei a híbrida sem dizer que ela **afrouxa** a condição 3 (tira menos itens e facilita passar) e que ninguém tinha medido se ela ainda pega memorização real. Depois, escrevi que "o teste confirmou a escolha": o nulo só mostra menos alarmes falsos, o que qualquer critério mais estrito daria.
    - **"A S2 mede competência, não memória"** (itens 30 e 31, ADR-0006 §7, ESTADO, rascunho) não foi demonstrado. Publiquei só as duas comparações com o acerto que combinavam com essa leitura (a 1,7B e a 8B no UG, iteração 1) e omiti a iteração 2 da 1,7B e todo o OlympiadBench-zh, que aponta para o outro lado na 1,7B (*corrigido em 2026-12-21*: eu tinha escrito que publiquei uma só). A tabela inteira está no item 28: nenhuma relação é significativa.
    - **"O PHYBench nenhum dos dois modelos viu"** é suposição pela data de publicação: ele saiu no arXiv em 2025-04-22, e o relatório da Qwen3 em 2025-05-14, sem data de corte (*datas acrescentadas em 2026-12-21*). Os dados das bases são privados e não foram auditados.
    - **"Contaminação herdada"** (S1) é compatível com os números e não foi demonstrada; o texto previsível não foi separado.
    - **O poder** (item 32). Rodei primeiro o ganho uniforme, vi um erro-padrão de 0,37 (abaixo da faixa declarada de 0,72–0,92) e só então adotei o ganho concentrado em 30% como o principal; depois, troquei o eixo do ganho nominal para o efetivo, o que levou a 8B de +12,9 para +12,1. As duas mudanças caíram na direção da faixa declarada, e escrevi "confirma". A faixa dos cenários com a regra como está é de **+11,3 a +12,6**: o uniforme, simulado sem as marcas, e o concentrado, com elas ao acaso (*corrigido em 2026-12-21*: eu tinha escrito +13,5, que vem só de uma amostra por item no ΦGen, e a regra não usa k=1; *e no item 37*: a faixa era atribuída toda às marcas ao acaso). A simulação original não está versionada.
    - **A queda de 2026-11-07** (item 30) não tem causa achada. Registrei no DOC-12, na mensagem do commit `c31a793`, na memória do projeto e ao dono que um jogo tinha aberto "no mesmo minuto". O driver do anti-cheat carregou cerca de um minuto depois da queda.
    - **As listas lacradas** foram abertas por script, para contar totais (a híbrida e o placebo), antes do veredito. O §3.7.3 permite contadores automáticos; a docstring de `g2.ler_listas_lacradas` dizia "só no veredito" e estava mais estrita que a regra (corrigida em 2026-12-21, item 35). Os scripts dessas contagens não eram versionados; o item 35 versiona o contador.
    - **A lista lacrada da 1,7B** veio de duas execuções (a queda e a retomada): não é a medida de um servidor só e uma ordem só que o item 28 descreve.
    - **O 1 slot** foi conferido por uma rodada repetida (785 de 785), num dev e numa GPU; não é prova de repetição geral. E a afirmação de que as medidas do G2.1 e do G2.3 toleram 4 slots não foi medida: todas rodaram com 4 slots e 4 pedidos simultâneos, o MMLU a temperatura 0 e as gulosas do IFEval e do EvalPlus incluídos; só as sondas usam 1 slot (*corrigido em 2026-12-21*: eu tinha citado só o G2.1 e o IFEval).
    - **O que não dá para corrigir no texto.** A mensagem do commit `c31a793`, que diz que um jogo abriu junto com a queda. O registro da emenda 4 no `g2.yaml`, que é técnico e não diz que a decisão do dono veio de uma pergunta enviesada (*acrescentado em 2026-12-21*). A docstring do `g2_sondas.py` (congelado), que diz que o trecho de ≥32 fichas "separa melhor a memória", o que não foi medido, e dá como fato que o PHYBench saiu depois dos dados da base; mudá-la mudaria o hash das sondas e pediria medir as bases de novo, então fica para a emenda que abrir o ΦGen.
    - **As conferências.** Eu disse ter conferido todos os números do ADR-0006 nos arquivos; conferi os principais. E, na literatura, só 3 das ~20 citações na fonte; as outras tinham sido lidas por um agente. A conferência de todas é o item 34.
    - **A segunda revisão (2026-12-21).** Uma revisão adversarial desta errata, com quatro revisores (os números do repositório, a literatura em duas partes e um cético) e um verificador para cada, deu 63 achados, com repetições entre os revisores; os verificadores confirmaram todos. Os de literatura estão no item 34. Os outros foram corrigidos no lugar, com a marca *corrigido em 2026-12-21*:
      - **a barra do G2.1** incluía o +13,5 de uma amostra por item no ΦGen, que a regra não usa: com a regra, é +11,3 a +12,6, conforme o cenário (itens 32 e 33, §3.7.6, ADR-0006, ESTADO e rascunho; a atribuição às marcas foi corrigida no item 37). O erro subia a barra em ~1 ponto, na direção da recomendação do ADR-0006;
      - **a compatibilidade com o declarado** só vale para o ganho concentrado e só no ganho efetivo, e a previsão declarada para a gulosa não se cumpriu (item 32);
      - **o Fisher** do item 28 conta só os itens em que a S2 se aplica, e isso não estava escrito; com todos, a primeira linha dá p = 0,04 sem correção;
      - **o bloco de constantes** (item 30) era hipótese escrita como fato;
      - **os 4 slots**: todas as medidas do G2.1 e do G2.3 rodaram assim, não só o G2.1 e o IFEval;
      - **o item 35** era citado quatro vezes sem existir, e um dos trechos dava um resultado ("custa mais") que nenhum documento relatava;
      - **esta errata** contava uma comparação publicada a favor da leitura, quando eram duas, e não dizia o que está errado no registro da emenda 4;
      - **o ESTADO** ainda dizia que a híbrida "inventaria" memorização no nulo, dava o +12,6 sem dizer que é o caso otimista e o 1 slot como regra geral;
      - **as docstrings** do `g2.py` e do `scripts/poder_g2_1.py` repetiam leituras retiradas (item 35);
      - **os arredondamentos**: a distância entre as bases é ~7,9 (não ~7,8), +12 leva a 1,7B a ~18,3 (não ~18,5), e o erro-padrão da 1,7B no concentrado com +12 é 0,73.

      Os erros, de novo, iam quase todos na direção da recomendação do ADR-0006.

34. **A conferência das citações (2026-12-01 e 2026-12-21).**
    - **A primeira conferência (2026-12-01).** Três conferentes (agentes) leram na fonte as citações do ADR-0006 e do rascunho do artigo do portão G2, menos as três que eu tinha conferido em 2026-11-18 (Qwen3, UGPhysics e MathCoder2). A ferramenta deles resume o fim das páginas longas, e o resumo errou mais de uma vez (disse que números não estavam na fonte quando estavam). Por isso reli no navegador, em texto literal, todas as tabelas citadas abaixo, menos as do Minerva, do Llemma e do InternLM2-Math, que o conferente leu em texto literal. O que estava errado, e o que a fonte diz:

      | O que escrevemos | O que a fonte diz |
      |---|---|
      | Os +12 vêm de bases fracas no domínio **e de 50 a 500 B fichas** | As bases fracas, sim: o MATH ia de 1,5 a 21,7 antes do CPT. As fichas, só em parte (*corrigido em 2026-12-21*). O Rho-1 (2404.07965, Tab. 1) leva a Mistral-7B de 11,6 a 22,2 com 15 B fichas (+10,6), e a 31,0 treinando só nas 10,5 B fichas que o método escolhe. A MathCoder2 (2410.08196, Tab. 2) leva a Mistral-7B de 13,1 a 36,7 (+23,6) e a Llama-3-8B de 21,4 a 38,4 (+17,0) com ~58 B (19,2 B, 3 épocas). A MegaMath (2504.02807, Tab. 22) leva a Llama-3.2-3B de 9,2 a 25,1 (+15,9) com 50 B |
      | Sobre base forte, rende pouco: "a Qwen2-Math ganhou +6,2 na 7B" | Com o mesmo corpus, a 1.5B ganhou **+22,7** (21,7 → 44,4), a 7B +6,2 e a 72B +9,4 (2409.12122, Tab. 2). A Qwen2-Math parte de checkpoints intermediários da Qwen2, e o "antes" da tabela é a Qwen2 final: a diferença é aproximada. O que se sustenta: nas bases com MATH ≥ 36, os ganhos que achamos vão de +2,4 (a DeepSeekMath-7B, com o corpus da MathCoder2) a +9,4 |
      | "Em olimpíada, o CPT move de 1 a 3 pontos, mesmo com ~220 B" | Citamos só a OctoThinker-3B (2,07 → 3,41 a 4,74). Na 8B, o OlympiadBench vai de 3,56 a 4,74–11,85 (+1,2 a +8,3), e na 1B, de 0,89 a 2,96–5,48 (2506.20512, Tab. 6 a 8). As bases são Llama, fracas em matemática |
      | "Com até ~4 B fichas de texto, +1,6 a +2,0" (MathPile) | Os subconjuntos vão de −2,6 a +2,0 (2312.17120, Tab. 4). O arXiv sozinho (0,38 B) leva o MATH da Mistral-7B de 10,08 a 7,50; os livros (0,56 B), a 12,10; a mistura de 4 B, a 11,70 |
      | "Os saltos em raciocínio científico vieram de QA ou destilação, **não de texto cru**" (MAmmoTH2, OmniScience) | O MAmmoTH2 (2405.03548) é ajuste em 10 M pares de pergunta e resposta tirados da web (~5 B fichas), que os autores põem entre o SFT e o CPT; na Llama-3-8B, o TheoremQA vai de 20,1 a 32,2 e o GPQA de 27,2 a 35,2 (a fonte imprime +12,2 e +8,0). No OmniScience (2503.17604, Tab. 3 na v1 e Tab. 4 na v4, e §4.3), o GPQA-Diamond vai de 0,58 (destilação direto na Llama 3.1 70B) a 0,72 (CPT de 35 B fichas de literatura científica, e depois a mesma destilação): ali, o ganho é do texto cru, medido depois da destilação |
      | "CPT de ciência em 7–8B mexe de −8 a **+4**" | Na predição de fichas do modelo base, o AstroLLaMA (2409.19750, Tab. I) vai de −7,8 a +0,3 em 7–8B (+2,1 na 70B). O SciLitLLM (2408.15545, Tab. 2) vai de +2,1 a +3,0 por benchmark (+2,6 na média), com dado geral misturado no CPT. O +4 não aparece |
      | Esquecimento: "com 5–30% de replay, perdas de 0 a −1,5; **sem isso, passam de 2**: o SciGLM perdeu 10,8 no MBPP" | A queda do SciGLM (55,8 → 45,0; 2401.07950, Tab. 6) é de ajuste por instruções, não de CPT. Em Ibrahim et al. (2403.08763, Tab. 4 e 5; 10B parâmetros, Pile → SlimPajama), o replay de 5% mexeu pouco na média de tarefas (47,53 sem, 47,68 com) e muito na perda da Pile (1,75 antes, 1,98 sem replay, 1,79 com). A Llama-3-SynE (2407.18743, Tab. 5; ~100 B) perde 1,4 no MMLU e no MBPP. A TinyLlama com 5 B fichas (mesmo artigo, Tab. 7) cai de 13,4 para 4,6 e 6,8 no MBPP |
      | LoRA: "o r=16 não aprendeu nada mensurável" | A frase é nossa, não dos autores. A tabela (2405.09673, Tab. S3) mostra o r=16 entre 0,152 e 0,165 de 0,25 a 20 B fichas, e o ajuste completo também plano até 2 B (0,152 a 0,165), subindo a partir de 4 B (0,224) até 0,293 aos 20 B |
      | DeepSeekMath, MATH +23,7 | Confere, mas junta duas tabelas: 12,5 da DeepSeek-Coder-Base-v1.5 7B sem treino de matemática (Tab. 8) e 36,2 da DeepSeekMath-Base (Tab. 2) |

      O que faltava, e pesa para o ΦGen. O corpus que o projeto tem é quase todo de artigos (93%): ~21,7 B fichas de LaTeX do arXiv (a fatia de Física do RedPajama e o LaTeX de math e cs) e 14,6 B do peS2o, mais 2,62 B de OpenWebMath, todas estimadas por caracteres (ESTADO, S3; ADR-0006 §2.4, trava 5; *o OpenWebMath foi acrescentado em 2026-12-21*).
      - **CPT só em arXiv mexeu pouco no MATH, com sinal misto nos outros testes** (*corrigido em 2026-12-21*). No DeepSeekMath (2402.03300, §5.1.2 e Tab. 8), 40 B fichas na DeepSeek-Coder-Base-v1.5 7B levaram o MATH de 12,5 a 11,5 (o corpus MathPile, mais de 85% arXiv) e 11,1 (o ArXiv-RedPajama), e o GSM8K de 29,0 a 23,6 e 28,1; o SAT, o Gaokao-MathQA e o OCW subiram. Os autores concluem que o arXiv "parece ineficaz" para o raciocínio matemático e avisam que a conclusão tem limites. No MathPile, o arXiv sozinho derrubou o MATH (acima).
      - **O efeito pode só aparecer depois de alguns bilhões de fichas.** No CPT de matemática de Biderman et al., o ajuste completo ficou 0,7 a 2,0 pontos acima da base até 2 B fichas e subiu a partir de 4 B, num experimento só (*corrigido em 2026-12-21*). O aquecimento da LR dura ~0,8 B, e as corridas de até 1 B quase não treinam na LR de pico: o artigo não separa isso do número de fichas (*acrescentado em 2026-12-21, item 37*). O piloto grátis da opção B do ADR-0006 é de 0,5–1 B.

      Confirmados como estavam: o Minerva (2206.14858: 1,5 → 14,1 com 164 B), o Llemma (2310.10631: 4,5 → 18,0 com 200 B) e o InternLM2-Math (2402.06332: 8,6 → 21,5 com 125 B). São fichas consumidas; as únicas são 38,5 B, 55 B e 31,2 B.

      Escrevi então que os erros iam todos na direção da recomendação e que a correção mudava as razões do ADR-0006, não a recomendação. A segunda conferência mostrou que a primeira ainda escolhia.
    - **A segunda conferência (2026-12-21).** Na revisão adversarial do item 33, dois revisores de literatura e o cético releram as fontes, e os verificadores confirmaram todos os achados, relendo as tabelas. O que a primeira errata escrevia, e o que a fonte diz:

      | O que a primeira errata escrevia | O que a fonte diz |
      |---|---|
      | Medido na base, o CPT "só passou de +10 em matemática, sobre bases fracas nela" | No MATH e em inglês, sim. Mas a Qwen2-Math passou de +10 sobre bases fortes no GaoKao Math Cloze, em chinês: de 37,3 a 48,3 na 7B (+11,0) e de 55,9 a 72,9 na 72B (+17,0) (2409.12122, Tab. 2); nos outros testes da mesma tabela, de −3,1 a +6,5. A OctoThinker-1B passou de +10 no MMLU-STEM partindo abaixo do acaso (de 19,90 a 35,59–38,60), e a 3B só em 2 de 4 ramos (de 38,63 a 46,32–49,73); a 8B foi de +7,6 a +9,9 (*completado em 2026-12-21, item 37*). No Minerva (2206.14858), sobre bases fracas em matemática, o MMLU-STEM subiu +13,6 e +14,8 na 8B e na 62B, e +5,2 na 540B (*completado em 2026-12-23, item 37*). Em ciência, três casos: o OmniScience (abaixo), o OCWCourses do Minerva, +10,5 na 540B (*completado em 2026-12-23, item 37*), e a Llama-3-SynE, +18,4 e +25,7 no GaoKao de química e de biologia, em chinês (2407.18743, Tab. 6), num CPT com 1,5 B fichas de pares sintéticos de pergunta e resposta; no SciEval de Física, +6,7 (*completado em 2026-12-21, item 37*) |
      | Sobre bases com MATH ≥ 36, de +2,4 a +9,4 | Confere, mas o corte é nosso e deixou de fora a Qwen2.5-Math, no mesmo artigo da Qwen2-Math: a Qwen2.5-1.5B, com 35,0 (2412.15115, Tab. 5; 2505.09388, Tab. 8), vai a 49,8 (+14,8), com um corpus de mais de 1 T fichas; a 7B vai de 49,8 a 55,4 (+5,6), e a 72B, de 62,1 a 66,8 (+4,7) |
      | A Qwen3-1.7B-Base (43,5) e a 8B-Base (60,8) ficam "acima da Qwen2.5-Math-7B (55,4)" | Só a 8B. A 1,7B fica abaixo até da Qwen2.5-Math-1.5B (49,8) |
      | O OmniScience "reforça a opção D, não a C" | Ao contrário. A mesma destilação (~1.000 exemplos com traços do DeepSeek-R1) foi aplicada aos dois braços, e o CPT de 35 B fichas de literatura científica, o tipo de corpus da opção C, somou 14 pontos. É uma medida por braço, sem IC, e a base não é avaliada depois do CPT. A Llama 3.1 70B faz 41,4 no MATH (2409.12122, Tab. 2): é uma base forte |
      | No DeepSeekMath, o arXiv sozinho tirou 1,0 e 1,4 do MATH, e os autores o acham "ineficaz" | Os autores avisam que a conclusão tem limites ("grain of salt"): não estudaram o arXiv misturado a outros dados, nem modelos maiores (§5.1.2). Na mesma Tab. 8, o SAT subiu de 40,6 para 46,9 e 50,0, o Gaokao-MathQA de 21,1 para 25,6 e 24,8, e o OCW de 6,6 para 7,0 e 7,7; o MMLU-STEM e o CMATH caíram. Na 1,3B, o MATH subiu de 3,0 para 3,3 e 3,4. O braço "MathPile" é o corpus MathPile inteiro (8,9 B, mais de 85% arXiv). E o próprio DeepSeekMath-Base tem 10% de arXiv nas 500 B |
      | O arXiv "não melhorou a matemática" | O arXiv foi boa parte das misturas que deram certo: 21,0 das 38,5 B do Minerva, 29 das 55 B do Llemma e 10% das 500 B do DeepSeekMath. Quanto ele contribuiu não foi medido |
      | MathPile: com poucas fichas, "pouco ou nada" | Nos outros cinco testes de matemática da Tab. 4, os subconjuntos vão de −5,5 a +9,1 (os livros: SAT de 47,27 a 56,36; o arXiv: MathQA de 23,51 a 18,05), e os autores leem a tabela como melhora geral. É "pouco, e com sinal incerto" |
      | Biderman et al.: o ajuste completo "só se mexeu a partir de 4 B" | É um experimento só. A tabela não traz a base; a Fig. 1C e o Ap. C.2 dão 0,145, e o ajuste completo fica 0,7 a 2,0 pontos acima dela até 2 B. O aquecimento da LR dura ~0,8 B (1.000 lotes de 192 × 4.096 fichas), e cada corrida resfria nos últimos 20%: as de até 1 B quase não treinam na LR de pico, o que o artigo não separa do número de fichas |
      | Rho-1: a Mistral-7B, +10,6 com 15 B | Confere. Faltava a TinyLlama-1.1B, na mesma tabela: o CPT comum de 15 B foi de 3,2 a 2,4 (−0,8), e o Rho-1, com 9 B fichas escolhidas, a 14,0 (+10,8) |
      | MegaMath: a Llama-3.2-3B, +15,9 com 50 B | Confere. Faltava a 1B: de 4,6 a 9,5 (+4,9) com 100 B (2504.02807, Tab. 22) |
      | Minerva 8B, +12,6 com 164 B | Faltavam a 62B (de 4,4 a 27,6, +23,2, com 109 B) e a 540B (de 8,8 a 33,6, +24,8, com 26 B) |
      | "As fichas, não": os +12 não exigem 50 a 500 B | Só em parte. O Rho-1 (15 B) e a Minerva-540B (26 B) ficam abaixo de 50 B; a MathCoder2 (~58 B) e a MegaMath (50 B), dentro da faixa antiga |
      | A Llama-3-SynE como exemplo de esquecimento | Ela também ganhou: MATH de 16,20 a 28,20 (+12,0), GSM8K de 54,40 a 60,80 e HumanEval de 36,59 a 42,07 (Tab. 5), com ~100 B, ~8 B deles de matemática (Tab. 1). O MMLU (66,60 → 65,19) e o MBPP (47,00 → 45,60) caíram, o que os autores atribuem à adaptação ao chinês. A TinyLlama do mesmo artigo treinou com LR fixa |
      | Ibrahim et al.: o replay de 5% "mexeu pouco" na média de tarefas | Faltava o antes: a média subiu de 43,45 para 47,53 sem replay e 47,68 com. Pile → SlimPajama é uma mudança fraca, não um domínio estreito |
      | A OctoThinker como CPT | É meio-treino. A fase de 200 B tem 72,5% de web de matemática reescrita por LLM e 5% de QA; o decaimento de 20 B tem 30% de QA, e o ramo Long é destilado do R1. Só a fase de 200 B deu +2,1, +1,3 e +6,2 no OlympiadBench, que é o subconjunto de matemática (notas em múltiplos de 1/675). As bases fazem 4,34, 8,24 e 21,36 no MATH, que sobe de +13,9 a +25,6 |
      | A matemática "não transfere" para a Física (UGPhysics, +0,14 na 7B) | No par de 72B, de 36,22 a 39,52 (+3,3; 2502.00334, Tab. 5). São modelos de instrução. É "transfere pouco" |
      | AstroLLaMA: CPT de ciência em 7–8B, de −7,8 a +0,3 | Na Llama-3-8B, −0,1 e +0,3. O −7,0 e o −7,8 são das duas 7B antigas, de outro grupo, com LoRA ou com dados de diálogo |
      | SciGLM: o MBPP "cai 10,8" | Na 6B. Na 32B, o MBPP vai de 58,2 a 56,6 e o SciBench de 4,29 a 5,15; os autores chamam a queda em código de pequena |
      | MAmmoTH2: TheoremQA +12,2 | A fonte imprime +12,2; a diferença dos valores impressos (20,1 → 32,2) é 12,1 |
      | DeepSeekMath, MATH +23,7 | Aproximado: as duas notas vêm de tabelas diferentes, e a Tab. 8 não diz de que checkpoint é o 12,5 |
      | O corpus "quase todo de artigos: LaTeX do arXiv e peS2o" | Faltavam os 2,62 B de OpenWebMath, o tipo de dado do CPT comum do Rho-1 e de Biderman et al. Os artigos são 93% |
      | O PHYBench, "publicado depois dos dados das bases" | É suposição. O PHYBench saiu no arXiv em 2025-04-22 (2504.16074), e o relatório da Qwen3 em 2025-05-14, sem data de corte |

      Com tudo, a seleção da primeira conferência ainda ia quase toda a favor da recomendação do ADR-0006. Ela deixava de fora casos de ganho grande (a Qwen2.5-Math-1.5B, a Minerva de 62B e de 540B, o GaoKao da Qwen2-Math), o resto da Tab. 8 do DeepSeekMath, a ressalva dos autores e o arXiv nas misturas que deram certo, e invertia a leitura do OmniScience. As exceções iam no outro sentido: a MegaMath-1B (+4,9 com 100 B) e o CPT comum do Rho-1 na TinyLlama (−0,8 com 15 B), que a teriam reforçado. E faltava uma ressalva que é nossa, não da literatura: a Qwen3 é forte em matemática e tem notas baixas nos testes do G2 (macro ~6,3 e ~14,1), sem comparação que diga se são fracas, e o padrão "base forte ganha pouco" foi medido em bases fortes no próprio teste (*corrigido em 2026-12-21, item 37*).
    - **O que isso muda no ADR-0006.** Ele foi reescrito (§2.2, §3, §4 e §5). A recomendação continua a opção A, mas pelas travas que não custam GPU e pela computação gratuita, que só chega a piloto (*corrigido em 2026-12-23, item 37*: essas são as razões que pesam mais, e a literatura entra em três das razões do ADR-0006 §5: o piloto fica onde ela viu pouco, ela não diz se a escala do plano alcança a barra, e o CPT só em arXiv deu sinal misto). A literatura deixa o resultado incerto: os casos mais parecidos apontam para os dois lados, e nenhum mede esta régua.

35. **O custo da condição 3 com as marcas concentradas, e o contador versionado (2026-12-21).** Só fatos: a lista da condição 3 continua a híbrida da emenda 4.
    - **O poder com as marcas concentradas.** O `scripts/poder_g2_1.py` ganhou três cenários sobre o ganho concentrado em 30% dos itens (item 32): as marcas ao acaso nas taxas do placebo da lista de 13 fichas, e as marcas 3× mais prováveis nos itens que ganham, com cada uma das duas listas. O 3× vem do cenário de estresse da revisão (item 28), que não tinha script, e é hipótese, sem dado por trás (`g2_poder_g2_1.json`, 150 réplicas por ganho):

      | Cenário (ganho concentrado) | 80% de poder, ganho efetivo: 1,7B | 8B | Passa com +13 nominal: 1,7B | 8B |
      |---|---|---|---|---|
      | Sem marcas novas | +12,2 | +12,1 | 97% | 84% |
      | Marcas ao acaso, híbrida | +12,2 | +12,6 | 95% | 67% |
      | Marcas ao acaso, 13 fichas | +12,3 | +12,6 | 93% | 65% |
      | **Marcas 3× nos itens que ganham, híbrida** | **+14,1** | **+14,0** | 29% | 18% |
      | **Marcas 3× nos itens que ganham, 13 fichas** | **+15,3** | **acima de +14,9** | 7% | 2% |

      Na 8B, com 13 fichas e as marcas 3×, o poder fica em 71% com +16 nominal (+14,9 efetivo), o fim da grade. Com +10 nominal, os cinco cenários passam em 0–1,3% das vezes.
    - **Leitura.**
      - Com as marcas ao acaso, as duas listas custam quase o mesmo: medido nas mesmas réplicas, +0,15 e +0,23 na 1,7B, +0,25 e +0,28 na 8B (*corrigido em 2026-12-21, item 37*); a diferença fica dentro da incerteza do ponto de 80% (item 32).
      - Com as marcas 3× nos itens que ganham, as duas custam muito (a híbrida, +2,0 na 1,7B e +1,7 na 8B, nas mesmas réplicas; *corrigido em 2026-12-21, item 37*), e a de 13 fichas custa mais: +1,3 ponto na 1,7B, e mais de +0,8 na 8B. Ela marca mais itens (no placebo, 13,3% do UG contra 5,6%, e 16% do nulo contra 2%) e, com a razão de 3×, tira mais dos itens que ganharam.
      - A simulação da revisão (com 13 fichas e +13, 39% contra 84%) não foi reproduzida, e as premissas dela não estão registradas. Com as marcas 3×, a versionada dá números mais duros (7% e 2%, contra os 39% da revisão); com as marcas ao acaso, 93% e 65%, contra os 84% (*corrigido em 2026-12-23, item 37*).
      - Onde caem as marcas de um ΦGen ninguém mediu: o 3× é tão hipótese quanto o 1× das marcas ao acaso, e a sensibilidade das duas listas não foi medida (item 31).
    - **O contador versionado.** O `scripts/contar_condicao3.py` abre as listas lacradas das duas bases, confere o SHA-256 gravado no agregado e grava em `g2_condicao3_contagens.json` só totais, sem ids: os itens com sinal por lista, base e benchmark, e o placebo. Ele reproduz todas as contagens dos itens 30 e 31 e as taxas das premissas do poder (a híbrida, a união de 13 fichas e os dois placebos). É a versão com script das contagens de 2026-11 (item 33), com testes em `tests/unit/test_contar_condicao3.py`.
    - **As docstrings que repetiam leituras retiradas**, em arquivos fora do congelamento, foram corrigidas: `g2.sinal_da_condicao_3` ("não a memória"), `g2.ler_listas_lacradas` ("abertas só no veredito") e três do `scripts/poder_g2_1.py` (o ganho concentrado "como um modelo ganha de verdade", o eixo efetivo como "o eixo honesto" e o propósito do cenário de uma amostra por item). A do `g2_sondas.py`, congelada, fica para a emenda do ΦGen (item 33).
36. **As decisões do dono sobre a condição 3 e o ADR-0006 (2026-12-21).** Nenhuma regra muda: o congelamento continua o da emenda 4 (`PROTOCOLO_G2_SHA256` = `ff210a62…`).
    - **A condição 3 fica com a lista híbrida, sem emenda 5.** Em 2026-12-01 e em 2026-12-19, o dono tinha aprovado voltar à lista de 13 fichas, a regra congelada antes da emenda 4, com a híbrida só relatada. As duas aprovações seguiram uma recomendação minha. Depois do item 35, passei a recomendar a híbrida e perguntei de novo, com os prós e os contras das duas listas na própria pergunta (*corrigido em 2026-12-21, item 37*: aqui só dizia "mudei a recomendação"):
      - a favor da híbrida: a regra não muda depois de ver os agregados do teste, porque as sondas do teste rodaram com ela em vigor. Ela marca menos no nulo (2% contra 16% no placebo) e custa menos se as marcas se concentrarem nos itens que ganham (~+14 contra +15,3 e mais de +14,9; item 35);
      - contra a híbrida: ela veio de uma pergunta enviesada (item 33), e o corte de 32 fichas nunca foi validado;
      - a favor das 13 fichas: é a regra congelada antes da emenda 4, e é mais rígida contra contaminação;
      - contra as 13 fichas: a S2 de 13 fichas não se distingue do acaso no nulo (37% e 49%; itens 30 e 31), a barra sobe mais, e a regra mudaria depois de ver os agregados do teste.

      A pergunta não dizia duas coisas, e trazia uma leitura que o item 37 retira (*acrescentado em 2026-12-21 e 2026-12-23, item 37*): que a S2 de 13 fichas "não se distingue do acaso" no nulo, sem ajustar pelo tamanho do resto da solução nem pelo tipo da resposta. A parte S2 da híbrida (trecho ≥32) também não separa o nulo: ela marca 6% e 4% no PHYBench, contra 6,0% e 7,5% no UG e 4,7% e 6,4% no OlympiadBench, e quem separa o nulo na híbrida é a S1. E, com as marcas ao acaso, as duas listas custam quase o mesmo (item 35): a pergunta contava o custo das marcas 3× duas vezes, a favor da híbrida e contra as 13 fichas, e esse custo supõe que as marcas nos itens que ganham sejam alarmes falsos; se forem memória, tirá-las é o que a condição 3 quer.

      Ninguém mediu a sensibilidade das duas listas à memória. O dono manteve a híbrida. Esta decisão também veio depois de ver os agregados do teste das duas bases (as taxas no nulo e o placebo), e isso fica registrado. As listas de 13 fichas continuam lacradas e relatadas, como a emenda 4 já previa. No veredito, a condição 3 sai também com elas, e só a híbrida decide. Como a regra não mudou, o pacote da 8B no Kaggle continua valendo.
    - **O ADR-0006 foi aceito com a opção A:** não treinar o ΦGen agora. Em 2026-12-19, o dono tinha confirmado a opção A antes da segunda conferência das citações (item 34). Refiz a pergunta com a literatura corrigida. As razões estão no §5 do ADR-0006 (*corrigido em 2026-12-21, item 37*: aqui só estavam as duas primeiras): as quatro travas que não custam GPU; a computação gratuita, que só chega a piloto (salvo a TPU v5e-8 do Kaggle, com a verificação de identidade e o porte para JAX, ou o TRC, que não é garantido); o piloto, que fica onde a literatura viu pouco; a escala do plano, em que a literatura não diz se a barra é alcançada; o corpus, quase todo de artigos, e o CPT só em arXiv, a maior parte dele, que deu sinal misto; e o que já existe, completo e publicável. O Tier 2 fica fechado até algo do §6 do ADR-0006 mudar.
37. **A revisão do rascunho do artigo (2026-12-21).** Depois das decisões do item 36, uma revisão adversarial do rascunho do artigo do portão G2, em duas frentes (os números e a consistência entre os documentos; a leitura e a literatura), com um revisor e um verificador em cada, deu 52 achados, com repetições entre as frentes. Os verificadores confirmaram todos, relendo os agregados, o código e as fontes. As correções estão no lugar, com a marca *item 37*, no rascunho, aqui, no ADR-0006 e no ESTADO. Nenhum número medido mudou.
    - **A barra do G2.1.** A faixa de +11,3 a +12,6 era atribuída às marcas ao acaso, mas a ponta de baixo vem do ganho uniforme, que foi simulado sem marcas. E o resumo do rascunho, o §3.7.6 e o ADR-0006 punham o +12,1 da 8B (o concentrado sem marcas) sob as marcas ao acaso, que dão +12,6. Os dois erros baixavam a barra.
    - **O custo da condição 3.** O "nada na 1,7B e +0,5 na 8B" comparava o cenário com marcas ao concentrado sem marcas, e os dois sorteiam réplicas diferentes: só o com marcas sorteia as marcas, e as sequências se separam. Os quatro cenários com marcas sorteiam as mesmas réplicas, e nelas a regra sem a condição 3 é a condição 1. Medido assim, a condição 3 custa +0,15 e +0,25 com a híbrida e as marcas ao acaso, +0,23 e +0,28 com a de 13 fichas, e +2,0 e +1,7 com a híbrida e as marcas 3× (itens 32 e 35).
    - **A interpolação no probit** desce o ponto de 80% nas 13 travessias, de 0,005 a 0,23. A linear sobe a barra de forma sistemática, e o texto tratava a diferença como incerteza para os dois lados (item 32).
    - **O nominal.** O rascunho dava só o +12,9 da 8B sem as marcas; com elas ao acaso, +13,5. E o "+10 exato" era nominal: de 9,4 a 10,0 de ganho efetivo, conforme o cenário.
    - **O "caso otimista".** As marcas ao acaso são o mais favorável dos dois cenários simulados, não o mais favorável possível: marcas que caiam menos nos itens que ganham custariam menos. O rótulo veio da revisão do item 33, como aviso de que o +12,6 não é conservador; o aviso fica, sem o rótulo.
    - **As decisões sobre a condição 3.** O rascunho chamava a de 2026-12-21 de "segunda decisão" e omitia as duas aprovações para voltar às 13 fichas (2026-12-01 e 2026-12-19); o ESTADO e o §3.7.9 C também. O item 36 não dizia qual era a nova recomendação (a híbrida) nem o que a pergunta omitia; isso foi acrescentado lá.
    - **O ADR-0006.** A nota do §5 dizia que as razões vêm das travas e da computação, e a lista do mesmo §5 trazia três razões da literatura; o item 36, o ESTADO e o rascunho davam conjuntos diferentes. Agora a nota diz como a literatura entra, e os quatro documentos dão a mesma lista. E a Tab. 8 do DeepSeekMath tem 7 testes além do MATH, não 6.
    - **O resumo do rascunho** dizia que a decisão de treinar estava em aberto, punha a química e a biologia da Llama-3-SynE sob "bases fortes" e trazia da literatura quase só o que favorece treinar.
    - **A literatura**, relida na fonte pelo verificador. Faltavam: na Llama-3-SynE, o SciEval de Física (+6,7) e os 1,5 B de pares sintéticos, que os autores dizem muito eficazes no raciocínio científico; no MathPile, os outros cinco testes de matemática (de −4,3 a +9,1 nos subconjuntos de 0,56 e 0,87 B); no DeepSeekMath, que o SAT tem 32 questões (os +6,3 e +9,4 são 2 e 3 delas), que o GSM8K, o MMLU-STEM e o CMATH caíram, e a 1,3B; uma comparação que sustente a Qwen3 "fraca" nestes testes, que não temos; na OctoThinker, que a 1B parte abaixo do acaso no MMLU-STEM, que a 3B só passa de +10 em 2 de 4 ramos, e a 8B (+7,6 a +9,9); no GaoKao da Qwen2-Math, a outra prova (+5,7 e −3,1); no Rho-1, a TinyLlama com as fichas escolhidas (+10,8); que o corte de 36 no MATH é nosso; no Minerva, o OCWCourses (+6,2, +7,0 e +10,5) e o MMLU-STEM, em que a 540B sobe menos; o AstroLLaMA e o SciLitLLM no §7 do rascunho; a ressalva da LR de Biderman et al. na recomendação do ADR-0006 e no rascunho; a OpenMath2 no UGPhysics (−3,4 e −6,4); e, no PHYBench, que as questões foram adaptadas de exercícios, alguns públicos, e que os pesos da Qwen3 saíram uma semana depois dele (2025-04-29).
    - **A S2 no nulo.** "Não se distingue do acaso" não ajustava pelo tamanho do resto da solução nem pelo tipo da resposta, de que a S2 depende. Agora o texto diz que ela marca no nulo o mesmo que nos outros benchmarks, e que isso não mostra que as marcas nos outros sejam acaso.
    - **O escopo do `llama-server`.** O resumo e o título do §5 do rascunho generalizavam uma medida de um motor, uma GPU e uma tag.
    - **As fontes que faltavam.**
      - A reprodutibilidade do §5 do rascunho (234 de 262, 37 de 40, 33–34 de 40) vem de scripts de rascunho de 2026-11-07, não versionados; as saídas, que estão só na transcrição da sessão, foram registradas no item 28. As duas primeiras linhas (42% e 785 de 785) também não têm script versionado de comparação, e a rodada de 4 slots é anterior à versão versionada do medidor.
      - O "lidos 40 casos" do §4.2 do rascunho é uma leitura minha, de 2026-11-07, de um trecho casado (até 110 caracteres) de cada um dos 40 primeiros exemplos de um arquivo de rascunho do dev, não versionado: todos do UG, na ordem do arquivo, sem sorteio, 34 da S2 e 6 da S1. A saída está só na transcrição; relida em 2026-12-21, dá 30 dos 34 trechos da S2 só de LaTeX, 3 com LaTeX e texto e 1 só de texto.
      - As contagens do dev (o tipo de resposta, o tercil e o acerto) não tinham script. O `scripts/contar_sondas_dev.py` as refaz dos arquivos versionados do dev e do arquivo do UGPhysics, e grava só totais em `g2_sondas_dev_contagens.json`, com testes em `tests/unit/test_contar_sondas_dev.py`. Ele reproduz as seis linhas de Fisher do item 28 e o 0/44 contra 6/62. As taxas por tipo de resposta do item 28 são pelo rótulo do UGPhysics; pelo tipo efetivo do corretor, 50%, 33% e 7%.
    - **Os metadados do `g2_poder_g2_1.json`.** O `o_que_e` falava só do ganho uniforme; a nota dos pontos de 80% era de 2026-11-18 e não valia para os três cenários novos; os `segundos` cobriam só a última execução. O `scripts/poder_g2_1.py` agora descreve os sete cenários, diz que os quatro com marcas sorteiam as mesmas réplicas, explica a origem do ponto de 80% de cada cenário e grava a data e os segundos de cada cenário novo. O arquivo foi regravado sem simular de novo: os `por_base` não mudaram.
    - **O conferidor do rascunho.** O `scripts/conferir_rascunho_g2.py` recalcula dos agregados versionados os números do rascunho que saem deles e falha se algum não estiver no texto; testes em `tests/unit/test_conferir_rascunho_g2.py`. Ficam fora dele a literatura, o §5 e o corpus.
    - **A conferência das correções (2026-12-23).** Dois agentes conferiram as correções contra os agregados e contra os 52 achados. Nenhum número medido estava errado, e 50 achados tinham chegado a todos os lugares. Dois chegaram só em parte: as listas de casos acima de +10 fora do MATH, no resumo do rascunho, no ADR-0006 §5 e no ESTADO, deixavam de fora o Minerva, a OctoThinker ou a outra prova do GaoKao, e agora dão a mesma lista. Acharam também resíduos da leitura antiga nos itens 30, 34, 35 e 36 e três frases inexatas no rascunho: as duas primeiras linhas do §5 também não têm script versionado; o §8 dava à segunda correção o que a terceira achou; e o §11 dizia que todas as fontes eram do arXiv, mas a data dos pesos da Qwen3 vem do blog da Qwen. Foram corrigidos no lugar.

      Desta vez, os erros iam nas duas direções. Na literatura, a maioria favorecia o treino; o Biderman sem a ressalva da LR, o MathPile só no MATH, o Rho-1 sem a TinyLlama e o corte de 36 sem aviso favoreciam a opção A. Nos números, a faixa e o +12,1 baixavam a barra, e a interpolação linear e o "caso otimista" a subiam. No relato das decisões da condição 3, as omissões favoreciam a híbrida.

Os defeitos do item 4 que estão no próprio `verify/` (módulo, π, carga a frio) ficam para uma correção lá, porque o verify também é a recompensa do RLVR.

**MMLU.** 5-shot com os 5 itens de dev da matéria, uma chamada por item.
- **Previsão.** A maior probabilidade entre as fichas ` A`, ` B`, ` C` e ` D`, a temperatura 0.
- **Guarda do instrumento.** O MMLU de 57 matérias da base tem de ficar a ±3 pontos de 62,63 (1,7B) e de 76,89 (8B). Fora disso, a medida para, e só se corrige bug.

**Código (EvalPlus).**
- **Geração.** Prompts oficiais para completação direta, 0-shot, k=10 a T=0,2, mais 1 gulosa. As paradas e o sanitizador são os do EvalPlus, por conjunto.
- **Acerto.** Passar em todos os testes *plus*.
- **Execução.** Num notebook de **CPU do Kaggle com a internet desligada** e sem segredos, que é uma exceção registrada ao DOC-10 §3.6. Nunca no Windows.
- **Sanidade.** A média gulosa da base fica a ±5 de 52,70 (1,7B) e de 67,65 (8B).

**IFEval.**
- **Envelope.** Texto corrido, sem fichas especiais: um preâmbulo curto e 3 demonstrações `# Query / # Answer` sem restrições verificáveis. O envelope é escrito uma vez e congelado por hash.
- **Geração.** k=16 a T=0,7, top-p 0,8 e top-k 20, mais 1 gulosa, com até 1.280 fichas.
- **Correção.** Pelo código oficial.
- **O que decide** é o *prompt-level strict* médio das amostras. O IFEval cru e guloso, como o Open LLM Leaderboard roda bases, é relatado.
- **Por que o envelope.** O template de chat mediria a familiaridade com `<|im_start|>`, que a base tem e o CPT apaga. O IFEval cru mede o hábito de emitir EOS.

#### 3.7.5 Motor e precisão

- **O motor.** É o llama.cpp `llama-server` na tag **b11159** (commit 6b790a9c2).
- **A conversão.** GGUF **Q8_0** estático, convertido por nós a partir dos safetensors da revisão fixada, com o `convert_hf_to_gguf.py` da mesma tag e sem imatrix. Nenhum GGUF de terceiros.
- **Onde roda.** O par 1,7B roda na RX 7600 local (Vulkan). O par 8B roda no Kaggle 2×T4 (CUDA, mesmo commit).
- **O hash da configuração.** Reúne commit, flags, sha256 do GGUF, GPU e imagem. Vai em todo resultado.
- **Antes do teste.** A KL média do Q8_0 contra o F16 em 50 prompts do dev tem de ficar ≤0,01 nats.
- **Tokenizer.** O do ΦGen tem de ser idêntico ao da base (sha256 `c0382117…`). Se mudar, a regra não se aplica.

#### 3.7.6 G2.1 — a regra

- **Os deltas.** Δ_b = acerto_ΦGen − acerto_base em cada benchmark (avg@k ×100). **Δ_macro** é a média simples dos 4 Δ_b, com peso 1/4 cada; a micro daria ~79% do peso ao UG.
- **O IC.** IC 95% por **bootstrap pareado, estratificado por benchmark**, reamostrando agrupamentos (os grupos de 13-grama no UG, os 113 do Oly, os itens no PHYBench e no SciBench). São 10.000 réplicas com a semente 20261019.
- **Desvio declarado.** Este IC da diferença pareada substitui o critério de "ICs sobrepostos" do §3.5.

**O G2.1 PASSA só com as três condições:**
1. o limite de baixo do IC 95% de Δ_macro é **≥ +10,0**;
2. nenhum dos quatro Δ_b tem o IC **inteiro abaixo de 0**;
3. sem os itens de **memorização nova** (sinal S1 ou S2 no ΦGen e não na base, ver §3.7.9), o limite de baixo continua ≥ +10,0. Desde a emenda 4, o sinal é a S1 com 13 fichas ou a S2 com trecho comum de ≥32 fichas (§3.7.4 item 28).

Fora disso, NÃO PASSA. A leitura é "demonstrado abaixo" se o IC fica inteiro abaixo de +10, ou "não demonstrado" se o IC atravessa +10. Se mais da metade do ganho vier de itens em que a base não tinha resposta extraível, a publicação diz **"ganho de formato"**.

**Poder**, por simulação com premissas não medidas, que serão recalculadas com a base medida sem mudar a regra:
- o erro-padrão do macro fica entre 0,72 e 0,92 ponto;
- a regra passa com 80% de chance a partir de +12,0 a +12,6 de ganho verdadeiro, e em 2,5% das vezes com +10 exato;
- com decodificação gulosa, o erro-padrão seria 1,57–1,83 ponto.

Recalculado com as bases medidas em 2026-11-16 (§3.7.4 item 32; corrigido nos itens 33 e 37; os cenários de marcas estão no item 35). Com a regra como está (avg@k), 80% de poder a partir de +11,3 a +12,6 de ganho efetivo (+11,5 a +13,5 no nominal), conforme o cenário: com o ganho uniforme, simulado sem as marcas de memorização nova, +11,3 (1,7B) e +11,4 (8B); com o ganho concentrado em 30% dos itens e as marcas ao acaso, +12,2 e +12,6 (+12,2 e +12,1 sem as marcas), com erro-padrão de 0,63–0,78 perto do limiar. Com as marcas 3× mais prováveis nos itens que ganham, +14,1 e +14,0 com a lista híbrida. Com uma amostra por item no ΦGen (k=1), que a regra não usa, seria +13,5. A regra não muda.

#### 3.7.7 G2.3 — a regra

Δ = ΦGen − base, em pontos, com IC 95% por bootstrap pareado sobre os itens:

| medida | regra |
|---|---|
| MMLU sem física (13.402) | **não-inferioridade demonstrada**: passa só se o limite de baixo ≥ −2,0 |
| EvalPlus (542), pass@1 = média de c/10 | **desclassifica** se Δ̂ < −2,0 **e** o IC inteiro abaixo de 0 |
| IFEval no envelope (541), strict médio de 16 | **desclassifica** se Δ̂ < −2,0 **e** o IC inteiro abaixo de 0 |

- **Uma basta.** Uma medida que falhe desclassifica sozinha (DOC-19 R-3), e por isso não há correção de multiplicidade.
- **A assimetria é declarada.** A não-inferioridade nas três reprovaria entre 15% e 50% dos ΦGen sem regressão nenhuma. Por simulação:
  - a forma escolhida desclassifica um ΦGen sem regressão em 0,3–1,4% das vezes por medida;
  - ela pega uma regressão verdadeira de −3 em 87–92%;
  - uma de −2 passa metade das vezes.
- **Durante o treino**, a "regressão geral < 2" do DOC-08 §5.3 é medida só no dev (MMLU validation e MBPP fora do MBPP+).

#### 3.7.8 G2.2 — a regra (só na 8B)

**Forma restrita.** O ΦGen-8B é comparado com **bases abertas ≤32B no mesmo protocolo de base**.
- **Números publicados** nunca são comparador: vêm de outros protocolos e servem só de contexto.
- **Comparadores**, lista fechada, Apache-2.0 e sem termos a aceitar:
  - **Qwen3-14B-Base**;
  - **Qwen3-30B-A3B-Base**;
  - **Qwen2.5-32B**.

  Um modelo *gated* só entra se o dono aceitar os termos antes de medir o ΦGen-8B.
- **Modelos instruídos e de raciocínio** ≤32B **não são medidos**, e isso é declarado.

**Itens.** A subamostra fixa de 1.004 do UG-teste (`teste_g2_2`) e os testes inteiros dos outros três. Os comparadores rodam com k=1 no UG, 2 no Oly e no Sci, e 4 no PHY. O ΦGen reaproveita as próprias saídas do G2.1.

**A regra.**
- **Vitória por benchmark.** O ΦGen vence o benchmark b se, contra **cada** comparador, o **IC 99%** da diferença pareada fica inteiro acima de 0. O 99% é Bonferroni sobre os 5 benchmarks.
- **Comparador quantizado.** Contra um comparador medido abaixo de Q8_0, o IC tem de ficar acima de +1,0.
- **Aprovação.** O G2.2 **passa com ≥3 vitórias entre os 5**.
- **Custo estimado:** ~20 h de Kaggle, só depois de existir o ΦGen-8B congelado.

#### 3.7.9 Contaminação

**(A) A base não é descontaminável.** O G2.1 é um delta, e a contaminação herdada se cancela se o CPT não a ampliar. Duas sondas gulosas, sem exemplos, rodam nos 2.528 itens de física:
- **S1:** o modelo recebe a primeira metade do enunciado e gera 48 fichas;
- **S2:** o modelo recebe o enunciado e 40% da solução e gera 64 fichas.

O item é suspeito se houver ≥1 sequência de 13 fichas idêntica à verdadeira. O PHYBench, que supomos fora dos dados da base, é o nulo (*corrigido em 2026-12-21, §3.7.4 itens 33 e 37*). Ele saiu no arXiv em 2025-04-22, uma semana antes dos pesos da Qwen3 (2025-04-29; o relatório, de 2025-05-14, não dá data de corte), e as questões foram adaptadas de exercícios para humanos, alguns de fontes públicas: a suposição vale também para esses exercícios, e não foi conferida. A lista de ids suspeitos é lacrada antes do treino: o SHA-256 dela vai ao git, e a lista fica fora dele até o veredito (§3.7.4 item 28).

**(B) O corpus do CPT — PRÉ-CONDIÇÃO.** Sem ela, o ΦGen não é medido. O corpus final é varrido contra **todos** os itens do G2 (dev, teste, reserva e exemplos). Sai o documento que:
- tiver ≥1 13-grama de palavras de um enunciado ou de uma solução. Frase-feita é o 13-grama presente em ≥3 itens de benchmark ou em >1.000 documentos;
- contiver a forma canônica de um gabarito com ≥8 fichas.

O vetor semântico só é relatado. As remoções são publicadas por benchmark.

**(C) Depois do treino.** As sondas S1 e S2 são refeitas no ΦGen. Item com sinal no ΦGen e sem sinal na base é **memorização nova**, e alimenta a condição 3 do G2.1. Desde a emenda 4, o sinal da condição 3 é a S1 com 13 fichas ou a S2 com trecho comum de ≥32 fichas (§3.7.4 item 28). A emenda foi decisão do dono, antes de qualquer sonda no teste. Depois dos agregados do teste, o dono aprovou duas vezes voltar às 13 fichas, sem emenda, e em 2026-12-21 ficou com a híbrida (§3.7.4 item 36; *acrescentado em 2026-12-21, item 37*).

#### 3.7.10 Limites declarados

- **Pessoas.** Não há físicos nem revisão humana. O corretor é por regras, auditado pelo Claude no dev. O §6 deste documento e o DOC-00 §6.6 não são cumpridos, e nada se alega além das métricas medidas.
- **Recortes dos benchmarks.**
  - UGPhysics: sem o juiz GPT-4o, só itens de resposta única, 1.999 dos 5.520.
  - PHYBench: 100 dos 500.
  - OlympiadBench: só o recorte de texto em inglês.
  - SciBench: 193 itens.

  Nenhum desses números se compara aos artigos.
- **Tamanho e privacidade do teste.**
  - Não há teste privado (§7); a partição, o lacre, o contador e a reserva fazem as vezes dele.
  - O DOC-11 §8.2 (≥1.000 itens por tarefa) não é cumprido por Oly, PHY e Sci isolados; o agregado tem 2.528 itens.
- **Desvios do protocolo do §3:**
  - Q8_0 em vez de BF16;
  - avg@k a T=0,6 como métrica principal, no lugar do pass@1 guloso do §3.2;
  - INCONCLUSIVE conta como erro, desvio do §4.1;
  - o IFEval roda num envelope do projeto.
- **G2.3 e G2.2.** O G2.3 é assimétrico. O G2.2 fica restrito a 3 bases abertas e, sem GPQA, vira 3 de 4.
- **Portão anterior.** O G1 não foi vencido (G1.3 impossível pelo ADR-0003, G1.4 adiado, G1.5 parcial). O Tier 2 não começa sem um ADR que o autorize ou que revise o G1.
- **Riscos maiores:**
  - o corretor é código novo e é o elo fraco;
  - a vazão não foi medida;
  - a 1,7B pode ficar no piso no PHYBench;
  - o agrupamento por 13-grama não pega irmãos parafraseados;
  - é provável que o G2.2 falhe contra o Qwen3-30B-A3B-Base e o Qwen2.5-32B, e o negativo é publicado.

#### 3.7.11 Verificar antes de congelar

1. **Vazão** (`llama-batched-bench`, local e no Kaggle). Abaixo da metade da suposta, o dono decide os cortes antes da base: primeiro o IFEval de k=16 para k=8, depois o UG de k=3 para k=1.
2. **Memória da RX 7600** com `-np 4` × 10.240 e KV q8_0, e flash attention com KV q8_0 nos dois builds.
3. **MMLU.** O argmax das 4 letras pelo `n_probs` do servidor tem de bater com o do transformers na CPU em ~50 itens do dev.
4. **KL** do Q8_0 contra o F16 ≤0,01 nats.
5. **Autoteste do gabarito.** Exclusão ≤5% por benchmark; acima disso, conserta-se o parser.
6. **Extrator e auditoria no dev**, com os alvos do §3.7.3, e as fichas médias medidas contra as premissas.
7. **Troca.** A taxa de troca em 200 itens do dev rodados duas vezes.
8. **Sanidade da 8B-base** em 300 itens do UG-dev, antes do teste.
9. **Código e IFEval:**
   - a sobreposição MBPP × MBPP+ por `task_id`;
   - as canônicas do EvalPlus no notebook sem internet;
   - o envelope em 20 instruções de fora.
10. **Partição e exemplos.** A partição e os exemplos são gravados com hash. Nenhum exemplo pode ser irmão de item de teste.
11. **Kaggle:**
    - o 2×T4 consome a cota como uma sessão só;
    - a sessão de 12 h em segundo plano retoma por item;
    - o binário guardado como dataset roda sem recompilar.

---

## 4. Correção

### 4.1 Verificável

Delegada ao `verify/` (DOC-10). Três regras:

1. **Equivalência de CAS, nunca casamento de string** (DOC-11 §4).
2. **`INCONCLUSIVE` sai do denominador** e é reportado separadamente — jamais contado como erro do modelo.
3. **Verificador reservado** (DOC-09 §5.4) roda em paralelo; divergência entre ele e o de treino é alerta de reward hacking.

### 4.2 Por juiz LLM

Só para o que não é verificável (`PB-Concept`, qualidade de explicação).

| Regra | Valor |
|---|---|
| Juízes | ≥ 3 modelos distintos |
| Rubrica | Explícita, com âncoras, escrita por física |
| Ordem | Randomizada; posições embaralhadas contra viés de posição |
| Cegamento | O juiz não sabe qual modelo produziu qual resposta |
| **Auto-preferência** | ★ **O ΦGen nunca julga a si mesmo, nem a outro ΦGen** |
| Calibração | Concordância com físicos humanos medida em 200 itens e **publicada** |

O viés de auto-preferência é documentado e forte: modelos preferem o próprio estilo. Usar o ΦGen como juiz do ΦGen inflaria os resultados de forma invisível.

---

## 5. Descontaminação e o relatório que a acompanha

Executada pelos três vetores do DOC-04 §6.2 — n-grama, embedding e **forma canônica de equação** — antes de qualquer alegação.

**O relatório de contaminação é publicado junto com os resultados**, contendo por benchmark: taxa de contaminação, número de itens removidos, e resultados **com e sem** os itens contaminados. Se a diferença entre as duas versões for grande, isso é a informação mais importante da tabela.

**A limitação herdada permanece declarada:** não é possível descontaminar o Qwen3-8B-Base. Por isso o critério **G2.1** — delta contra o próprio modelo base — é a métrica de manchete (DOC-04 §6.4).

---

## 6. Avaliação humana

O critério 6 do DOC-00 §6 exige físico no laço para qualquer alegação de capacidade.

| Elemento | Especificação |
|---|---|
| Amostra | 300 respostas, estratificadas por tarefa e subárea |
| Avaliadores | ≥ 3 físicos, com pelo menos um experimental |
| Cegamento | Duplo — avaliador não sabe o modelo; a ordem é randomizada |
| Instrumento | Rubrica com âncoras + campo livre para erros de Física |
| Concordância | **Alpha de Krippendorff** reportado; abaixo de 0,6 invalida a rodada |
| Portão | Nenhuma alegação de capacidade em Física é publicada sem esta etapa |

O campo livre é o mais valioso: erros que nenhuma métrica automática captura — uma hipótese física implícita e falsa, um raciocínio circular, uma resposta certa por motivo errado.

---

## 7. Avaliação durante o treino vs. avaliação final

| | Durante o treino | Final |
|---|---|---|
| Conjunto | **Público de dev** | **Privado de teste** |
| Frequência | A cada 1.000–5.000 passos | Em marcos |
| Custo | Subconjunto barato | Suíte completa |
| Uso | Diagnóstico, ajuste de mistura | **Alegações** |
| Contabilizado no contador do DOC-11 §8.3 | Não | **Sim** |

**Nunca ajustar hiperparâmetros olhando o conjunto privado.** Fazê-lo o converte em conjunto de validação e destrói sua função — silenciosamente, porque nenhum item vazou.

---

## 8. Reprodutibilidade de um resultado

Todo relatório carrega um **manifesto de reprodução**:

```yaml
result_id: blake3:9f2a...
preregistration: blake3:3c81...      # o pré-registro que precedeu a execução
model:      phifm-gen-1p5b-rlvr-a3f21c04-9b7e0d12-012000
code:       git 7a8c85b
harness:    lm-eval-harness 0.4.x + phifm.eval 0.1.0
benchmark:  PhysBench-v2026.2 (privado)
decoding:   {temperature: 0.0, max_tokens: 4096}
seeds:      [17, 42, 1337]
verifier:   phifm.verify 0.3.1
hardware:   1x H100 80GB SXM
command:    make eval EXPERIMENT=...
```

Um terceiro reproduz ou refuta a partir disso — princípio **P7** do DOC-01. O `verifier` versionado é essencial: uma mudança no barramento pode alterar escores, e resultados antigos nunca são silenciosamente reinterpretados (DOC-10 §10).

---

## 9. O formato padrão de relatório

Toda tabela publicada segue este formato. Exemplo ilustrativo:

| Modelo | PB-Verify | PB-Dim | GPQA-física | MMLU (regressão) |
|---|---|---|---|---|
| Qwen3-8B-Base *(baseline)* | 31,2 ±3,0 | 48,7 ±3,1 | 39,4 ±3,4 | 71,2 ±1,1 |
| **ΦGen-8B** | **52,8 ±3,2** | **74,1 ±2,7** | **48,9 ±3,4** | 70,6 ±1,1 |
| **Δ vs. base** | **+21,6** [17,2; 26,0] | **+25,4** [21,1; 29,7] | **+9,5** [4,8; 14,2] | **−0,6** [−1,9; +0,7] |
| Modelo geral forte ≤32B | 44,1 ±3,2 | 61,3 ±3,0 | 51,2 ±3,4 | 76,8 ±1,0 |

Quatro coisas que este formato força:

1. **A linha de delta contra a base é a manchete** — G2.1.
2. **A coluna de regressão está sempre visível** — G2.3 não pode ser esquecido.
3. **O baseline geral forte aparece**, mesmo quando nos vence (aqui vence em GPQA e MMLU) — regra 3 do DOC-00 §6.
4. **Todo número tem incerteza.**

> Note o exemplo: o modelo geral vence em GPQA-física. **Reportar isso é obrigatório.** Uma tabela em que o nosso modelo vence em tudo seria sinal de que os baselines foram escolhidos a dedo.

---

## 10. Custo

| Item | Custo |
|---|---|
| Execução da suíte completa (1 modelo) | ~US$ 8 |
| Baselines (5 modelos × suíte) | ~US$ 40 |
| Juízes LLM (calibração + `PB-Concept`) | ~US$ 25 |
| Avaliação contínua durante treinos | ~US$ 25 |
| **Total em computação** | **~US$ 100** |
| Avaliação humana | Tempo de especialista |

---

## 11. Riscos

| Risco | Prob. | Impacto | Mitigação |
|---|---|---|---|
| Escolha post hoc da métrica favorável | **Alta** | **Crítico para credibilidade** | Pré-registro versionado (§3.6) |
| Conjunto privado vira validação por uso repetido | Média | **Alto** | Contador publicado; §7 |
| Baselines fracos inflam nossos resultados | Média | **Alto** | Modelo geral forte obrigatório na tabela (§9) |
| Juiz LLM com viés de auto-preferência | **Alta** | Alto | ΦGen nunca julga ΦGen (§4.2) |
| Concordância humana baixa invalida `PB-Concept` | **Alta** | Médio | Krippendorff < 0,6 invalida a rodada; reportado como fraco |
| Bug no verificador afeta treino e avaliação juntos | Média | **Crítico** | Verificador reservado; DOC-10 §12 |

---

## 12. Critérios de aceite do Stage-Gate 11

- [ ] **L1** — Nenhum número publicado sem IC, `n`, sementes e versão do conjunto
- [ ] **L2** — Pré-registro implementado; CI rejeita relatório sem hash de pré-registro
- [ ] **L3** — Testes pareados e correção FDR implementados e usados
- [ ] **L4** — Corretor é literalmente `verify/`; verificado por teste de importação
- [ ] **L5** — Relatório de contaminação gerado automaticamente com todo resultado
- [ ] **L6** — Protocolo de avaliação humana executado, com Krippendorff ≥ 0,6
- [ ] **L7** — Manifesto de reprodução emitido para todo resultado; reprodução verificada por terceiro
- [ ] **L8** — Contador de avaliações contra o conjunto privado ativo e publicado
- [ ] **L9** — Tabela padrão inclui baseline geral forte, mesmo quando ele vence

---

## 13. Questões em aberto

| ID | Questão | Destino |
|---|---|---|
| OQ-47 | `avg@8` ou `pass@1` como métrica principal para modelos de raciocínio? | Fixar antes do primeiro pré-registro |
| OQ-48 | Krippendorff ≥ 0,6 é limiar adequado para julgamento de Física? | Calibrar com a primeira rodada humana |
| OQ-49 | Publicar um leaderboard público exigiria infraestrutura de submissão? | DOC-18 — decisão de release |

---

## 14. Referências

1. Dietterich, T. (1998). *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms.* Neural Computation.
2. Benjamini, Y., Hochberg, Y. (1995). *Controlling the False Discovery Rate.* JRSS-B.
3. Efron, B., Tibshirani, R. (1994). *An Introduction to the Bootstrap.* Chapman & Hall.
4. Dwork, C. et al. (2015). *The reusable holdout.* Science 349.
5. Krippendorff, K. (2004). *Content Analysis: An Introduction to Its Methodology.*
6. Zheng, L. et al. (2023). *Judging LLM-as-a-Judge.* NeurIPS.
7. Panickssery, A. et al. (2024). *LLM Evaluators Recognize and Favor Their Own Generations.* NeurIPS.
8. Gao, L. et al. (2023). *A framework for few-shot language model evaluation* (lm-evaluation-harness).

---

**Fim do DOC-12.** Encerra a Fase 3.
