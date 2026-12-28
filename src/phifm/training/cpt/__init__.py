"""O pré-treino continuado (CPT) do ΦGen. DOC-08 §5 a §9; ADR-0006 §2.3 e §2.4.

O ADR-0006 §2.4 item 4 registrava como trava: "Não há código de CPT.
`src/phifm/training/cpt/` está vazio. O único laço de pré-treino treina encoder por
MLM, em DDP, e aborta quando o run não cabe na sessão, em vez de gravar e retomar na
seguinte." Este pacote é esse código. Ele NÃO decide treinar: o ADR-0006 foi aceito
na opção A (não treinar o ΦGen agora), e qualquer configuração que exista aqui é
proposta até o dono decidir a opção B.

Três módulos, separados pelo mesmo motivo que os do `pretrain/`:

| módulo | o quê | depende de torch? |
|---|---|---|
| `dados.py` | a preparação do corpus (tokens uint32 + offsets + manifesto) e o fluxo SEM ESTADO de `(semente, passo, micro-lote, rank)` | não |
| `agenda.py` | a LR: aquecimento linear e cosseno até 10% do pico (§5.2), ou as três fases do §5.4 | não |
| `laco.py` | o treinador de LM causal: perda em blocos, FSDP, checkpoint atômico, prazo da sessão, picos | sim |

Nada é importado aqui de propósito: a `.venv` sem torch importa `dados` e `agenda`
(e a suíte rápida os testa) sem arrastar o `laco`.
"""
