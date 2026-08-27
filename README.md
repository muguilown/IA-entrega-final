# Atividade Final — Aplicações de Inteligência Artificial

Este repositório contém as implementações desenvolvidas para a atividade final da disciplina de **Aplicações de Inteligência Artificial**.

A atividade foi dividida em três partes:

1. **Sistemas de Busca** — MinMax aplicado ao Jogo da Velha
2. **Meta-heurísticas** — Problema do Caixeiro Viajante (TSP)
3. **Aprendizado Supervisionado** — Classificação aplicada à concessão de crédito

O objetivo do trabalho é aplicar e comparar diferentes técnicas de Inteligência Artificial, analisando suas estratégias de busca, desempenho, limitações e resultados experimentais.

---

# 1. MinMax — Jogo da Velha

A primeira parte apresenta uma implementação do algoritmo **MinMax** aplicada ao Jogo da Velha.

O computador joga com `X` e o usuário com `O`.

O algoritmo analisa os possíveis estados futuros do jogo considerando que ambos os jogadores realizam sempre a melhor jogada disponível.

## Representação

- **Estado:** configuração atual do tabuleiro
- **Ações:** posições livres onde uma nova jogada pode ser realizada
- **MAX:** computador (`X`)
- **MIN:** jogador (`O`)

A função de utilidade utilizada foi:

| Resultado | Valor |
|---|---:|
| Vitória do computador | +1 |
| Empate | 0 |
| Derrota do computador | -1 |

Como o espaço de estados do Jogo da Velha é pequeno, a busca pode continuar até os estados terminais.

Por esse motivo, não foi necessário utilizar uma função heurística.

## Critério de parada

A busca termina quando é encontrado um estado terminal:

- vitória do computador;
- vitória do jogador;
- empate.

## Exemplo de resultado

Em um dos testes, o jogador iniciou escolhendo a casa 1.

O MinMax avaliou as possíveis respostas:

```text
Casa 2: valor = -1
Casa 3: valor = -1
Casa 4: valor = -1
Casa 5: valor = 0
Casa 6: valor = -1
Casa 7: valor = -1
Casa 8: valor = -1
Casa 9: valor = -1
```

A melhor decisão foi:

```text
Melhor jogada: casa 5
Valor MinMax: 0
Nós analisados: 59704
Tempo de decisão: aproximadamente 0.083 s
```

O valor `0` indica que, considerando jogadas ótimas dos dois participantes, o computador consegue garantir pelo menos o empate escolhendo a posição central.

## Execução

A partir da raiz do projeto:

```bash
python MinMax/MinMax.py
```

---

# 2. Meta-heurísticas — Problema do Caixeiro Viajante

A segunda parte aplica diferentes meta-heurísticas ao **Problema do Caixeiro Viajante (Travelling Salesman Problem — TSP)**.

O objetivo é encontrar uma rota que:

- visite todas as cidades uma única vez;
- retorne à cidade inicial;
- minimize a distância total percorrida.

Uma solução é representada por uma **permutação das cidades**.

A função objetivo é:

```text
minimizar → distância total da rota
```

Foram comparadas três meta-heurísticas:

- **Ant Colony Optimization (ACO)**
- **Busca Tabu**
- **Simulated Annealing (SA)**

---

## Ant Colony Optimization — ACO

O ACO é inspirado no comportamento de colônias de formigas.

Cada formiga constrói uma possível rota e a escolha das cidades é influenciada principalmente por:

- distância entre as cidades;
- quantidade de feromônio;
- histórico das soluções encontradas.

Rotas melhores recebem maior reforço de feromônio, aumentando a probabilidade de seus caminhos serem utilizados posteriormente.

A evaporação do feromônio ajuda a evitar convergência prematura.

---

## Busca Tabu

A Busca Tabu explora soluções vizinhas da rota atual.

Novas soluções são produzidas modificando a ordem de visita das cidades.

Uma **lista tabu** mantém temporariamente informações sobre movimentos recentes, reduzindo a possibilidade de retornar imediatamente às mesmas soluções.

Essa memória auxilia o algoritmo a escapar de mínimos locais.

---

## Simulated Annealing

O Simulated Annealing utiliza um processo inspirado no resfriamento de materiais.

O algoritmo pode aceitar temporariamente soluções piores com probabilidade:

```text
P = exp(-Δ/T)
```

onde:

- `Δ` representa a piora no custo;
- `T` representa a temperatura.

Com temperatura elevada, existe maior exploração do espaço de soluções.

Conforme a temperatura diminui, o algoritmo se torna mais seletivo.

---

## Datasets

Foram utilizadas instâncias da **TSPLIB**, incluindo:

```text
a280.tsp
ali535.tsp
bayg29.tsp
brd14051.tsp
d1291.tsp
d493.tsp
```

Para instâncias com uma solução ótima disponível, os arquivos `.opt.tour` são utilizados para calcular o custo ótimo conhecido e o gap da solução encontrada.

---

## Resultados — bayg29

A instância `bayg29` possui 29 cidades.

O custo ótimo conhecido é:

```text
1610
```

Resultados obtidos:

| Algoritmo | Custo | Gap |
|---|---:|---:|
| ACO | 1664 | 3.35% |
| Busca Tabu | 1658 | 2.98% |
| Simulated Annealing | 1684 | ~4.6% |

A **Busca Tabu** apresentou a melhor solução nessa instância.

Durante os testes, o Simulated Annealing inicialmente apresentou desempenho ruim utilizando apenas 100 iterações.

A temperatura inicial utilizada foi:

```text
T0 = 1000
```

com taxa de resfriamento:

```text
α = 0.995
```

Após 100 iterações, a temperatura ainda estava próxima de 606, indicando que o algoritmo permanecia em uma fase de forte exploração.

O número de iterações foi então aumentado para 5000, produzindo uma melhora significativa na solução.

---

## Resultados — a280

A instância `a280` possui 280 cidades.

O ótimo conhecido é:

```text
2579
```

Entre as configurações testadas, o **ACO apresentou a melhor qualidade de solução**, mostrando melhor comportamento que os outros métodos nessa instância maior.

Os experimentos mostram que o algoritmo que apresenta melhor desempenho em uma instância pequena não necessariamente mantém essa vantagem quando a dimensão do problema aumenta.

---

## Estrutura

```text
tsp_metaheuristicas/
├── main.py
├── aco.py
├── tabu.py
├── simulated_annealing.py
├── tsp_utils.py
├── README.md
└── datasets/
    ├── a280.opt.tour
    ├── a280.tsp
    ├── ali535.tsp
    ├── bayg29.opt.tour
    ├── bayg29.tsp
    ├── brd14051.tsp
    ├── d1291.tsp
    └── d493.tsp
```

## Execução

A partir da raiz do projeto:

```bash
python tsp_metaheuristicas/main.py
```

---

# 3. Aprendizado Supervisionado — Concessão de Crédito

A terceira parte apresenta um experimento de **aprendizado supervisionado** aplicado a um dataset relacionado à concessão de crédito.

O objetivo é utilizar exemplos previamente classificados para treinar modelos capazes de realizar a classificação de novos registros.

---

## Dataset

O conjunto utilizado possui aproximadamente:

```text
219984 registros
672 features utilizadas
```

A variável alvo é `Y`, com duas classes:

| Classe | Registros | Proporção |
|---|---:|---:|
| 0 | 45063 | 20.48% |
| 1 | 174921 | 79.52% |

Portanto, existe um **desbalanceamento entre as classes**.

O significado semântico específico de `Y = 0` e `Y = 1` depende da documentação original do dataset; no experimento, elas são tratadas como as duas classes da variável alvo.

---

## Divisão treino/teste

Os dados foram divididos em:

```text
80% → treinamento
20% → teste
```

A divisão foi realizada de forma estratificada, preservando aproximadamente a proporção original das duas classes.

Não foi utilizada validação cruzada.

---

## Pré-processamento

O pipeline considera:

- remoção da coluna de identificação;
- separação da variável alvo `Y`;
- conversão das features para representação numérica;
- divisão estratificada treino/teste;
- padronização para os modelos que necessitam de escala.

O dataset utilizado no experimento não apresentou valores ausentes.

---

## Modelos avaliados

Foram comparados cinco modelos:

1. Random Forest
2. Regressão Logística
3. Support Vector Machine — SVM
4. Multi-Layer Perceptron — MLP
5. K-Nearest Neighbors — KNN

Os modelos representam diferentes estratégias de classificação, permitindo uma comparação experimental entre abordagens baseadas em árvores, modelos lineares, margem de separação, redes neurais e vizinhança.

---

## Métrica principal

Como existe desbalanceamento entre as classes, a acurácia isoladamente pode produzir uma interpretação inadequada do desempenho.

Por esse motivo, a principal métrica utilizada para selecionar o modelo foi:

```text
F1 Macro
```

O F1 Macro calcula o desempenho considerando cada classe separadamente e atribui o mesmo peso às duas classes.

Também foram analisadas:

- Accuracy
- Precision da classe 0
- Recall da classe 0
- F1 da classe 0
- tempo de execução

---

## Comparação inicial

Resultados obtidos:

| Modelo | Accuracy | Precision classe 0 | Recall classe 0 | F1 classe 0 | F1 Macro |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.7066 | 0.3523 | 0.5156 | 0.4186 | **0.6112** |
| SVM | 0.6683 | 0.3227 | 0.5634 | 0.4103 | 0.5898 |
| Regressão Logística | 0.6653 | 0.3217 | 0.5721 | 0.4119 | 0.5890 |
| MLP | **0.8024** | 0.5710 | 0.1414 | 0.2266 | 0.5567 |
| KNN | 0.7770 | 0.3962 | 0.1688 | 0.2367 | 0.5531 |

A MLP apresentou a maior acurácia.

Entretanto, seu recall para a classe 0 foi baixo, indicando dificuldade em identificar exemplos da classe minoritária.

O **Random Forest apresentou o maior F1 Macro**, sendo selecionado para a etapa seguinte.

---

## Matriz de confusão — Random Forest inicial

A matriz de confusão do Random Forest antes do ajuste foi:

```text
[[ 4647  4366]
 [ 8544 26440]]
```

Isso mostra que o modelo apresentou desempenho diferente entre as duas classes, reforçando a importância de analisar outras métricas além da acurácia.

---

## Ajuste de hiperparâmetros

Depois da comparação inicial, somente o Random Forest foi submetido ao ajuste experimental de hiperparâmetros.

A melhor configuração entre as testadas foi:

```text
n_estimators = 200
max_depth = 20
min_samples_split = 10
min_samples_leaf = 4
max_features = sqrt
class_weight = balanced
```

Esses valores correspondem à melhor configuração **entre aquelas avaliadas neste experimento**, não a parâmetros universalmente ótimos para Random Forest.

---

## Resultado após o ajuste

O F1 Macro passou de:

```text
0.6112 → 0.6276
```

A acurácia passou aproximadamente de:

```text
0.7066 → 0.7668
```

Entretanto, o ajuste também apresentou um trade-off: o recall da classe 0 diminuiu em relação ao modelo inicial.

Isso mostra que a otimização da métrica principal não implica necessariamente melhora simultânea em todas as métricas.

A escolha final foi baseada no **F1 Macro**, definido previamente como a métrica principal do experimento.

---

## Estrutura

```text
Aprendizado_supervisionado/
├── main.py
├── dados.py
├── modelos.py
├── avaliacao.py
├── ajuste_rf.py
├── comparacao_5_modelos_credito.csv
├── ajuste_random_forest_credito.csv
└── dataset.csv
```

O arquivo `dataset.csv` **não é versionado no GitHub** e está listado no `.gitignore`.

Para reproduzir o experimento, o dataset deve ser colocado localmente em:

```text
Aprendizado_supervisionado/dataset.csv
```

---

# Estrutura geral do projeto

```text
IA-entrega-final/
│
├── MinMax/
│   └── MinMax.py
│
├── tsp_metaheuristicas/
│   ├── main.py
│   ├── aco.py
│   ├── tabu.py
│   ├── simulated_annealing.py
│   ├── tsp_utils.py
│   ├── README.md
│   └── datasets/
│
├── Aprendizado_supervisionado/
│   ├── main.py
│   ├── dados.py
│   ├── modelos.py
│   ├── avaliacao.py
│   ├── ajuste_rf.py
│   ├── comparacao_5_modelos_credito.csv
│   └── ajuste_random_forest_credito.csv
│
├── .gitignore
└── README.md
```

---

# Tecnologias utilizadas

O projeto foi desenvolvido em Python utilizando principalmente:

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

---

# Execução

Clone o repositório:

```bash
git clone https://github.com/muguilown/IA-entrega-final.git
```

Entre na pasta:

```bash
cd IA-entrega-final
```

## MinMax

```bash
python MinMax/MinMax.py
```

## TSP

```bash
python tsp_metaheuristicas/main.py
```

## Aprendizado supervisionado

Certifique-se primeiro de que o dataset esteja disponível em:

```text
Aprendizado_supervisionado/dataset.csv
```

Depois execute:

```bash
python Aprendizado_supervisionado/main.py
```

---

# Observações

Os resultados podem apresentar pequenas variações no **tempo de execução** dependendo do hardware, carga do sistema e ambiente utilizado.

Os experimentos utilizam sementes aleatórias fixas quando aplicável para aumentar a reprodutibilidade dos resultados.

Os arquivos CSV presentes no repositório registram os resultados dos experimentos de aprendizado supervisionado.

---

# Autor

**Murilo Silva**

Atividade desenvolvida para a disciplina de **Aplicações de Inteligência Artificial**.
