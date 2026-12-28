# 💳 Detecção de Fraudes em Cartões de Crédito com Machine Learning

## 📌 Sobre o projeto

Este projeto tem como objetivo desenvolver modelos de Machine Learning capazes de identificar transações potencialmente fraudulentas em cartões de crédito, utilizando uma base de dados real.

O principal desafio é o desbalanceamento dos dados: aproximadamente 99,8% das transações são legítimas, enquanto apenas 0,17% correspondem a fraudes.

Por esse motivo, a acurácia não é suficiente para avaliar o desempenho dos modelos. O foco está na identificação das fraudes, utilizando principalmente as métricas Recall, Precision e F1-score.

## 🎯 Objetivos

- Analisar transações financeiras e identificar padrões associados a fraudes.
- Preparar os dados para aplicação de algoritmos de Machine Learning.
- Treinar e comparar diferentes modelos de classificação.
- Avaliar o desempenho considerando o desbalanceamento das classes.
- Ajustar o limiar de classificação para melhorar a identificação de fraudes.
- Interpretar as previsões utilizando SHAP.

## 📊 Base de dados

Foi utilizado o dataset **Credit Card Fraud Detection**, disponibilizado publicamente pelo Google.

Fonte: [Credit Card Fraud Detection Dataset](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)

O conjunto de dados contém informações sobre transações financeiras, incluindo:

- `Time`: tempo decorrido entre a primeira transação e cada operação.
- `Amount`: valor da transação.
- `Class`: classificação da transação (0 = normal e 1 = fraude).
- `V1` a `V28`: variáveis transformadas por PCA para preservar a privacidade dos dados.

O arquivo é carregado diretamente pelo link, sem necessidade de armazená-lo no repositório.

## 🛠️ Tecnologias e bibliotecas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Google Colab

## ⚙️ Desenvolvimento do projeto

### 1. Análise exploratória dos dados
- Carregamento da base utilizando Pandas.
- Inspeção das primeiras linhas e estrutura dos dados.
- Análise da distribuição entre transações normais e fraudulentas.

### 2. Pré-processamento
- Transformação logarítmica da variável `Amount` utilizando `np.log1p`.
- Padronização das variáveis com `StandardScaler`.
- Divisão dos dados em treino e teste utilizando estratificação (`stratify`).

### 3. Treinamento dos modelos

Foram utilizados três algoritmos:

- **Regressão Logística:** modelo inicial para estabelecer uma referência de desempenho.
- **Random Forest:** algoritmo de árvores de decisão com ajuste de pesos para lidar com o desbalanceamento (`class_weight='balanced'`).
- **XGBoost:** algoritmo de Gradient Boosting com ajuste de peso para a classe minoritária.

### 4. Avaliação dos modelos

Os modelos foram comparados utilizando:

- Precision: proporção de transações classificadas como fraude que realmente eram fraudulentas.
- Recall: proporção de fraudes reais identificadas pelo modelo.
- F1-score: equilíbrio entre precisão e recall.

Também foram utilizadas matrizes de confusão e curvas ROC e Precision-Recall.

### 5. Ajuste e otimização

- Teste de diferentes limiares de classificação, incluindo 0,5 e 0,3.
- Utilização de Pipeline para integrar a padronização e o modelo.
- Aplicação do GridSearchCV para otimização de hiperparâmetros, utilizando Recall como critério de avaliação.

### 6. Interpretabilidade com SHAP

A biblioteca SHAP foi utilizada para compreender as decisões do modelo:

- **Summary Plot (Bar):** apresenta a importância global das variáveis.
- **Beeswarm:** demonstra como as variáveis influenciam as previsões.
- **Waterfall:** explica individualmente uma transação classificada como fraude.

## 📈 Resultados

Os resultados foram avaliados considerando principalmente a capacidade de identificar transações fraudulentas.

Uma transação fraudulenta real foi selecionada para análise individual com SHAP. Nesse exemplo, o modelo apresentou probabilidade estimada de fraude de aproximadamente 99,95%, com classificação positiva utilizando o limiar de 0,3.

### Comparação dos modelos

| Modelo | Precisão | Recall | F1-score |
|---|---|---|---|
| Regressão Logística | A preencher | A preencher | A preencher |
| Random Forest | A preencher | A preencher | A preencher |
| XGBoost | A preencher | A preencher | A preencher |

*Os indicadores devem ser preenchidos com os resultados obtidos na execução do notebook.*

## 💡 Aprendizados

Durante o desenvolvimento, foram aplicados conceitos importantes de análise de dados e Machine Learning:

- Tratamento e preparação de dados.
- Classificação de dados desbalanceados.
- Treinamento e comparação de modelos.
- Avaliação por métricas adequadas ao problema.
- Otimização de hiperparâmetros.
- Ajuste de limiar de classificação.
- Interpretabilidade de modelos com SHAP.

## 📁 Estrutura do repositório

```text
analise-deteccao-de-fraudes/
│
├── README.md
│
└── projeto_deteccao_fraudes_cartao.ipynb
```

## ▶️ Como executar

1. Acesse o notebook disponibilizado neste repositório.
2. Abra o arquivo no Google Colab.
3. Execute as células em ordem.
4. O dataset será carregado diretamente pelo link disponibilizado na seção de dados.

## 👩‍💻 Autoria

Projeto desenvolvido como parte de um desafio prático da DIO (Digital Innovation One), com foco em análise de dados, Machine Learning e detecção de fraudes financeiras.
