# 💳 Detecção de Fraudes em Cartões de Crédito com Machine Learning

## 📌 Sobre o projeto

Este projeto tem como objetivo desenvolver modelos de Machine Learning capazes de identificar transações potencialmente fraudulentas em cartões de crédito, utilizando uma base de dados real.

O principal desafio é o desbalanceamento dos dados: aproximadamente 99,8% das transações são legítimas, enquanto apenas 0,17% correspondem a fraudes.

Por esse motivo, a acurácia não é suficiente para avaliar o desempenho dos modelos. O foco está na identificação das fraudes, utilizando principalmente as métricas Precision, Recall e F1-score.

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

- **Precision:** proporção de transações classificadas como fraude que realmente eram fraudulentas.
- **Recall:** proporção de fraudes reais identificadas pelo modelo.
- **F1-score:** equilíbrio entre Precision e Recall.

Também foram utilizadas matrizes de confusão e curvas ROC e Precision-Recall.

### 5. Ajuste e otimização

- Teste de diferentes limiares de classificação, incluindo 0.5 e 0.3.
- Utilização de Pipeline para integrar a padronização e o modelo.
- Aplicação do GridSearchCV para otimização de hiperparâmetros, utilizando Recall como critério de avaliação.

### 6. Interpretabilidade com SHAP

A biblioteca SHAP foi utilizada para compreender as decisões do modelo:

- **Summary Plot (Bar):** apresenta a importância global das variáveis.
- **Beeswarm:** demonstra como as variáveis influenciam as previsões.
- **Waterfall:** explica individualmente uma transação classificada como fraude.

## 📈 Resultados

Os modelos foram avaliados utilizando Precision, Recall e F1-score, considerando a classe positiva como transações fraudulentas.

### Comparação entre os modelos

| Modelo | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Regressão Logística | 0.0603 | 0.9184 | 0.1131 |
| Random Forest | 0.9605 | 0.7449 | 0.8391 |
| XGBoost | 0.3455 | 0.8673 | 0.4942 |

### Comparação dos limiares de classificação

Também foi realizado um teste com a redução do limiar de classificação de 0.5 para 0.3, buscando aumentar a identificação de fraudes.

| Modelo | Limiar | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Regressão Logística | 0.5 | 0.0603 | 0.9184 | 0.1131 |
| Regressão Logística | 0.3 | 0.0262 | 0.9184 | 0.0510 |
| Random Forest | 0.5 | 0.9605 | 0.7449 | 0.8391 |
| Random Forest | 0.3 | 0.9222 | 0.8469 | 0.8830 |
| XGBoost | 0.5 | 0.3455 | 0.8673 | 0.4942 |
| XGBoost | 0.3 | 0.1857 | 0.8980 | 0.3077 |

### Análise dos resultados

- **Regressão Logística:** apresentou Recall de 91,84%, mas baixa Precision, indicando uma quantidade elevada de falsos positivos.
- **Random Forest:** apresentou o melhor equilíbrio entre Precision e Recall no limiar 0.5, com F1-score de 0.8391.
- **XGBoost:** apresentou Recall de 86,73% no limiar 0.5, demonstrando boa capacidade de identificar fraudes, embora com menor Precision.
- **Random Forest com limiar 0.3:** apresentou melhora no Recall, que passou de 74,49% para 84,69%, e no F1-score, que aumentou de 0.8391 para 0.8830.

Considerando os resultados apresentados, o Random Forest com limiar 0.3 obteve o melhor F1-score entre as configurações comparadas, mantendo Precision de 92,22%.

### Explicação individual com SHAP

Uma transação fraudulenta real foi selecionada para análise individual com SHAP. Nesse exemplo, o modelo apresentou probabilidade estimada de fraude de aproximadamente **99,95%**, com classificação positiva utilizando o limiar de 0.3.

A análise individual permite observar como as variáveis contribuíram para a previsão do modelo.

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
