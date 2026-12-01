# Classificador de ECG com rede neural MLP

**Transforma cada batimento cardíaco em imagem e classifica como normal ou anormal com uma MLP em Keras: 97,5% de acurácia e 98,8% de recall nos casos anormais.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white) ![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pedromoreira427/ecg-classifier-mlp/blob/main/ecg_mlp.ipynb)

## ✨ Destaques

- **Pipeline sinal → imagem → rede neural** sobre o PTB Diagnostic ECG Database (14,5 mil batimentos).
- **Desbalanceamento tratado** com divisão estratificada e `class_weight`; EarlyStopping contra overfitting.
- **Só 19 de 1.576 batimentos anormais deixaram de ser detectados** no teste, com análise dos erros.

## 📊 Dataset

[ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), parte **PTB Diagnostic ECG Database**:

- `ptbdb_normal.csv`: batimentos normais
- `ptbdb_abnormal.csv`: batimentos anormais
- Cada linha = 1 batimento com 187 amostras do sinal (já normalizadas de 0 a 1) + rótulo

## 🧠 Pipeline

1. **Sinal → imagem:** cada batimento é desenhado como o traçado de um ECG (linha branca em fundo preto, 128x187, tons de cinza)
2. **Pré-processamento:** redimensionamento para 32x64, normalização dos pixels para 0..1 e flatten (2.048 entradas)
3. **Divisão:** 70% treino, 15% validação, 15% teste (estratificado) + `class_weight` para compensar o desbalanceamento
4. **MLP:** Dense 256 → Dropout → Dense 128 → Dropout → Dense 64 → saída sigmoid
5. **Treino:** Adam, binary crossentropy, EarlyStopping
6. **Avaliação:** acurácia, recall, classification report, matriz de confusão e análise dos erros

## 📈 Resultados

| Métrica | Valor |
|---|---|
| Acurácia (teste) | 97,5% |
| Recall anormais | 98,8% (1.557 de 1.576) |
| Épocas até parar | 15 (melhores pesos da época 7) |
| Erros | 35 normais vistos como anormais, 19 anormais vistos como normais |

Exemplos de imagens geradas (pasta `exemplos/`):

![exemplos](exemplos/grade_exemplos.png)

![matriz de confusão](exemplos/matriz_confusao.png)

![curvas de treino](exemplos/curvas_treino.png)

A validação parou de melhorar na época 7 enquanto o treino seguia caindo (início de overfitting). O EarlyStopping cortou o treino e devolveu os melhores pesos.

## 🔧 Como executar

**Google Colab (recomendado):** [abrir no Colab](https://colab.research.google.com/github/pedromoreira427/ecg-classifier-mlp/blob/main/ecg_mlp.ipynb) e use *Ambiente de execução > Executar tudo*. O notebook baixa o dataset sozinho com `kagglehub`.

Se o download automático falhar, baixe o zip no Kaggle e coloque `ptbdb_normal.csv` e `ptbdb_abnormal.csv` numa pasta `data/` ao lado do notebook.

**Local:**

```bash
pip install tensorflow pandas scikit-learn matplotlib kagglehub jupyter
jupyter notebook ecg_mlp.ipynb
```

## ⚠️ Limitações

- MLP não aproveita a vizinhança dos pixels; uma CNN tende a ser melhor para imagem.
- Batimentos de um mesmo paciente podem estar no treino e no teste, o que deixa a acurácia otimista.
- Projeto acadêmico, não usar para diagnóstico.

---

## 🎓 Contexto acadêmico

Projeto do curso de Inteligência Artificial da FIAP (CardioIA, Fase 2, atividade extra "Ir Além 2").

Tutora: Sabrina Otoni · Coordenador: André Godoi

## 👤 Autor

**Pedro Gustavo França Moreira** · [LinkedIn](https://www.linkedin.com/in/pedrogu-moreira) · [GitHub](https://github.com/pedromoreira427)

## 📄 Licença

Código sob licença [MIT](LICENSE).
