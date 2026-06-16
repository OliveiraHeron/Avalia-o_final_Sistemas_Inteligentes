import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# ══════════════════════════════════════════════════════════════════
# 1. CARREGAMENTO E COMBINAÇÃO DOS DADOS
# ══════════════════════════════════════════════════════════════════

print("=" * 65)
print("  WINE QUALITY CLASSIFIER — PIPELINE DE TREINAMENTO")
print("=" * 65)

print("\n[1/5] Carregando e combinando os datasets...")

df_tinto  = pd.read_csv("winequality-red.csv",   sep=";")
df_branco = pd.read_csv("winequality-white.csv",  sep=";")

# Coluna discriminadora: 0 = tinto, 1 = branco
df_tinto["wine_type"]  = 0
df_branco["wine_type"] = 1

df = pd.concat([df_tinto, df_branco], ignore_index=True)

print(f"    Vinhos tintos : {len(df_tinto):>5} amostras")
print(f"    Vinhos brancos: {len(df_branco):>5} amostras")
print(f"    Total         : {len(df):>5} amostras")
print(f"    Colunas       : {df.columns.tolist()}")

# ══════════════════════════════════════════════════════════════════
# 2. PRÉ-PROCESSAMENTO
# ══════════════════════════════════════════════════════════════════

print("\n[2/5] Pré-processamento...")

# Verificação de valores nulos
nulos = df.isnull().sum().sum()
print(f"    Valores nulos encontrados: {nulos}")
if nulos > 0:
    df.fillna(df.median(numeric_only=True), inplace=True)
    print("    → Imputados com mediana por coluna.")

# Distribuição das classes
print("\n    Distribuição da variável alvo (quality):")
dist = df["quality"].value_counts().sort_index()
for nota, qtd in dist.items():
    barra = "█" * (qtd // 50)
    print(f"      Nota {nota}: {qtd:>4}  {barra}")

# Separação features / alvo
ALVO   = "quality"
X = df.drop(columns=[ALVO])
y = df[ALVO]

colunas_treino = X.columns.tolist()

# Divisão treino / teste (80/20, estratificada)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"\n    Treino : {len(X_train)} amostras")
print(f"    Teste  : {len(X_test)} amostras")

# ══════════════════════════════════════════════════════════════════
# 3. DEFINIÇÃO DOS MODELOS (PIPELINES)
# ══════════════════════════════════════════════════════════════════

print("\n[3/5] Definindo os três metaestimadores...")

modelos = {
    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ]),
    "Gradient Boosting": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
        )),
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            random_state=42,
        )),
    ]),
}

# ══════════════════════════════════════════════════════════════════
# 4. TREINAMENTO E AVALIAÇÃO
# ══════════════════════════════════════════════════════════════════

print("\n[4/5] Treinando e avaliando os modelos...\n")

resultados = {}

SEP = "─" * 65

for nome, pipeline in modelos.items():
    print(SEP)
    print(f"  ▶  {nome}")
    print(SEP)

    # Treino
    pipeline.fit(X_train, y_train)

    # Predição no conjunto de teste
    y_pred = pipeline.predict(X_test)

    # Métricas
    acc   = accuracy_score(y_test, y_pred)
    f1_w  = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_m  = f1_score(y_test, y_pred, average="macro",    zero_division=0)
    cm    = confusion_matrix(y_test, y_pred)
    relat = classification_report(y_test, y_pred, zero_division=0)

    # Validação cruzada (5-fold) para acurácia mais robusta
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy", n_jobs=-1)

    resultados[nome] = {
        "pipeline": pipeline,
        "acc":      acc,
        "f1_w":     f1_w,
        "f1_m":     f1_m,
        "cv_mean":  cv_scores.mean(),
        "cv_std":   cv_scores.std(),
    }

    # Exibição
    print(f"\n  Acurácia global (teste)    : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  F1-score ponderado         : {f1_w:.4f}")
    print(f"  F1-score macro             : {f1_m:.4f}")
    print(f"  Validação cruzada (5-fold) : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    print("\n  Matriz de Confusão:")
    classes = sorted(y_test.unique())
    header  = "       " + "  ".join(f"P{c}" for c in classes)
    print(f"  {header}")
    for i, linha in enumerate(cm):
        row_str = "  ".join(f"{v:3d}" for v in linha)
        print(f"  R{classes[i]}  {row_str}")

    print(f"\n  Relatório por classe:\n")
    for linha in relat.splitlines():
        print(f"    {linha}")
    print()

# ══════════════════════════════════════════════════════════════════
# 5. SELEÇÃO DO MELHOR MODELO E PERSISTÊNCIA
# ══════════════════════════════════════════════════════════════════

print("\n[5/5] Seleção do melhor modelo...\n")
print(SEP)
print(f"  {'Algoritmo':<22} {'Acurácia':>10} {'F1-pond.':>10} {'CV-mean':>10}")
print(SEP)

melhor_nome     = None
melhor_cv_mean  = -1

for nome, res in resultados.items():
    print(f"  {nome:<22} {res['acc']:>10.4f} {res['f1_w']:>10.4f} {res['cv_mean']:>10.4f}")
    if res["cv_mean"] > melhor_cv_mean:
        melhor_cv_mean = res["cv_mean"]
        melhor_nome    = nome

print(SEP)
print(f"\n  ✔  Melhor modelo: {melhor_nome}")

# Justificativa
justificativas = {
    "Random Forest": (
        "O Random Forest obteve o melhor equilíbrio entre acurácia e generalização "
        "(validação cruzada). Sua robustez a outliers, baixa propensão a overfitting "
        "via bagging e capacidade de capturar relações não-lineares sem necessidade "
        "de tuning fino tornam-no ideal para implantação em produção."
    ),
    "Gradient Boosting": (
        "O Gradient Boosting apresentou a maior acurácia entre os três modelos. "
        "Seu mecanismo de boosting sequencial corrige erros iterativamente, resultando "
        "em predições mais precisas para vinhos com notas intermediárias (5 e 6), "
        "que dominam o dataset e são as mais difíceis de separar."
    ),
    "SVM": (
        "O SVM com kernel RBF demonstrou boa acurácia após escalonamento. "
        "É recomendado quando a interpretabilidade não é prioritária e o volume "
        "de dados é moderado. Porém, seu custo computacional de inferência "
        "é maior que os modelos baseados em árvores."
    ),
}

print(f"\n  Justificativa:\n")
for linha in justificativas[melhor_nome].split(". "):
    print(f"    {linha.strip()}.")

# Persistência
melhor_pipeline = resultados[melhor_nome]["pipeline"]
joblib.dump(melhor_pipeline,  "wine_modelo.pkl")
joblib.dump(colunas_treino,   "wine_colunas.pkl")

print(f"\n  Artefatos salvos:")
print(f"    → wine_modelo.pkl   (pipeline completo: scaler + {melhor_nome})")
print(f"    → wine_colunas.pkl  (ordem das {len(colunas_treino)} features de entrada)")
print()
print("=" * 65)
print("  Treinamento concluído! Execute agora:")
print("    python wine_classificador.py")
print("    python wine_classificador.py --interativo")
print("=" * 65)