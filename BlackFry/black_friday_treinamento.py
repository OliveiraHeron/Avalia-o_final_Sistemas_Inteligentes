import pandas as pd
import numpy as np
import pandas.api.types as ptypes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score


def carregar_e_limpar_dados(caminho_csv):
    """
    Carrega o dataset da Black Friday e realiza limpeza básica.
    """
    try:
        dados = pd.read_csv(caminho_csv)
    except FileNotFoundError:
        dados = pd.read_csv(caminho_csv, sep=None, engine='python')

    # Remover duplicatas caso existam
    dados = dados.drop_duplicates()
    return dados


def preparar_atributos_contexto(dados, targets):
    """
    Isola as circunstâncias da venda (features) de forma segura contra tipos mistos.
    Remove identificadores únicos e variáveis-alvo antes de codificar.
    """
    # Identificadores puros que não devem entrar como features
    cols_identificadores = [
        'transaction_id', 'customer_id', 'user_id', 'product_id', 'purchase_date'
    ]

    # Remove targets e identificadores (comparação case-insensitive)
    excluir = set(c.lower() for c in cols_identificadores + targets)
    features_originais = [col for col in dados.columns if col.lower() not in excluir]

    X_raw = dados[features_originais].copy()

    # Tratamento de nulos baseado no tipo real da coluna
    for col in X_raw.columns:
        if ptypes.is_numeric_dtype(X_raw[col]):
            X_raw[col] = X_raw[col].fillna(X_raw[col].median())
        else:
            moda = X_raw[col].mode()
            X_raw[col] = X_raw[col].fillna(moda[0] if len(moda) > 0 else 'desconhecido')
            X_raw[col] = X_raw[col].astype(str)

    # One-hot encoding — drop_first=False para preservar todas as categorias na inferência
    X_enc = pd.get_dummies(X_raw, drop_first=False, dtype=int)
    return X_enc, features_originais


def calcular_metricas_completas(y_true, y_pred):
    """
    Calcula Acurácia Global, Sensibilidade, Especificidade e F1-Score (macro).
    Suporta classificação multiclasse via média macro.
    """
    cm = confusion_matrix(y_true, y_pred)
    num_classes = cm.shape[0]

    sensibilidades = []
    especificidades = []

    for i in range(num_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        espec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        sensibilidades.append(sens)
        especificidades.append(espec)

    acuracia_global = accuracy_score(y_true, y_pred)
    sensibilidade_macro = float(np.mean(sensibilidades))
    especificidade_macro = float(np.mean(especificidades))
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)

    return acuracia_global, sensibilidade_macro, especificidade_macro, f1_macro


def treinar_classificador_contextual(X, y):
    """
    Treina um RandomForestClassifier estratificado para a variável-alvo fornecida.
    Retorna o modelo, os dados de teste, as predições e as quatro métricas exigidas.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    modelo = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    metricas = calcular_metricas_completas(y_test, y_pred)

    return modelo, y_test, y_pred, metricas