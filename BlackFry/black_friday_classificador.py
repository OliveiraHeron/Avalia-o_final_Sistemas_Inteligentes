import pickle
import warnings
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report

import black_friday_treinamento as bft

warnings.filterwarnings('ignore')

print("=" * 60)
print("        PIPELINE DE TREINAMENTO — BLACK FRIDAY RETAIL")
print("=" * 60)

# ------------------------------------------------------------------
# 1. CARREGAR E LIMPAR OS DADOS
# ------------------------------------------------------------------
dados = bft.carregar_e_limpar_dados('retail_black_friday_sales_100k.csv')
print(f"Dataset carregado: {dados.shape[0]} registros | {dados.shape[1]} colunas")
print(f"Colunas disponíveis: {list(dados.columns)}\n")

# ------------------------------------------------------------------
# 2. DEFINIR AS TRÊS VARIÁVEIS-ALVO
#    Mapeamento: chave interna → nome exato da coluna no CSV
# ------------------------------------------------------------------
TARGETS = {
    'product_category': 'product_category',
    'payment_method':   'payment_method',
    'age_group':        'age_group',
}

targets_reais = list(TARGETS.values())

# ------------------------------------------------------------------
# 3. PRÉ-PROCESSAMENTO DAS FEATURES
#    Remove IDs, datas e as próprias variáveis-alvo antes de codificar
# ------------------------------------------------------------------
X_enc, features_usadas = bft.preparar_atributos_contexto(dados, targets_reais)
print(f"Features utilizadas no treinamento ({len(features_usadas)}):")
for f in features_usadas:
    print(f"  • {f}")

# Normalizar apenas as colunas numéricas contínuas
COLUNAS_NUMERICAS = [
    c for c in ['original_price', 'discount_pct', 'final_price',
                'quantity', 'purchase_amount', 'purchase_hour']
    if c in X_enc.columns
]

scaler = MinMaxScaler()
if COLUNAS_NUMERICAS:
    X_enc[COLUNAS_NUMERICAS] = scaler.fit_transform(
        X_enc[COLUNAS_NUMERICAS].astype(float)
    )

# Persistir artefatos necessários para a inferência
pickle.dump(scaler,                open('normalizador_black_friday.pkl', 'wb'))
pickle.dump(list(X_enc.columns),   open('colunas_black_friday.pkl',     'wb'))
pickle.dump(features_usadas,       open('features_black_friday.pkl',    'wb'))

# ------------------------------------------------------------------
# 4. TREINAMENTO DOS TRÊS CLASSIFICADORES
# ------------------------------------------------------------------
modelos_producao = {}

for label, coluna in TARGETS.items():
    print("\n" + "=" * 60)
    print(f"  Treinando classificador para: {coluna}")
    print("=" * 60)

    # Variável-alvo — preenche nulos pela moda
    y = dados[coluna].fillna(dados[coluna].mode()[0]).astype(str)

    print(f"  Distribuição das classes:")
    for cls, cnt in y.value_counts().items():
        print(f"    {cls}: {cnt} ({cnt/len(y)*100:.1f}%)")

    modelo, y_test, y_pred, metricas = bft.treinar_classificador_contextual(X_enc, y)
    acc_g, sens, espec, f1 = metricas

    print(f"\n  ★ Métricas — Matriz de Confusão (macro):")
    print(f"    • Acurácia Global : {acc_g:.4f}")
    print(f"    • Sensibilidade   : {sens:.4f}")
    print(f"    • Especificidade  : {espec:.4f}")
    print(f"    • F1-Score (Macro): {f1:.4f}")

    print(f"\n  Relatório detalhado por classe:")
    print(classification_report(y_test, y_pred, zero_division=0))

    modelos_producao[label] = modelo

# ------------------------------------------------------------------
# 5. EXPORTAR MODELOS
# ------------------------------------------------------------------
pickle.dump(modelos_producao, open('modelos_producao_black_friday.pkl', 'wb'))

print("=" * 60)
print("Pipeline concluído! Artefatos exportados:")
print("  • modelos_producao_black_friday.pkl")
print("  • normalizador_black_friday.pkl")
print("  • colunas_black_friday.pkl")
print("  • features_black_friday.pkl")
print("=" * 60)