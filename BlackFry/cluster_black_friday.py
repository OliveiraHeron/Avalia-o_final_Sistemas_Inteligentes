import pickle
import pandas as pd

# ------------------------------------------------------------------
# 1. CARREGAR OS ARTEFATOS GERADOS PELO PIPELINE DE TREINAMENTO
# ------------------------------------------------------------------
try:
    normalizador    = pickle.load(open('normalizador_black_friday.pkl', 'rb'))
    modelos         = pickle.load(open('modelos_producao_black_friday.pkl', 'rb'))
    colunas_treino  = pickle.load(open('colunas_black_friday.pkl', 'rb'))
except FileNotFoundError:
    print("ERRO: Execute primeiro 'black_friday_classificador.py' para gerar os modelos.")
    exit(1)

# ------------------------------------------------------------------
# 2. CIRCUNSTÂNCIA DE UMA NOVA VENDA
#    Valores devem usar o mesmo vocabulário presente no CSV original:
#      gender          → 'Male' | 'Female' | 'Other'
#      city            → 'San Francisco' | 'Dallas' | 'Phoenix' | 'Miami' | 'Los Angeles'
#      customer_segment→ 'New' | 'Returning' | 'Loyal' | 'VIP'
#      is_weekend      → 0 ou 1
#      is_black_friday → 0 ou 1
# ------------------------------------------------------------------
circunstancia_venda = pd.DataFrame([{
    'gender':           'Female',
    'city':             'Los Angeles',
    'customer_segment': 'Loyal',
    'is_weekend':       1,
    'is_black_friday':  1,
    'quantity':         2,
    'original_price':   500.0,
    'discount_pct':     10,
    'final_price':      450.0,
    'purchase_amount':  450.0,
    'purchase_hour':    18,
}])

print("=" * 60)
print("  SISTEMA INTELIGENTE — PREDIÇÃO DE VENDAS BLACK FRIDAY")
print("=" * 60)
print("Circunstância recebida:")
print(f"  • Gênero         : {circunstancia_venda['gender'][0]}")
print(f"  • Cidade         : {circunstancia_venda['city'][0]}")
print(f"  • Segmento       : {circunstancia_venda['customer_segment'][0]}")
print(f"  • Black Friday?  : {'Sim' if circunstancia_venda['is_black_friday'][0] else 'Não'}")
print(f"  • Final de semana: {'Sim' if circunstancia_venda['is_weekend'][0] else 'Não'}")
print(f"  • Qtd. Itens     : {circunstancia_venda['quantity'][0]}")
print(f"  • Valor Final    : R$ {circunstancia_venda['purchase_amount'][0]:.2f}")
print("-" * 60)

# ------------------------------------------------------------------
# 3. PRÉ-PROCESSAMENTO — IDÊNTICO AO DO TREINAMENTO
# ------------------------------------------------------------------
dados_entrada = circunstancia_venda.copy()

# Garantir tipos string nas colunas categóricas
for col in dados_entrada.select_dtypes(include=['object', 'str']).columns:
    dados_entrada[col] = dados_entrada[col].astype(str)

# One-hot encoding do novo registro
dados_enc = pd.get_dummies(dados_entrada, drop_first=False, dtype=int)

# Alinhar com as colunas vistas no treinamento (preenche com 0 as ausentes)
novo_registro = pd.DataFrame(0, index=[0], columns=colunas_treino)
for col in dados_enc.columns:
    if col in novo_registro.columns:
        novo_registro[col] = dados_enc[col].values

# Normalizar as colunas numéricas contínuas
num_cols_treino = normalizador.feature_names_in_
novo_registro[num_cols_treino] = normalizador.transform(
    novo_registro[num_cols_treino].astype(float)
)

# ------------------------------------------------------------------
# 4. INFERÊNCIA — PREDIÇÃO E GRAU DE CERTEZA
# ------------------------------------------------------------------
NOMES_EXIBICAO = {
    'product_category': 'Categoria do Produto',
    'payment_method':   'Forma de Pagamento',
    'age_group':        'Faixa Etária do Comprador',
}

for meta, modelo in modelos.items():
    nome_print     = NOMES_EXIBICAO.get(meta, meta)
    classe_predita = modelo.predict(novo_registro)[0]
    probabilidades = modelo.predict_proba(novo_registro)[0]

    idx_pred      = modelo.classes_.tolist().index(classe_predita)
    grau_certeza  = probabilidades[idx_pred] * 100

    print(f"\n▶ {nome_print}")
    print(f"  • Indicação        : {classe_predita}")
    print(f"  • Grau de certeza  : {grau_certeza:.2f}%")

    # Distribuição completa de probabilidades por classe
    print("  • Probabilidades por classe:")
    for cls, prob in sorted(zip(modelo.classes_, probabilidades),
                            key=lambda x: x[1], reverse=True):
        barra = '█' * int(prob * 20)
        print(f"      {cls:<20} {prob*100:5.1f}%  {barra}")

    # Interpretação do grau de certeza
    if grau_certeza < 40:
        status = "⚠ Baixa confiança — recomenda-se validação adicional."
    elif grau_certeza < 70:
        status = "○ Confiança moderada — útil para recomendação padrão."
    else:
        status = "✔ Alta confiança — direcionar campanha imediatamente."
    print(f"  • Status           : {status}")

print("\n" + "=" * 60)
print("Inferência concluída com sucesso.")
print("=" * 60)