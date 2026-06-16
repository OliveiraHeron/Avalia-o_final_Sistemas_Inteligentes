import pickle
import pandas as pd

colunas_modelo = [
    'age',
    'creatinine_phosphokinase',
    'ejection_fraction',
    'platelets',
    'serum_creatinine',
    'serum_sodium',
    'time',
    'anaemia',
    'diabetes',
    'high_blood_pressure',
    'sex',
    'smoking'
]

# Paciente desconhecido
dados_numericos = pd.DataFrame(
    [[65,150,25,200000,1.3,135,50]],
    columns=[
        'age',
        'creatinine_phosphokinase',
        'ejection_fraction',
        'platelets',
        'serum_creatinine',
        'serum_sodium',
        'time'
    ]
)

dados_binarios = {
    'anaemia':1,
    'diabetes':0,
    'high_blood_pressure':1,
    'sex':1,
    'smoking':0
}

# Carregar scaler
scaler = pickle.load(
    open("normalizador_heart.pkl","rb")
)

dados_num_norm = scaler.transform(
    dados_numericos
)

dados_num_norm = pd.DataFrame(
    dados_num_norm,
    columns=dados_numericos.columns
)

for coluna, valor in dados_binarios.items():
    dados_num_norm[coluna] = valor

paciente_final = dados_num_norm[colunas_modelo]

# Carregar modelo
modelo = pickle.load(
    open("cluster_heart.pkl","rb")
)

grupo = modelo.predict(
    paciente_final
)

print("\n=== RESULTADO ===")
print(f"Paciente pertence ao Cluster {grupo[0]}")