import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import pickle

# Carregar dados
dados = pd.read_csv("heart_failure_clinical_records_dataset.csv")

# Variáveis numéricas
colunas_num = [
    'age',
    'creatinine_phosphokinase',
    'ejection_fraction',
    'platelets',
    'serum_creatinine',
    'serum_sodium',
    'time'
]

# Variáveis binárias
colunas_bin = [
    'anaemia',
    'diabetes',
    'high_blood_pressure',
    'sex',
    'smoking'
]

# Normalização apenas das numéricas
scaler = MinMaxScaler()

dados_num_norm = scaler.fit_transform(dados[colunas_num])

dados_num_norm = pd.DataFrame(
    dados_num_norm,
    columns=colunas_num
)

# Recombinar dados
dados_final = pd.concat(
    [dados_num_norm, dados[colunas_bin]],
    axis=1
)

# Treinamento
cluster_heart = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

cluster_heart.fit(dados_final)

# Salvar artefatos
pickle.dump(cluster_heart, open("cluster_heart.pkl", "wb"))
pickle.dump(scaler, open("normalizador_heart.pkl", "wb"))

# Estatísticas dos grupos
dados_final["cluster"] = cluster_heart.labels_

print("\n=== PERFIL DOS CLUSTERS ===")
print(dados_final.groupby("cluster").mean())

print("\nTreinamento concluído!")