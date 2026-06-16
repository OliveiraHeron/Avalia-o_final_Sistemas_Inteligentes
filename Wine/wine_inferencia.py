import pandas as pd
import joblib

def carregar_modulo_inferencia():
    """Carrega o modelo treinado e a ordem correta das colunas."""
    try:
        modelo = joblib.load("wine_modelo.pkl")
        colunas_treino = joblib.load("wine_colunas.pkl")
        print("Modelo e metadados carregados com sucesso!")
        return modelo, colunas_treino
    except FileNotFoundError:
        print("Erro: Arquivos 'wine_modelo.pkl' ou 'wine_colunas.pkl' não encontrados.")
        print("Execute o script de treinamento primeiro para gerá-los.")
        return None, None

def prever_qualidade_vinho(novos_dados, modelo, colunas_treino):
    """Realiza a inferência garantindo que as colunas estejam alinhadas."""
    # Transforma os dados em DataFrame
    df_inferencia = pd.DataFrame(novos_dados)

    # Garante que a ordem das colunas seja exatamente a mesma do treinamento
    # Preenche com 0 caso alguma coluna opcional esteja faltando
    df_inferencia = df_inferencia.reindex(columns=colunas_treino, fill_value=0)

    # Realiza a predição da qualidade
    predicoes = modelo.predict(df_inferencia)
    return predicoes

if __name__ == "__main__":
    print("=" * 60)
    print("MÓDULO DE INFERÊNCIA — DEMONSTRAÇÃO DO MODELO EM AÇÃO")
    print("=" * 60)

    # 1. Carrega o artefato do modelo implantado
    modelo, colunas = carregar_modulo_inferencia()

    if modelo is not None:
        # 2. Simulando a chegada de novos vinhos para classificação
        # NOTA: 'wine_type': 0 para Tinto, 1 para Branco
        novos_vinhos = [
            {
                "fixed acidity": 7.4, "volatile acidity": 0.70, "citric acid": 0.00,
                "residual sugar": 1.9, "chlorides": 0.076, "free sulfur dioxide": 11.0,
                "total sulfur dioxide": 34.0, "density": 0.9978, "pH": 3.51,
                "sulphates": 0.56, "alcohol": 9.4, "wine_type": 0  # Tinto
            },
            {
                "fixed acidity": 6.3, "volatile acidity": 0.30, "citric acid": 0.34,
                "residual sugar": 1.6, "chlorides": 0.049, "free sulfur dioxide": 14.0,
                "total sulfur dioxide": 132.0, "density": 0.9940, "pH": 3.30,
                "sulphates": 0.49, "alcohol": 9.5, "wine_type": 1  # Branco
            }
        ]

        # 3. Executa a inferência
        resultados = prever_qualidade_vinho(novos_vinhos, modelo, colunas)

        # 4. Exibe os resultados obtidos
        print("\n" + "─" * 50)
        print("RESULTADOS DA INFERÊNCIA:")
        print("─" * 50)
        tipos_vinho = {0: "Tinto", 1: "Branco"}

        for idx, qual_predita in enumerate(resultados):
            tipo = tipos_vinho[novos_vinhos[idx]["wine_type"]]
            alc = novos_vinhos[idx]["alcohol"]
            print(
                f"Vinho {idx + 1} [{tipo} | Teor Alc.: {alc}%] "
                f"-> Qualidade Predita: {qual_predita}"
            )

        print("─" * 50)