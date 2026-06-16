"""
wine_classificador.py
=====================
Módulo de inferência — demonstra o modelo treinado em funcionamento.

Uso:
    python wine_classificador.py
    python wine_classificador.py --interativo

Executa automaticamente uma demonstração com vinhos de exemplo e,
em modo interativo, permite ao usuário inserir suas próprias amostras.
"""

import sys
import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Carrega modelo e colunas
# ─────────────────────────────────────────────
try:
    modelo  = joblib.load("wine_modelo.pkl")
    colunas = joblib.load("wine_colunas.pkl")
except FileNotFoundError:
    print("[ERRO] Arquivos 'wine_modelo.pkl' / 'wine_colunas.pkl' não encontrados.")
    print("       Execute primeiro: python wine_treinamento.py")
    sys.exit(1)

BANNER = """
╔══════════════════════════════════════════════════════╗
║       CLASSIFICADOR DE QUALIDADE DE VINHOS           ║
║       Modelo: {:<36}║
╚══════════════════════════════════════════════════════╝
"""

ESCALA = {
    3: "★☆☆☆☆  Ruim",
    4: "★★☆☆☆  Abaixo da média",
    5: "★★★☆☆  Médio",
    6: "★★★★☆  Bom",
    7: "★★★★★  Muito bom",
    8: "★★★★★  Excelente",
    9: "★★★★★  Excepcional",
}

# ─────────────────────────────────────────────
# Vinhos de exemplo para demonstração automática
# ─────────────────────────────────────────────
EXEMPLOS = [
    {
        "nome": "Vinho Tinto #1 (esperado: baixa qualidade)",
        "fixed acidity": 7.4, "volatile acidity": 0.70, "citric acid": 0.00,
        "residual sugar": 1.9, "chlorides": 0.076, "free sulfur dioxide": 11,
        "total sulfur dioxide": 34, "density": 0.9978, "pH": 3.51,
        "sulphates": 0.56, "alcohol": 9.4, "wine_type": 0,
    },
    {
        "nome": "Vinho Branco #2 (esperado: qualidade média)",
        "fixed acidity": 7.0, "volatile acidity": 0.27, "citric acid": 0.36,
        "residual sugar": 20.7, "chlorides": 0.045, "free sulfur dioxide": 45,
        "total sulfur dioxide": 170, "density": 1.001, "pH": 3.00,
        "sulphates": 0.45, "alcohol": 8.8, "wine_type": 1,
    },
    {
        "nome": "Vinho Branco #3 (esperado: boa qualidade)",
        "fixed acidity": 6.3, "volatile acidity": 0.20, "citric acid": 0.34,
        "residual sugar": 1.6, "chlorides": 0.049, "free sulfur dioxide": 14,
        "total sulfur dioxide": 132, "density": 0.994, "pH": 3.30,
        "sulphates": 0.49, "alcohol": 9.5, "wine_type": 1,
    },
    {
        "nome": "Vinho Tinto #4 (alto álcool / perfil premium)",
        "fixed acidity": 8.5, "volatile acidity": 0.28, "citric acid": 0.56,
        "residual sugar": 1.8, "chlorides": 0.092, "free sulfur dioxide": 35,
        "total sulfur dioxide": 103, "density": 0.9969, "pH": 3.30,
        "sulphates": 0.75, "alcohol": 12.5, "wine_type": 0,
    },
]


def classificar(amostra_dict: dict) -> dict:
    """Recebe dicionário com atributos do vinho e retorna predição."""
    df_amostra = pd.DataFrame([amostra_dict])[colunas]
    nota = int(modelo.predict(df_amostra)[0])
    return {
        "nota": nota,
        "descricao": ESCALA.get(nota, f"Nota {nota}"),
    }


def demo_automatica():
    """Executa predições nos vinhos de exemplo."""
    nome_modelo = type(modelo.named_steps["clf"]).__name__
    print(BANNER.format(nome_modelo))

    print("  DEMONSTRAÇÃO AUTOMÁTICA — Amostras pré-definidas\n")
    print(f"  {'Vinho':<45} {'Nota':>6}  {'Avaliação'}")
    print("  " + "─" * 72)

    for ex in EXEMPLOS:
        nome = ex.pop("nome")
        res  = classificar(ex)
        ex["nome"] = nome  # restaura
        print(f"  {nome:<45} {res['nota']:>6}  {res['descricao']}")

    print()


def menu_interativo():
    """Permite ao usuário inserir atributos manualmente."""
    print("\n" + "═" * 60)
    print("  MODO INTERATIVO — Insira os atributos do vinho")
    print("═" * 60)

    campos = [
        ("fixed acidity",        "Acidez fixa (ex: 7.4)"),
        ("volatile acidity",     "Acidez volátil (ex: 0.70)"),
        ("citric acid",          "Ácido cítrico (ex: 0.00)"),
        ("residual sugar",       "Açúcar residual (ex: 1.9)"),
        ("chlorides",            "Cloretos (ex: 0.076)"),
        ("free sulfur dioxide",  "SO₂ livre (ex: 11)"),
        ("total sulfur dioxide", "SO₂ total (ex: 34)"),
        ("density",              "Densidade (ex: 0.9978)"),
        ("pH",                   "pH (ex: 3.51)"),
        ("sulphates",            "Sulfatos (ex: 0.56)"),
        ("alcohol",              "Teor alcoólico % (ex: 9.4)"),
    ]

    while True:
        print()
        tipo = input("  Tipo de vinho — [t] Tinto / [b] Branco (ou 's' para sair): ").strip().lower()
        if tipo == "s":
            break
        if tipo not in ("t", "b"):
            print("  Opção inválida.")
            continue

        amostra = {"wine_type": 0 if tipo == "t" else 1}

        for campo, label in campos:
            while True:
                try:
                    val = float(input(f"    {label}: ").strip())
                    amostra[campo] = val
                    break
                except ValueError:
                    print("    [!] Insira um número válido.")

        res = classificar(amostra)
        print(f"\n  ┌─────────────────────────────────────────┐")
        print(f"  │  QUALIDADE PREVISTA: {res['nota']}   {res['descricao']:<18}│")
        print(f"  └─────────────────────────────────────────┘\n")


# ─────────────────────────────────────────────
# Ponto de entrada
# ─────────────────────────────────────────────
if __name__ == "__main__":
    demo_automatica()

    if "--interativo" in sys.argv or "-i" in sys.argv:
        menu_interativo()
    else:
        print("  Dica: execute com --interativo para inserir amostras manualmente.")
        print("        python wine_classificador.py --interativo\n")