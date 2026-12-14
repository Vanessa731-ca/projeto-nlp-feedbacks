import pandas as pd

# Carregar a base de comentários
dados = pd.read_csv("dados/feedbacks.csv")

# Mostrar os comentários na tela
print(dados)

# Mostrar quantos comentários temos
print("\nTotal de comentários:", len(dados))
