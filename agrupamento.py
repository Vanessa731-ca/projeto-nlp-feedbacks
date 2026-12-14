
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# Carregar os comentários
dados = pd.read_csv("dados/feedbacks.csv")

# Transformar os comentários em números
vetorizador = TfidfVectorizer()
matriz = vetorizador.fit_transform(dados["comentario"])

# Criar o modelo K-Means com 3 grupos
modelo = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Agrupar os comentários
dados["grupo"] = modelo.fit_predict(matriz)

# Mostrar os resultados
print("\nAGRUPAMENTO DE COMENTÁRIOS COM K-MEANS\n")

for grupo in sorted(dados["grupo"].unique()):
    print(f"\nGRUPO {grupo + 1}:")

    comentarios = dados[dados["grupo"] == grupo]["comentario"]

    for comentario in comentarios:
        print("-", comentario)

# Contar comentários em cada grupo
contagem = dados["grupo"].value_counts().sort_index()

# Criar gráfico
plt.figure(figsize=(8, 5))
contagem.plot(kind="bar")

plt.title("Agrupamento de Comentários com K-Means")
plt.xlabel("Grupos")
plt.ylabel("Quantidade de comentários")
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("grafico_agrupamento.png", dpi=300)
plt.show()

print("\nGráfico salvo como grafico_agrupamento.png")
