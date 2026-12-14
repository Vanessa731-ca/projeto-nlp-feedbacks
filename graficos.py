
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Carregar os comentários
dados = pd.read_csv("dados/feedbacks.csv")

# Classificações utilizadas no treinamento
dados["sentimento"] = [
    "positivo", "positivo", "neutro", "negativo", "negativo",
    "positivo", "negativo", "positivo", "negativo", "positivo",
    "negativo", "positivo", "negativo", "positivo", "neutro"
]

# Transformar os comentários em números
vetorizador = TfidfVectorizer()
X = vetorizador.fit_transform(dados["comentario"])

# Treinar o modelo
modelo = LogisticRegression(max_iter=1000)
modelo.fit(X, dados["sentimento"])

# Prever os sentimentos
dados["sentimento_previsto"] = modelo.predict(X)

# Contar os resultados
contagem = dados["sentimento_previsto"].value_counts()

# Criar o gráfico
plt.figure(figsize=(8, 5))
contagem.plot(kind="bar", color=["seagreen", "salmon"])

plt.title("Análise de Sentimentos dos Clientes")
plt.xlabel("Sentimento")
plt.ylabel("Quantidade de comentários")
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.4)

# Salvar o gráfico
plt.tight_layout()
plt.savefig("grafico_sentimentos.png")

# Exibir o gráfico
plt.show()

print("\nGráfico salvo como grafico_sentimentos.png")
