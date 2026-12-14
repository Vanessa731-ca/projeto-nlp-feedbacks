
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Carregar os comentários
dados = pd.read_csv("dados/feedbacks.csv")

# Classificar manualmente os exemplos para ensinar o modelo
dados["sentimento"] = [
    "positivo", "positivo", "neutro", "negativo", "negativo",
    "positivo", "negativo", "positivo", "negativo", "positivo",
    "negativo", "positivo", "negativo", "positivo", "neutro"
]

# Transformar os comentários em números
vetorizador = TfidfVectorizer()
X = vetorizador.fit_transform(dados["comentario"])

# Separar as classificações
y = dados["sentimento"]

# Criar e treinar o modelo
modelo = LogisticRegression(max_iter=1000)
modelo.fit(X, y)

# Fazer a análise dos comentários
dados["sentimento_previsto"] = modelo.predict(X)

# Mostrar os resultados
print("\nANÁLISE DE SENTIMENTOS\n")

print(dados[[
    "comentario",
    "sentimento",
    "sentimento_previsto"
]].to_string(index=False))

# Mostrar a quantidade de cada sentimento
print("\nRESUMO DOS SENTIMENTOS:")
print(dados["sentimento_previsto"].value_counts())