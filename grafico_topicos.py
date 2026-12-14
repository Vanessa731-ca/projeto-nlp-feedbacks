
import pandas as pd
import spacy
import re
import unicodedata
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# Carregar modelo de português
nlp = spacy.load("pt_core_news_sm")

# Ler os comentários
dados = pd.read_csv("dados/feedbacks.csv")

# Limpar os textos
def limpar_texto(texto):
    texto = texto.lower()
    texto = re.sub(r"http\S+|www\S+", "", texto)
    texto = re.sub(r"[^a-záàâãéèêíïóôõöúçñ\s]", "", texto)
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(
        letra for letra in texto
        if unicodedata.category(letra) != "Mn"
    )
    return texto

dados["comentario_limpo"] = dados["comentario"].apply(limpar_texto)

# Preparar os textos
def preparar_texto(texto):
    doc = nlp(texto)
    negacoes = ["nao", "nunca", "nem"]

    palavras = [
        token.lemma_
        for token in doc
        if token.is_alpha
        and (not token.is_stop or token.text in negacoes)
    ]

    return " ".join(palavras)

dados["texto_processado"] = dados["comentario_limpo"].apply(preparar_texto)

# Criar matriz de palavras
vetorizador = CountVectorizer()
matriz = vetorizador.fit_transform(dados["texto_processado"])

# Treinar o LDA
modelo_lda = LatentDirichletAllocation(
    n_components=3,
    random_state=42
)
modelo_lda.fit(matriz)

# Preparar os dados do gráfico
palavras = vetorizador.get_feature_names_out()

fig, eixos = plt.subplots(1, 3, figsize=(15, 6))

for numero, topico in enumerate(modelo_lda.components_):
    principais = topico.argsort()[-5:]
    nomes = palavras[principais]
    valores = topico[principais]

    eixos[numero].barh(nomes, valores)
    eixos[numero].set_title(f"Tópico {numero + 1}")
    eixos[numero].set_xlabel("Importância das palavras")

plt.suptitle("Principais assuntos nos comentários dos clientes")
plt.tight_layout()

# Salvar o gráfico
plt.savefig("grafico_topicos.png", dpi=300)

# Exibir o gráfico
plt.show()

print("\nGráfico salvo como grafico_topicos.png")
