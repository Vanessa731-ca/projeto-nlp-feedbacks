
import pandas as pd
import spacy
import re
import unicodedata
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# Carregar o modelo de português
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

# Remover palavras comuns e separar os termos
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

# Transformar os textos em uma contagem de palavras
vetorizador = CountVectorizer()
matriz = vetorizador.fit_transform(dados["texto_processado"])

# Criar o modelo LDA com 3 tópicos
modelo_lda = LatentDirichletAllocation(
    n_components=3,
    random_state=42
)

modelo_lda.fit(matriz)

# Mostrar as principais palavras de cada tópico
palavras = vetorizador.get_feature_names_out()

print("\nIDENTIFICAÇÃO DE TÓPICOS COM LDA\n")

for numero, topico in enumerate(modelo_lda.components_):
    principais = topico.argsort()[-5:][::-1]
    termos = [palavras[i] for i in principais]

    print(f"Tópico {numero + 1}: {', '.join(termos)}")
