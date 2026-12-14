
import pandas as pd
import spacy
import re
import unicodedata
from nltk.stem.snowball import SnowballStemmer

# Carregar o modelo de português
nlp = spacy.load("pt_core_news_sm")

# Preparar o stemming
stemmer = SnowballStemmer("portuguese")

# Ler os comentários
dados = pd.read_csv("dados/feedbacks.csv")

# Função de limpeza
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

# Aplicar limpeza
dados["comentario_limpo"] = dados["comentario"].apply(limpar_texto)

# Tokenização e remoção de stopwords
def processar_texto(texto):
    doc = nlp(texto)

    # Preservar palavras de negação
    negacoes = ["nao", "nunca", "nem"]

    tokens = [
        token.text for token in doc
        if token.is_alpha
        and (not token.is_stop or token.text in negacoes)
    ]

    return tokens

dados["tokens"] = dados["comentario_limpo"].apply(processar_texto)

# Stemming
def aplicar_stemming(tokens):
    return [stemmer.stem(palavra) for palavra in tokens]

dados["stemming"] = dados["tokens"].apply(aplicar_stemming)

# Lematização
def aplicar_lematizacao(texto):
    doc = nlp(texto)
    return [
        token.lemma_
        for token in doc
        if token.is_alpha
        and (not token.is_stop or token.text in ["nao", "nunca", "nem"])
    ]

dados["lematizacao"] = dados["comentario_limpo"].apply(aplicar_lematizacao)

# Exibir resultados
print("\nRESULTADO DO PROCESSAMENTO DOS TEXTOS\n")

print(dados[[
    "comentario",
    "comentario_limpo",
    "tokens",
    "stemming",
    "lematizacao"
]].to_string(index=False))
