
import pandas as pd
import spacy
import re
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer

# Carregar o modelo de português
nlp = spacy.load("pt_core_news_sm")

# Ler os comentários
dados = pd.read_csv("dados/feedbacks.csv")

# Limpar os comentários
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

# Palavras comuns que não ajudam na análise
stopwords_pt = [
    "o", "a", "os", "as", "um", "uma", "de", "do", "da",
    "dos", "das", "em", "no", "na", "nos", "nas", "com",
    "para", "por", "mas", "e", "que", "muito", "muita"
]

# Criar o modelo TF-IDF
vetorizador = TfidfVectorizer(stop_words=stopwords_pt)

# Transformar os comentários em números
matriz_tfidf = vetorizador.fit_transform(dados["comentario_limpo"])

# Mostrar os resultados
print("\nREPRESENTAÇÃO VETORIAL COM TF-IDF\n")
print("Quantidade de comentários e palavras:")
print(matriz_tfidf.shape)

print("\nPalavras identificadas:")
print(vetorizador.get_feature_names_out())

print("\nMatriz TF-IDF:")
print(matriz_tfidf.toarray().round(2))
