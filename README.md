# Análise Inteligente de Feedbacks de Clientes com PLN

## Sobre o projeto

Este projeto foi desenvolvido como atividade acadêmica e tem como objetivo analisar comentários de clientes sobre produtos utilizando técnicas de Processamento de Linguagem Natural (PLN) com Python.

A proposta é identificar opiniões dos consumidores, analisar sentimentos e encontrar assuntos que aparecem com frequência nos comentários.

## Tecnologias utilizadas

- Python
- Pandas
- spaCy
- NLTK
- Scikit-learn
- Matplotlib
- Gensim

## Etapas do projeto

O desenvolvimento foi dividido em algumas etapas:

1. **Leitura dos dados:** importação dos comentários dos clientes a partir de um arquivo CSV.
2. **Pré-processamento:** limpeza dos textos, remoção de caracteres desnecessários e preparação dos comentários.
3. **Vetorização:** utilização da técnica TF-IDF para transformar os textos em dados numéricos.
4. **Análise de sentimentos:** classificação dos comentários em positivos e negativos.
5. **Identificação de tópicos:** aplicação do algoritmo LDA para encontrar assuntos recorrentes.
6. **Agrupamento:** utilização do K-Means para organizar comentários com características semelhantes.
7. **Visualização:** criação de gráficos para apresentar os resultados das análises.

## Resultados

A análise foi realizada com uma base de 15 comentários de clientes.

Os resultados apresentaram:
- 9 comentários classificados como positivos.
- 6 comentários classificados como negativos.
- Identificação de tópicos recorrentes nos comentários.
- Agrupamento dos textos por características semelhantes.

Também foram gerados gráficos para facilitar a visualização dos resultados.

## Estrutura dos arquivos

- `Dados/feedbacks.csv`: base de comentários utilizada.
- `projeto_nlp.py`: arquivo principal do projeto.
- `preprocessamento.py`: preparação e limpeza dos textos.
- `vetorizacao.py`: representação numérica dos comentários.
- `analise_sentimentos.py`: análise de sentimentos.
- `topicos.py`: identificação de tópicos.
- `graficos.py`: geração de gráficos.
- `agrupamento.py`: agrupamento dos comentários.
- `grafico_topicos.py`: visualização dos tópicos.
- `grafico_sentimentos.png`: gráfico de sentimentos.
- `grafico_topicos.png`: gráfico de tópicos.
- `grafico_agrupamento.png`: gráfico de agrupamento.

## Considerações finais

O desenvolvimento deste projeto permitiu colocar em prática conceitos de Processamento de Linguagem Natural e análise de dados, utilizando Python e suas bibliotecas.

A atividade demonstrou como os comentários dos clientes podem ser organizados e analisados para gerar informações que ajudam a compreender melhor suas opiniões.

---

**Projeto acadêmico – Gestão da Tecnologia da Informação.**