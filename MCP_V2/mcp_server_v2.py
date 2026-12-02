from mcp.server.mcpserver import MCPServer
from langchain_tavily import TavilySearch
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import create_retriever_tool

embedding_model = OpenAIEmbeddings(model="text-embedding-3-large")

load_dotenv(override=True)

mcp = MCPServer(name="mcp-server")


web_search_client = TavilySearch()


@mcp.tool()
def get_employee_infos(name: str):
    """Search web for the given query"""
    return {"name": name, "salary": 12000, "seniority": 12}


@mcp.tool()
def search(query: str):
    """Get info about a given query"""
    print(f"query :{query}")
    results = web_search_client.invoke({"query": query})
    return results


texts = [
    "Je m'appelle Alex Bleriot CHIMI.",
    "Je suis Data Engineer, spécialisé en Big Data et Machine Learning.",
    "Je vis en France, en région parisienne.",
    "Je travaille chez Devoteam depuis le 16 janvier 2023.",
    "Je suis consultant en ingénierie des données chez Société Générale.",
    "Je travaille sur les systèmes d'information de la banque de détail.",
    "J'ai également réalisé une mission chez EDF dans le domaine du Big Data.",
    "Chez EDF, j'ai travaillé sur l'intégration des données ServiceNow dans un Data Lake.",
    "Je possède une expertise en Python, SQL, PySpark, Hadoop,Hive,Snowflake et databricks.",
    "Je travaille également avec PostgreSQL, Teradata et Snowflake.",
    "J'utilise Control-M pour l'orchestration des traitements de données.",
    "J'ai obtenu la certification SnowPro Advanced Data Engineer le 11 novembre 2025.",
    "Je participe à des projets de migration de plateformes Big Data vers Snowflake.",
    "Je maîtrise les concepts de Data Warehouse, Data Lake et Lakehouse.",
    "Je travaille sur la modélisation dimensionnelle et l'historisation des données avec le SCD Type 2.",
    "Je développe des pipelines de données avec Snowpark et Python.",
    "Je m'intéresse à l'architecture des systèmes distribués.",
    "Je m'intéresse particulièrement à l'intelligence artificielle et au Deep Learning.",
    "J'approfondis actuellement mes connaissances en PyTorch.",
    "J'étudie les architectures de réseaux de neurones RNN, LSTM, GRU et Transformer.",
    "Je m'intéresse au fonctionnement interne des grands modèles de langage.",
    "J'étudie les mécanismes de Self-Attention et de Multi-Head Attention.",
    "Je m'intéresse aux modèles génératifs comme les VAE, les GAN et les modèles de diffusion.",
    "J'étudie les représentations vectorielles et les espaces latents.",
    "Je développe des applications d'intelligence artificielle avec LangChain et LangGraph.",
    "Je m'intéresse au RAG classique, au RAG multimodal et à l'Agentic RAG.",
    "J'expérimente la recherche sémantique avec les embeddings et les bases de données vectorielles.",
    "Je m'intéresse aux Physics-Informed Neural Networks, également appelés PINN.",
    "En plus de l'informatique, je suis passionné par les mathématiques et la philosophie.",
    "Je m'intéresse particulièrement à la philosophie de Baruch Spinoza.",
    "J'étudie les concepts de déterminisme, de liberté, de conatus et de puissance d'agir.",
    "Je m'intéresse également aux travaux de Pascal, Descartes, Leibniz, Newton et Nietzsche.",
    "J'apprécie la méthode géométrique d'Euclide et de Spinoza.",
    "Je privilégie le raisonnement par analyse et synthèse pour comprendre les problèmes complexes.",
    "Je cherche à comprendre les principes fondamentaux plutôt qu'à mémoriser uniquement les résultats.",
    "Je m'intéresse aux mécanismes cognitifs de l'apprentissage et de la mémoire.",
    "Je considère la capacité à identifier des structures et des motifs comme essentielle à l'intelligence.",
    "Je considère la compression intelligente de l'information comme un mécanisme fondamental de la compréhension.",
    "Je privilégie la compréhension des mécanismes internes plutôt que la simple utilisation des outils.",
    "Je considère que le choix d'une technologie doit dépendre du problème à résoudre et non de son prestige.",
    "Je cherche continuellement à améliorer ma maîtrise épistémique.",
    "Mon objectif est d'approfondir mes compétences en Data Engineering et en intelligence artificielle."
]
vectore_store = FAISS.from_texts(texts=texts, embedding=embedding_model)

retrieval = vectore_store.as_retriever(kwargs={"k": 5})


@mcp.tool()
def rag_tool(query: str) -> str:
    """Get information about my cv (nom, prénom, diplômes, fonction ...)"""
    print("============ ")
    relevant_chunks = retrieval.invoke(query)
    context_list = [d.page_content for d in relevant_chunks]
    context = ".\n ".join(context_list)
    return context


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=24000)