from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from dotenv.ipython import load_dotenv
#from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain.tools import tool
from langchain.messages import HumanMessage
from langchain_openai.embeddings import OpenAIEmbeddings
from  langchain_core.tools import create_retriever_tool


# charger les variables d'environement
load_dotenv(override=True)

# supposons que je veux créer un gent qui a un certains nombre de tools.

@tool
def get_employee_info(name: str):
    """
    Get information about a given employee (name, salary, seniority)
    """
    print("=="*50)
    print("get_employee_info tool invoked")
    print("=="*50)
    return {"name":name,"salary":12000,"seniority":5}

@tool
def send_email(email: str, subject:str, content:str):
    """
    Send email with subject and content
    """
    print("=="*50)
    print(f"send_email toll invoked: Sending email to {email}, subject : {subject}, content :{content}")
    print("=="*50)
    return f"email successfully sent to {email}, subject : {subject}, content :{content}"

chunks = [
    "Je m'appelle Alex Bleriot Chimi Nantchouang.",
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

embedding_model = OpenAIEmbeddings()
vector_store = Chroma.from_texts(
    texts= chunks,
    collection_name="cv_information",
    embedding=embedding_model
)
#retriever c'est l'objet qui va me permettre de faire la recherche semantique
# de chercher des documents similaire dans la base de données vectorielles

retriever = vector_store.as_retriever()
retriever_tool = create_retriever_tool(
    retriever=retriever, 
    name ="cv_tool", 
    description="Search information about me"
)
# creer l'agent
llm = ChatOpenAI(model="gpt-4o", temperature=0)
agent = create_agent(
    model=llm, # son cerveau
    tools=[send_email, get_employee_info, retriever_tool], # son corps
    system_prompt="Answer to user query using provided tools"
)

#resp = agent.invoke(input={"messages":[HumanMessage("Quelle est le salaire de Alex")]})

#print(resp['messages'][-1].content)