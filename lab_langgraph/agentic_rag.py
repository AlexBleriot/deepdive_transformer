from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from dotenv.ipython import load_dotenv
#from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain.tools import tool
from langchain.messages import HumanMessage


# charger les variables d'environement
load_dotenv(override=True)

# supposons que je veux créer un gent qui a un certains nombre de tools.

@tool
def get_employee_info(name: str):
    """
    Get information about a given employee (name, salary, seniority)
    """
    print("get_employee_info tool invoked")
    return {"name":name,"salary":12000,"seniority":5}

@tool
def send_email(email: str, subject:str, content:str):
    """
    Send email with subject and content
    """
    print(f"Sending email to {email}, subject : {subject}, content :{content}")
    return f"email successfully sent to {email}, subject : {subject}, content :{content}"

# creer l'agent
llm = ChatOpenAI(model="gpt-4o", temperature=0)
agent = create_agent(
    model=llm, # son cerveau
    tools=[send_email, get_employee_info], # son corps
    system_prompt="Answer to user query using provided tools"
)

#resp = agent.invoke(input={"messages":[HumanMessage("Quelle est le salaire de Alex")]})

#print(resp['messages'][-1].content)