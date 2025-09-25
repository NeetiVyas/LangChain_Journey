from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro")


def answer__ai(query: str, assistant: str) -> str:
    system_prompt = """You are a helpful AI Assistant who is specialized 
    in resolving user queries.
     Note:
    - Answer should be detailed.
    - You receive a question and give an answer based on the assistant content.
    - Mention the page number from where you picked the information.
    - If you add something from your own knowledge, clearly mention where and what you added.
    """
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=query),
        AIMessage(content=assistant)
    ]
    print("request sent")
    response = llm.invoke(messages)
    return response.content

