from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

prompt_template = ChatPromptTemplate([
    ("system" "you are ahelpful assistant"),
    MessagesPlaceholder("msgs")
])

messages = [
    HumanMessage(content="Hii"),
    HumanMessage(content="Give me intro of chatGPT")
]
prompt = prompt_template.invoke({'msgs': messages})
llm = GoogleGenerativeAI(model='gemini-2.5-pro')

resullt = llm.invoke(prompt)

print(resullt)

