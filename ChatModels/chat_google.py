from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI("gemini-2.5-pro")
result = model.invoke('What is langchain ?')
print(result.content)