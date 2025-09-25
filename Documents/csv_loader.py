from langchain_community.document_loaders import CSVLoader
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-pro")

current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "Social_Network_Ads.csv")

loader = CSVLoader(file_path=file_path)

docs = loader.load()

print(len(docs))
print(docs[1])
