from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-pro")

current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "Neeti_Vyas_Resume.pdf")

loader = PyPDFLoader(file_path)

docs = loader.load()

print(len(docs))

print(docs[0].page_content)
print(docs[0].metadata)
