from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-pro")

prompt1 = PromptTemplate(
    template='Write a summary for the following poem - \n {poem}',
    input_variables=['poem']
)

parser = StrOutputParser()

current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "cricket.txt")

loader = TextLoader(file_path, encoding='UTF-8')

docs = loader.load()

print(type(docs))
print(len(docs))
print(docs[0].page_content)
print(docs[0].metadata)

chain = prompt1 | model | parser
print(chain.invoke({'poem': docs[0].page_content}))
