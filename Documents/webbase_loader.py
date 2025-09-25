from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-pro")

prompt1 = PromptTemplate(
    template='Answer the following questions {question} from the following text {text}',
    input_variables=['question', 'text']
)

parser = StrOutputParser()

current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "cricket.txt")

url = 'https://www.flipkart.com/apple-macbook-air-m2-16-gb-256-gb-ssd-macos-sequoia-mc7x4hn-a/p/itmdc5308fa78421'

loader = WebBaseLoader(url)

docs = loader.load()

chain = prompt1 | model | parser

result = chain.invoke({'question':'What is the prodcut that we are talking about?', 'text':docs[0].page_content})
print(result)
