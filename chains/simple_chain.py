from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal
from langchain.schema.runnable import RunnableBranch, RunnableLambda
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-2.5-pro')

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template='Analyse the feedback given by user and write a response to the user based on the semantic of feedback either positive or negative {feedback}',
    input_variables=['feedback']
)

chain = prompt1 | model | parser

print(chain.invoke("The comb was not worth the price"))