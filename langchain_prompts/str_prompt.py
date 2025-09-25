from langchain_core.prompts import PromptTemplate
from langchain_google_genai import GoogleGenerativeAI
# from decouple import config
from dotenv import load_dotenv

load_dotenv()

prompt_template = PromptTemplate.from_template(
    template='Give me info about {topic}'
)
print(prompt_template.format(topic='Huggingface'))
