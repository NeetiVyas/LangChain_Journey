from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-pro")

parser = JsonOutputParser()

template1 = PromptTemplate(
    template='Give me name, age, city of a fictional person {format_instructions}',
    partial_variables={'format_instructions': parser.get_format_instructions()}
)

result = template1.invoke({})

response = model.invoke(template1.format())

parsed_res = parser.parse(response.content)

print(result)
print(response)
print(parsed_res)
