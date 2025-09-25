from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.output_parsers import StructuredOutputParser, ResponseSchema

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-pro")

schema = [
    ResponseSchema(name='fact1', description='Fact 1 about the topic'),
    ResponseSchema(name='fact2', description='Fact 2 about the topic'),
    ResponseSchema(name='fact3', description='Fact 3 about the topic')
]

parser = StructuredOutputParser.from_response_schemas(schema)

template1 = PromptTemplate(
    template='Give me 3 facts about {topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

topic = input("enter a topic")

result = template1.invoke({'topic': topic})

response = model.invoke(template1.format(topic=topic))
parsed = parser.parse(response.content)

print(result)
print("\n")
print(response)
print("\n")
print(parsed)


