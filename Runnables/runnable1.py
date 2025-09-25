from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-pro")

prompt1 = PromptTemplate(
    template='Generate a joke on {topic}',
    input_variables=['topic']
)

parser = StrOutputParser()

prompt2 = PromptTemplate(
    template='Explain the following joke -> {text}',
    input_variables=['text']
)

joke_gen_chain = RunnableSequence(prompt1, model, parser)
joke_explanar = RunnableSequence(prompt2, model, parser)

final_chain = RunnableSequence(joke_gen_chain, joke_explanar)

final_chain.invoke({'topic': 'developer'})

print(final_chain)

# doesn't return output becoz the 2nd prompt expects output in dictionary form , but is not getting
# that's why we need to use Parallel runnabvle becoz it returns in dict form 