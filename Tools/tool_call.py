from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
import os
from dotenv import load_dotenv

load_dotenv()

@tool
def multiply(a: int, b: int) -> int:
    """Given 2 numbers a and b this tool returns their product"""
    return a * b


# tool binding
llm = ChatOpenAI()
llm.invoke("hii")

llm_with_tools = llm.bind_tools([multiply])

llm_with_tools.invoke("How r you ?")

query = HumanMessage('Can you multiply 3 with 1000 ?')
messages = [query]

result = (llm_with_tools.invoke(messages))
print(result)
messages.append(messages)

tool_result = multiply.invoke(result.tool_calls[0])
print(tool_result)

messages.append(tool_result)
print(messages)

