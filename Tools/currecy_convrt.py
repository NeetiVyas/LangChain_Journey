from langchain_core.tools import tool, InjectedToolArg
from typing import Annotated
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import requests
import json
from langchain_core.messages import HumanMessage

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro")


@tool
def get_conversion_factor(base_currency: str, target_currency: str) -> float:
    """
        this function fetches the currency conversion factor between 
        a given base currency and a target base currency
    """
    url = f'https://v6.exchangerate-api.com/v6/c754eab14ffab33112e380ca/pair/{base_currency}/{target_currency}'
    response = requests.get(url)
    return response.json()


@tool
def convert(base_currency_value: int, conversion_rate: Annotated[float, InjectedToolArg]) -> float:
    """
        given a currency conversion rate this function calculates
        the target currency value from a given base currency
    """

    return base_currency_value*conversion_rate


print(convert.args)
print("\n\n")

result = get_conversion_factor.invoke({'base_currency': 'USD', 'target_currency': 'INR'})

print(result)
print('\n\n')

print(convert.invoke({'base_currency_value': 8, 'conversion_rate': result['conversion_rate']}))
print('\n\n')

llm_with_tools = llm.bind_tools([get_conversion_factor, convert])

messages = [HumanMessage("What is the conversion factor between INR and USD, and based on that can you convert 10 inr to usd")]

ai_message = llm_with_tools.invoke(messages)

messages.append(ai_message)

print(ai_message.tool_calls)
print('\n\n')

for tool_call in ai_message.tool_calls:
    # execute the 1st tool and get the value of conversion rate
    if tool_call['name'] == 'get_conversion_factor':
        tool_message1 = get_conversion_factor.invoke(tool_call)
        print(tool_message1)
    # fetch this conversion rate
    conversion_rate = json.loads(tool_message1.content)['conversion_rate']
    # append this tool message to messages list
    messages.append(tool_message1)
    # execute the 2nd tool using the conversion rate from tool 1
    if tool_call['name'] == 'convert':
        # fetch the current arg
        tool_call['args']['conversion_rate'] = conversion_rate
        tool_message2 = convert.invoke(tool_call)
        messages.append(tool_message2)

print('\n')
print(messages)







