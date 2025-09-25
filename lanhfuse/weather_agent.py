from dotenv import load_dotenv
from langfuse import observe
import json 
import os
import requests
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
client = ChatGoogleGenerativeAI(model="models/gemini-2.5-pro")

@observe
def run_command(command):
    result = os.system(command=command)
    return result

@observe
def get_weather(city: str):
    print("Tool called get_weather ", city)
    url=f"https://wttr.in/{city}?format=%C+%t"
    response = requests.get(url)

    if response.status_code == 200:
        return f"The weather in {city} is {response.text}"
    return "Something went wrong"


@observe
def add(x,y):
    print("🔨 Tool Called: add", x, y)
    return x+y


available_tools = {
    "get_weather": {
        'fn': get_weather,
        "description": "Takes a city name as an input and returns the current weather for the city"
    },
    "run_command": {
        'fn': run_command,
        'description': 'Takes a command as input to execute on system and returns output'
    }
}

system_prompt = f"""
    You are a helpful AI Assistant who is specialized in resolving user queries.
    You work on start, plan, action, observe mode.
    For the given user query and available tools, plan the step-by-step execution. 
    Based on the planning,select the relevant tool from the available tools. 
    Based on the tool selection, you perform an action to call the tool.
    Wait for the observation and based on the observation from the tool call,
    resolve the user query.

    Rules:
    - Follow the Output JSON Format.
    - Always perform one step at a time and wait for next input.
    - Carefully analyze the user query.

   

    Available Tools:
    {available_tools}

    Example:
    User Query: What is the weather of new york?
    Output: {{ "step": "plan", "content": "The user is interested in weather data of new york" }}
    Output: {{ "step": "plan", "content": "From the available tools I should call get_weather" }}
    Output: {{ "step": "action", "function": "get_weather", "input": "new york" }}
    Output: {{ "step": "observe", "output": "12 Degree Cel" }}
    Output: {{ "step": "output", "content": "The weather for new york seems to be 12 degrees." }}
"""

messages = [{'role': 'system', 'content': system_prompt}]

while True:
    user_query = input(">>  ")
    messages.append({'role': 'user', 'content': user_query})

    while True:
        response = client.invoke(messages)
        print(response)  #return a string 'content' + metadata
        print('\n\n')  
        raw_string = response.content    # string obj(only content is selected)
        print(raw_string)
        print('\n\n')
        print(type(raw_string))
        cleaned = raw_string.strip().removeprefix("```json").removesuffix("```").strip()
        print(cleaned)
        # print(type(cleaned))
        parsed_output = json.loads(cleaned)
        print(parsed_output)
        print(type(parsed_output))
        messages.append({'role': 'assistant', 'content': json.dumps(parsed_output)})

        if parsed_output.get('step')=='plan':
            print(f"🧠: {parsed_output.get('content')}")
            continue

        if parsed_output.get('step')=='action':
            tool_name = parsed_output.get('function')
            tool_input = parsed_output.get('input')

            if available_tools.get(tool_name):
                output = available_tools[tool_name]['fn'](tool_input)
                messages.append({'role': 'assistant', 'content': json.dumps({'step': 'observe', 'output': output})})

        if parsed_output.get('step')=='output':
            print(f"🤖: {parsed_output.get('content')}")
            break


