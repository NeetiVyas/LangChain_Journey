from dotenv import load_dotenv
from langchain_core.tools import tool
import requests
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

search_tool = DuckDuckGoSearchRun()

@tool
def get_weather_data(city: str) -> str:
    """
    This function fetches the current weather data for a given city
    """
    url = f'https://api.weatherstack.com/current?access_key=4d1d8ae207a8c845a52df8a67bf3623e&query={city}'

    response = requests.get(url)

    return response.json()


llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-pro")

# Pull the ReAct prompt from LangChain Hub
prompt = hub.pull("hwchase17/react")

# Step 3: Create the ReAct agent manually with the pulled prompt
agent = create_react_agent(
    llm=llm,
    prompt=prompt,
    tools=[search_tool, get_weather_data]
)

# Step 4: Wrap it with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool, get_weather_data],
    verbose=True,
    handle_parsing_errors=True
)

# Step 5: Invoke
response = agent_executor.invoke({"input": "Find the capital of Maharashtra and return return the population and weather of it's capital ."})
print("response from agent \n", response)
print('\n\n', response['output'])

