from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv
import json
from final_ai import answer__ai
from parallel_query_loader import retrieve
from langchain.schema import SystemMessage, HumanMessage

load_dotenv()

model = GoogleGenerativeAI(model="gemini-2.5-pro")

system_prompt = """ You are a helpful assistant expert in resolving user query by 
breaking it down into more relatable question to answer more efficientlt .
You break the user query into 3 different questions and then return a single 
combined response to user.

Example: "What is LangChain?"
you break this question in 3 different questions:
- What is meaning of LangChain?
- Why it is used ?
- How LangChain evolved ? Why was there a need felt for it ?

you give response in array format like this :
[
    - What is meaning of LangChain?
    - Why it is used ?
    - How LangChain evolved ? Why was there a need felt for it ?
]
"""

query = input("> ")
messages = [
    SystemMessage(content=system_prompt),
    HumanMessage(content=query)
]

questions = model.invoke(messages)
print(questions)
cleaned = questions.strip().removeprefix("```json").removesuffix("```").strip()
print(cleaned)

try:
    questions_list = json.loads(cleaned)
except json.JSONDecodeError:
    raise ValueError(f"Could not parse JSON from model: {cleaned!r}")

array = []
for i in questions_list:
    answer = retrieve(i)
    print("one query resolved")
    array.append(answer)

print("calling answer")
output = answer__ai(query, json.dumps(array))
print("\n---------------------------")
print("Answer: ")
print(output)
