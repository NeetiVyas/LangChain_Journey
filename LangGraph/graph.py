from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from typing import Literal
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from dotenv import load_dotenv
from langfuse import observe

load_dotenv()

model_detect = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
model_coding = ChatGoogleGenerativeAI(model="gemini-2.5-pro")


class DetectCallResponse(BaseModel):
    is_question_ai: bool


class CodingAIResponse(BaseModel):
    answer: str


# State Definition
class State(TypedDict):
    user_msg: str
    ai_msg: str
    is_coding_question: bool


# Node: Detect Query

@observe
def detect_query(state: State):
    user_msg = state["user_msg"]
    system_prompt = """You are a helpfull assistant. 
    Your job is to analyse the user's query and find out whether the query is a coding 
    question or simple question.
    Return the response in specified JSON boolean only.
        {
            "is_question_ai": true
        }
    """
    chain = model_detect | PydanticOutputParser(pydantic_object=DetectCallResponse)
    result = chain.invoke([
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_msg}
    ])
    print(result)
    state['is_coding_question'] = result.is_question_ai
    return state


@observe
def route_edge(state: State) -> Literal['solve_coding_question', 'solve_simple_question']:
    return "solve_coding_question" if state['is_coding_question'] else "solve_simple_question"


@observe
def solve_coding_question(state: State):
    user_msg = state['user_msg']
    SYSTEM_PROMPT = """You are a helpful assistant that answers coding-related queries.
    Return output in a proper json format as shown below:
        {
            "answer": "your answer"
        }
    """
    chain = model_coding | PydanticOutputParser(pydantic_object=CodingAIResponse)
    result = chain.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg}
    ])
    state['ai_msg'] = result.answer
    return state


@observe
def solve_simple_question(state: State):
    user_msg = state['user_msg']
    SYSTEM_PROMPT = """You are a friendly chatbot who can handle general chit-chat and questions.
    Return output in a proper json format as shown below:
        {
            "answer": "your answer"
        }
    """
    chain = model_detect | PydanticOutputParser(pydantic_object=CodingAIResponse)
    result = chain.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg}
    ])

    state['ai_msg'] = result.answer
    return state


graph_builder = StateGraph(State)
graph_builder.add_node("detect_query", detect_query)
graph_builder.add_node("solve_coding_question", solve_coding_question)
graph_builder.add_node("solve_simple_question", solve_simple_question)
graph_builder.add_node("route_edge", route_edge)

graph_builder.add_edge(START, "detect_query")
graph_builder.add_conditional_edges("detect_query", route_edge)
graph_builder.add_edge("solve_coding_question", END)
graph_builder.add_edge("solve_simple_question", END)

graph = graph_builder.compile()


@observe
def call_graph():
    user_msg = input(">> ")
    state = {
        'user_msg': user_msg,
        'ai_msg': "",
        'is_coding_question': False
    }
    result = graph.invoke(state)
    print("Final Result:\n", result['ai_msg'])


call_graph()



