from typing import Annotated
import os
from langchain.schema import SystemMessage
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langgraph.types import interrupt
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

# ---------- TOOL DEFINITION ----------
@tool
def run_command(cmd: str):
    """
    Takes a command line prompt and executes it on the user's machine and 
    returns the output of the command.
    Example: run_command(cmd="ls") where ls is the command to list the files.
    """
    result = os.system(cmd)
    return result


tools = [run_command]

# ---------- LLM SETUP ----------
llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-pro")  # Make sure your model name is correct
llm_with_tools = llm.bind_tools(tools=tools)

# ---------- STATE DEFINITION ----------
class State(TypedDict):
    messages: Annotated[list, add_messages]

# ---------- CHATBOT NODE ----------
def chatbot(state: State):
    system_prompt = SystemMessage(content="""
    You are a highly capable AI assistant, skilled at understanding and solving user queries efficiently.

    Your goal is to analyze each user request and determine whether it requires:
    1. A direct response (such as code, explanation, or information), or
    2. Execution of a tool (e.g., to run commands, create files, or build a project).

    If the task does not belong to coding , provide only the necessary output.
    If it's a coding problem, use tool to create folder and files on system, and implement the code in a proper directory.

    Examples:

    Example 1:
    User: Write a program to implement binary search.
    Response: Provide the complete binary search code, clearly formatted and explained if needed.

    Example 2:
    User: Create a to-do list project using React for frontend and Next.js for backend.
    Response: Call the {run_command} tool, create a dedicated project folder, and generate all required files and code to complete the full-stack to-do list project.

    Always focus on solving the user's query accurately, with the minimum required steps.

    After completing the task return a one line summary
    """)

    message = llm_with_tools.invoke([system_prompt]+state["messages"])
    assert len(message.tool_calls) <= 1
    return {"messages": [message]}

# ---------- GRAPH CREATOR FUNCTION ----------
def create_chat_graph(checkpointer=None):
    graph_builder = StateGraph(State)

    tool_node = ToolNode(tools=tools)

    graph_builder.add_node("chatbot", chatbot)
    graph_builder.add_node("tools", tool_node)

    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_conditional_edges("chatbot", tools_condition)
    graph_builder.add_edge("tools", "chatbot")
    graph_builder.add_edge("chatbot", END)

    return graph_builder.compile(checkpointer=checkpointer)
