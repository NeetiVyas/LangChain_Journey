# from typing import Annotated
# from typing_extensions import TypedDict
# from langgraph.graph.message import add_messages
# from langgraph.graph import StateGraph, START, END
# from langgraph.prebuilt import ToolNode, tools_condition
# from langchain_core.tools import tool
# from langgraph.types import interrupt
# from langchain_google_genai import ChatGoogleGenerativeAI
# from dotenv import load_dotenv

# load_dotenv()


# @tool
# def human_assistance_tool(query: str):
#     """Request assistance from a human"""
#     human_response = interrupt({"query": query})
#     return human_response['data']


# tools = [human_assistance_tool]

# llm = ChatGoogleGenerativeAI(model="model/gemini-2.5-pro")
# llm_with_tools = llm.bind_tools(tools=tools)


# class State(TypedDict):
#     messages = Annotated[list, add_messages]


# # chatbot node
# def chatbot(state: State):
#     print("states",state)
#     message = llm_with_tools.invoke(state['messages'])
#     assert len(message.tool_calls) <= 1
#     return {'messages': [message]}
#     # LangGraph expects each node to return a dictionary where keys match the fields in the State

# tool_node = ToolNode(tools=tools)
# print("stduygdhjb",State.messages)
# graph_builder = StateGraph(State)
# graph_builder.add_node("chatbot", chatbot)
# graph_builder.add_node("tools", tool_node)

# graph_builder.add_edge(START, "chatbot")
# graph_builder.add_conditional_edges("chatbot", tools_condition)
# graph_builder.add_edge("tools", "chatbot")
# graph_builder.add_edge("chatbot", END)

# graph = graph_builder.compile()


# # Reusable function to add checkpointing
# def create_chat_graph(checkpointer=None):
#     print(checkpointer)
#     return graph_builder.compile(checkpointer=checkpointer)


from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langgraph.types import interrupt
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

# ---------- TOOL DEFINITION ----------
@tool
def human_assistance_tool(query: str):
    """Request assistance from a human"""
    human_response = interrupt({"query": query})
    return human_response["data"]

tools = [human_assistance_tool]

# ---------- LLM SETUP ----------
llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-pro")  # Make sure your model name is correct
llm_with_tools = llm.bind_tools(tools=tools)

# ---------- STATE DEFINITION ----------
class State(TypedDict):
    messages: Annotated[list, add_messages]

# ---------- CHATBOT NODE ----------
def chatbot(state: State):
    print("states", state['messages'])
    message = llm_with_tools.invoke(state["messages"])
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
