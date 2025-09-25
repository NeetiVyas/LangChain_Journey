from main import create_chat_graph
from dotenv import load_dotenv
import json
from langgraph.types import Command
from langgraph.checkpoint.mongodb import MongoDBSaver

load_dotenv()

MONGODB_URI = "mongodb://localhost:27017"
config = {"configurable": {"thread_id": "9"}}

def init():
    with MongoDBSaver.from_conn_string(MONGODB_URI, db_name="admin", collection_name="langgraph_checkpoints") as checkpointer:
        graph_with_mongo = create_chat_graph(checkpointer=checkpointer)
        state = graph_with_mongo.get_state(config=config)
        #print(state)
        # print(state.values)
        last_message = state.values['messages'][-1]
        print(last_message)
        tool_calls = last_message.tool_calls
        user_query = None

        for call in tool_calls:
            if call.get("name") == "human_assistance_tool":
                args = call.get("args", "{}")
                try:
                    user_query = args.get("query")
                except Exception:
                    print("Failed to decode function arguments.")

        
        print("User is trying to ask: ", user_query)
        ans = input("Resolution > ")

        # LLM Call to mimic human
        resume_command = Command(resume={"data": ans})

        for event in graph_with_mongo.stream(resume_command, config, stream_mode="values"):
            if "messages" in event:
                event["messages"][-1].pretty_print()

        
init()
