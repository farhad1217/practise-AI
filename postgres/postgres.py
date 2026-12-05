from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.postgres import PostgresSaver
from typing import TypedDict, Annotated
from rich import print

load_dotenv()
model = "google_genai:gemini-3.1-flash-lite"
llm = init_chat_model(model=model)
config:RunnableConfig = {"configurable": {"thread_id": "abc"}}
DB_URI = "postgresql://postgres:postgres@localhost:5432/postgres"

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def chatbot(state: State):
    res = llm.invoke(state["messages"])
    return {"messages": [res]}

graphBuilder = StateGraph(State)
graphBuilder.add_node("chatbot", chatbot)
graphBuilder.add_edge(START, "chatbot")
graphBuilder.add_edge("chatbot", END)

with PostgresSaver.from_conn_string(DB_URI) as memory:
    memory.setup()
    graph = graphBuilder.compile(checkpointer=memory)
    print("-----Welcome my ChatBot. Type exit to Exit-----")
    while True:
        prompt = input("YOU: ")
        if prompt.lower() == "exit":
            break
        res = graph.invoke({"messages": [HumanMessage(content=prompt)]}, config=config)
        print(res)