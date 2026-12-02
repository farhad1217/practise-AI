from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, AnyMessage
from langchain_core.runnables import RunnableConfig
from langchain.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated, Any, cast
from rich import print

load_dotenv()
model = "google_genai:gemini-3.1-flash-lite"

@tool
def addition(a:int|float, b:int|float)->int|float:
    "get two integer or float a and b and return their addition"
    return a+b

@tool
def subtraction(a:int|float, b:int|float)->int|float:
    "get two integer or float a and b and return their subtraction"
    return a-b

@tool
def multiplication(a:int|float, b:int|float)->int|float:
    "get two integer or float a and b and return their multiplication"
    return a*b

@tool
def divition(a:int|float, b:int|float)->int|float:
    "get two integer or float a and b and return their divition"
    return a/b

tools = [addition, subtraction, multiplication, divition]
agent = create_agent(model=model, tools=tools)

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def chatbot(state: State):
    res = agent.invoke(cast(Any, {"messages": state["messages"]}))
    return {"messages": res["messages"][len(state["messages"]):]}

graphBuilder = StateGraph(State)
graphBuilder.add_node("chatbot", chatbot)
graphBuilder.add_edge(START, "chatbot")
graphBuilder.add_edge("chatbot", END)
graph = graphBuilder.compile(checkpointer=MemorySaver())
config:RunnableConfig = {"configurable": {"thread_id": "1"}}

print("-----Welcome my ChatBot. Type exit to Exit-----")
while True:
    prompt = input("YOU: ")
    if prompt.lower() == "exit":
        break
    res = graph.invoke(cast(Any, {"messages": HumanMessage(content=prompt)}), config=config)
    print(res)