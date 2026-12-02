from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, AnyMessage
from langchain_core.runnables import RunnableConfig
from langchain.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import tools_condition, ToolNode
from typing import TypedDict, Annotated, Any, cast
from rich import print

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

load_dotenv()
model = "groq:openai/gpt-oss-120b"
tools = [addition, subtraction, multiplication, divition]
model_with_tools = init_chat_model(model=model).bind_tools(tools=tools)

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def chatbot(state: State):
    res = model_with_tools.invoke(state["messages"])
    return {"messages": res}

graphBuilder = StateGraph(State)
graphBuilder.add_node("chatbot", chatbot)
graphBuilder.add_node("tools", ToolNode(tools=tools))
graphBuilder.add_edge(START, "chatbot")
graphBuilder.add_conditional_edges("chatbot", tools_condition)
graphBuilder.add_edge("tools", "chatbot")
graphBuilder.add_edge("chatbot", END)
graph = graphBuilder.compile(checkpointer=InMemorySaver())
config: RunnableConfig = {"configurable": {"thread_id": "1"}}

print("-----Welcome my ChatBot. Type exit to Exit-----")
while True:
    prompt = input("YOU: ")
    if prompt.lower() == "exit":
        break
    res = graph.invoke({"messages": cast(Any, HumanMessage(content=prompt))}, config=config)
    print(res)