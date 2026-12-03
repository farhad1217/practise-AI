from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware, after_agent
from langchain.messages import HumanMessage, AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated, NotRequired, Any, cast
from rich import print

load_dotenv()
model = "groq:openai/gpt-oss-120b"

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    msg_size: NotRequired[int]

@after_agent(state_schema=State) # pyright: ignore[reportArgumentType]
def msgSize(state:State, runtime: Runtime)->dict[str, int]:
    return {"msg_size": len(state["messages"])}

agent = create_agent(model=model, middleware=[PIIMiddleware("email", strategy="redact", apply_to_input=True), msgSize])

def chatbot(state: State):
    res =  agent.invoke( {"messages": cast(Any, state["messages"])})
    return {"messages": res["messages"], "msg_size": res["msg_size"]}

config: RunnableConfig = {"configurable": {"thread_id": "abc"}}

graphBuilder = StateGraph(State)
graphBuilder.add_node("chatbot", chatbot)
graphBuilder.add_edge(START, "chatbot")
graphBuilder.add_edge("chatbot", END)
graph = graphBuilder.compile(InMemorySaver())

print("-----Welcome my ChatBot. Type exit to Exit-----")
while True:
    prompt = input("YOU: ")
    if prompt.lower() == "exit":
        break
    res = graph.invoke({"messages": cast(Any, HumanMessage(content=prompt))}, config=config)
    print(res)