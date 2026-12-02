from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict, Annotated, Any, cast
from rich import print

load_dotenv()
model = "google_genai:gemini-3.1-flash-lite"
agent =  create_agent(model=model)

class State(TypedDict):
    user_message: Annotated[list[HumanMessage], add_messages]
    bot_message: Annotated[list[AIMessage], add_messages]

def chatbot(state: State):
    res = agent.invoke(cast(Any, {"messages": state["user_message"]}))
    return {"bot_message": [res["messages"][-1]]}

graphBuilder = StateGraph(State)
graphBuilder.add_node("chatbot", chatbot)
graphBuilder.add_edge(START, "chatbot")
graphBuilder.add_edge("chatbot", END)
graph = graphBuilder.compile(checkpointer=InMemorySaver())
config: RunnableConfig = {"configurable": {"thread_id": "1"}}

print("-----Welcome my ChatBot. Type exit to Exit-----")
while True:
    prompt = input("YOU: ")
    if prompt.lower() == "exit":
        break
    initial: State = {
        "user_message": [HumanMessage(content=prompt)],
        "bot_message": [],
    }
    res = graph.invoke(initial, config=config)
    print(res)

