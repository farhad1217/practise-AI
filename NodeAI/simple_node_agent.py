from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, NotRequired
from rich import print

load_dotenv()
model = "google_genai:gemini-3.1-flash-lite"
agent = create_agent(model=model)

class State(TypedDict):
    user_message: HumanMessage
    bot_message: NotRequired[AIMessage]

def chatbot(state: State)->dict:
    res = agent.invoke({"messages": [state["user_message"]]})
    return {"bot_message": res["messages"][-1]}

graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)
graph = graph_builder.compile()

print("-----Welcome my ChatBot. Type exit to Exit-----")
while True:
    msg = input("YOU: ")
    if msg.lower() == "exit":
        break
    res = graph.invoke({"user_message": HumanMessage(content=msg)})
    print(res)

