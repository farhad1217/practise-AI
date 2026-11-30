from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from rich import print


load_dotenv()

model = "google_genai:gemini-3.1-flash-lite"

class State(TypedDict):
    user_message: HumanMessage 
    bot_message: AIMessage

def llmCall(state: State):
    agent = init_chat_model(model=model)
    response = agent.invoke([state["user_message"]])
    return {"bot_message": response}

graphBuilder = StateGraph(State)

graphBuilder.add_node("llmCall", llmCall)

graphBuilder.add_edge(START, "llmCall")
graphBuilder.add_edge("llmCall", END)

graph = graphBuilder.compile()

msg = input("YOU: ")
result = graph.invoke({"user_message": HumanMessage(content=msg)})

print(result)