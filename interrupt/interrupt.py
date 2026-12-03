from typing import TypedDict
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt

class State(TypedDict):
    amount: int
    status: str

def approval(state: State):
    answer = interrupt(["approve", "reason"])
    return {"status": "done " + answer["reason"] if answer["approve"].lower() == "yes" else "none " + answer["reason"]}

builder = StateGraph(State)
builder.add_node("approval", approval)
builder.add_edge(START, "approval")
builder.add_edge("approval", END)
graph = builder.compile(checkpointer=InMemorySaver())

config: RunnableConfig = {"configurable": {"thread_id": "1"}}
res = graph.invoke({"amount": 500, "status": ""}, config=config)

abc = {"approve": "no", "reason": ""}
for value in res["__interrupt__"][0].value:
    ans = input(f"{value}: ")
    abc[value] = ans
res = graph.invoke(Command(resume=abc), config=config)
print(res["status"])
