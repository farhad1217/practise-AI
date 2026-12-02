from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AnyMessage
from langchain.tools import tool
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode, tools_condition
from typing import TypedDict, Annotated, Literal
from rich import print

load_dotenv()
model = "groq:openai/gpt-oss-120b"
llm = init_chat_model(model=model)

class Decission(BaseModel):
    decission: Literal["ctf", "ftc", "None"] = Field(description="if you are asked any question about celcius to farenhiet return ctf or farenhiet to celcius return ftc or for other question return None")

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    decission: str

@tool
def ftc(f:float)->float:
    "conver farenheit to celcius"
    return (f - 32) * 5 / 9

@tool
def ctf(c:float)->float:
    "conver celcius to farenheit"
    return (c * 9 / 5) + 32

def decission_chat(state: State):
    res = llm.with_structured_output(schema=Decission, method="json_schema").invoke(state["messages"])
    assert isinstance(res, Decission)
    return {"decission": res.decission}

def conversion(state:State):
    model_with_tools = llm.bind_tools(tools=[ftc, ctf])
    res = model_with_tools.invoke(state["messages"])
    return {"messages": res}

def ordinary(state: State):
    res = llm.invoke(state["messages"])
    return {"messages": res}

def routByDecession(state:State):
    if state["decission"] in ("ctf", "ftc"):
        return "conversion"
    return "ordinary"

graphBuilder = StateGraph(State)
graphBuilder.add_node("decission_chat", decission_chat)
graphBuilder.add_node("ordinary", ordinary)
graphBuilder.add_node("conversion", conversion)
graphBuilder.add_node("tools", ToolNode([ftc, ctf]))
graphBuilder.add_edge(START, "decission_chat")
graphBuilder.add_conditional_edges(
    "decission_chat",
    routByDecession,
    {
        "ordinary": "ordinary",
        "conversion": "conversion"
    }
)
graphBuilder.add_edge("ordinary", END)
graphBuilder.add_conditional_edges("conversion", tools_condition)
graphBuilder.add_edge("tools", "conversion")
graph = graphBuilder.compile(checkpointer=InMemorySaver())

config: RunnableConfig = {"configurable": {"thread_id": "abc"}}

print("-----Welcome my ChatBot. Type exit to Exit-----")
while True:
    prompt = input("YOU: ")
    if prompt.lower() == "exit":
        break
    inp:State = {"messages": [HumanMessage(content=prompt)], "decission": ""}
    res = graph.invoke(inp, config=config)
    print(res)