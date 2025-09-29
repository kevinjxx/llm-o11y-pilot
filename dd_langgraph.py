# app.py
from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

# Datadog LLM Observability
from ddtrace.llmobs.decorators import agent, task, tool, retrieval, llm
from ddtrace.llmobs import LLMObs


# ----- LangGraph state -----
class State(TypedDict):
    messages: List


LLMObs.enable(
    ml_app="inbound",
    api_key="a79581d4f2879d2cc360bc674ffdc35b",
    site="ap1.datadoghq.com",
    service="inbound_langgraph",
    env="dev",
    agentless_enabled=True,
)

llm_client = ChatOpenAI(
    model="gpt-4o-mini"
)  # auto-traced by Datadog when launched via ddtrace-run


# ----- Graph nodes -----
@task(name="route")
def route(state: State) -> dict:
    # ... your routing logic
    LLMObs.annotate(metadata={"node": "route"})  # attaches to this task span
    return {}


@retrieval(name="search_docs")
def search_docs(state: State) -> dict:
    # do your vectorstore similarity search / DB query
    docs = [{"id": "d1", "text": "snippet...", "score": 0.91}]
    # Structured I/O on the active span
    LLMObs.annotate(
        input_data=state["messages"][-1].content,
        output_data=docs,
        tags={"graph_node": "search_docs"},
    )
    return {"context": docs}


@llm(name="draft", model_name="gpt-4o-mini", model_provider="openai")
def call_model(state: State) -> dict:
    resp = llm_client.invoke(state["messages"])
    # Optional: attach extra context (auto capture already includes inputs/outputs)
    LLMObs.annotate(metadata={"route": "default"})
    return {"messages": [AIMessage(content=resp.content)]}


@tool(name="send_email")
def send_email(state: State) -> dict:
    # simulate a tool call
    LLMObs.annotate(tags={"tool": "email"})
    return {}


# ----- Build graph -----
graph = StateGraph(State)
graph.add_node("route", route)
graph.add_node("search_docs", search_docs)
graph.add_node("call_model", call_model)
graph.add_node("send_email", send_email)

graph.add_edge(START, "route")
graph.add_edge("route", "search_docs")
graph.add_edge("search_docs", "call_model")
graph.add_edge("call_model", "send_email")
graph.add_edge("send_email", END)

app = graph.compile()


# Wrap each invocation in an 'agent' span so the LLM Obs UI shows the full graph run.
@agent(name="support_graph")
def run_graph(initial_state: State):
    return app.invoke(initial_state)


if __name__ == "__main__":
    run_graph({"messages": [HumanMessage(content="How do I return a keyboard?")]})
