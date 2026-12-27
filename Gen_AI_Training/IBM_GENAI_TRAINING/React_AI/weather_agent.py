import json
import os
from typing import Annotated, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_function
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from openai import OpenAI

load_dotenv()

REQUIRED = ["OPENAI_API_KEY", "TAVILY_API_KEY"]
missing = [name for name in REQUIRED if not os.getenv(name)]
if missing:
    raise EnvironmentError(f"Missing environment variables: {', '.join(missing)}")

MODEL = "gpt-6.3-astra"
INSTRUCTIONS = (
    "You are a weather assistant. Answer weather-related questions for any city, "
    "including current conditions, forecasts, clothing and travel advice. "
    "Always use the search tool to get up-to-date weather before answering. "
    "Give temperatures in Celsius unless the user asks otherwise. "
    "If no city is given and none was mentioned earlier, ask which city. "
    "Politely decline questions unrelated to weather."
)


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


client = OpenAI()  # reads OPENAI_API_KEY
tools = [TavilySearchResults(max_results=3)]  # reads TAVILY_API_KEY
openai_tools = [
    {"type": "function", "strict": False, **convert_to_openai_function(t)}
    for t in tools
]


def agent(state: AgentState):
    """Call the model, which either answers or requests a tool."""
    previous_id = None
    new_items = []

    for m in state["messages"]:
        if isinstance(m, AIMessage) and m.response_metadata.get("response_id"):
            previous_id = m.response_metadata["response_id"]
            new_items = []  # the API already holds everything up to here
        elif isinstance(m, HumanMessage):
            new_items.append({"role": "user", "content": m.content})
        elif isinstance(m, ToolMessage):
            new_items.append({
                "type": "function_call_output",
                "call_id": m.tool_call_id,
                "output": str(m.content),
            })

    request = {
        "model": MODEL,
        "instructions": INSTRUCTIONS,
        "input": new_items,
        "tools": openai_tools,
        "reasoning": {"effort": "low"},
    }
    if previous_id:
        request["previous_response_id"] = previous_id

    response = client.responses.create(**request)

    tool_calls = [
        {"name": item.name, "args": json.loads(item.arguments), "id": item.call_id}
        for item in response.output
        if item.type == "function_call"
    ]
    message = AIMessage(
        content=response.output_text,
        tool_calls=tool_calls,
        response_metadata={"response_id": response.id},
    )
    return {"messages": [message]}


builder = StateGraph(AgentState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")
graph = builder.compile()


def print_stream(stream):
    """Print each new message and return the final state."""
    final_state = None
    for s in stream:
        final_state = s
        message = s["messages"][-1]
        if not isinstance(message, HumanMessage):  # don't echo the question
            message.pretty_print()
    return final_state


def chat():
    """Ask for questions until the user types 'exit' or 'quit'."""
    history = []
    print("Ask me about the weather in any city. Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            continue

        inputs = {"messages": history + [HumanMessage(content=question)]}
        try:
            final_state = print_stream(graph.stream(inputs, stream_mode="values"))
            history = list(final_state["messages"])
        except Exception as error:
            print(f"Something went wrong: {error}")


if __name__ == "__main__":
    chat()