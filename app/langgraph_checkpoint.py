from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver


# 1. Define state
class CareerState(TypedDict):
    candidate_name: str
    completed_topics: list[str]


# 2. Define a node
def complete_python(state: CareerState):

    return {
        "completed_topics": state["completed_topics"] + ["Python"]
    }


# 3. Build the graph
builder = StateGraph(CareerState)

builder.add_node("complete_python", complete_python)

builder.add_edge(START, "complete_python")
builder.add_edge("complete_python", END)


# 4. Create an in-memory checkpointer
checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)


# 5. Identify this candidate's thread
config = {
    "configurable": {
        "thread_id": "candidate_001"
    }
}


# 6. Execute the graph
result = graph.invoke(
    {
        "candidate_name": "Candidate A",
        "completed_topics": []
    },
    config=config
)

print("First execution:", result)


# 7. Read the saved state
saved_state = graph.get_state(config)

print("\nSaved state:", saved_state.values)