# LangGraph: Building Stateful AI Workflows

## What is LangGraph?

LangGraph is a library for building stateful, multi-actor applications with LLMs, built on top of LangChain. It extends the LangChain Expression Language (LCEL) with the ability to coordinate multiple chains (or actors) across multiple steps in a cyclic or acyclic manner. LangGraph is inspired by Pregel and Apache Beam.

The key difference between LangGraph and basic LangChain chains is that LangGraph allows for **cycles** — the ability to loop back and repeat steps based on conditions, which is essential for agent-like behaviors where an LLM decides what to do next.

## Core Concepts

### StateGraph

The StateGraph is the primary abstraction in LangGraph. It defines:

1. **State Schema**: A TypedDict or Pydantic model that defines the shape of the data flowing through the graph
2. **Nodes**: Python functions that receive the current state and return state updates
3. **Edges**: Connections between nodes that define the flow of execution
4. **Conditional Edges**: Dynamic routing based on the current state

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class MyState(TypedDict):
    question: str
    answer: str
    
graph = StateGraph(MyState)
```

### Nodes

Nodes are Python functions that take the current state as input and return a dictionary of state updates. The returned dictionary is merged into the current state. Nodes can:

- Call LLMs to generate text
- Query databases or APIs
- Process and transform data
- Make decisions based on the current state

```python
def my_node(state: MyState) -> dict:
    # Process the state
    result = some_computation(state["question"])
    return {"answer": result}  # Merged into state

graph.add_node("my_node", my_node)
```

### Edges

Edges define the connections between nodes. LangGraph supports three types of edges:

1. **Normal Edges**: Always route to the same next node
2. **Conditional Edges**: Route to different nodes based on state
3. **Entry/Exit Edges**: Define where the graph starts and ends

```python
# Normal edge
graph.add_edge("node_a", "node_b")

# Conditional edge
def router(state):
    if state["should_continue"]:
        return "continue_node"
    return "end_node"

graph.add_conditional_edges("decision_node", router, {
    "continue_node": "continue_node",
    "end_node": END
})
```

### State Management

State in LangGraph is immutable between node executions. Each node receives a snapshot of the current state and returns updates. The state is managed using **reducers** which define how updates are merged:

- **Default reducer**: Replaces the value (last write wins)
- **Add reducer**: Appends to a list (useful for accumulating messages)
- **Custom reducers**: Any function that combines old and new values

```python
from typing import Annotated
from operator import add

class State(TypedDict):
    messages: Annotated[list, add]  # Uses add reducer — appends new messages
    count: int  # Uses default reducer — replaces value
```

## Building a RAG Pipeline with LangGraph

LangGraph is particularly powerful for building Retrieval-Augmented Generation (RAG) pipelines that go beyond simple retrieve-and-generate patterns.

### Corrective RAG (CRAG)

Corrective RAG adds a self-correction mechanism to the standard RAG pipeline. After retrieving documents, it grades their relevance and takes corrective action if the documents are not relevant:

1. **Retrieve**: Search the vector store for relevant documents
2. **Grade**: Use an LLM to judge whether each document is relevant
3. **Decide**: If relevant documents found → generate answer; if not → rewrite query and retry or fall back to web search
4. **Generate**: Produce the final answer using relevant context

This pattern is implemented using conditional edges that route based on the grading outcome.

### Adaptive RAG

Adaptive RAG builds on CRAG by adding query analysis to determine the best retrieval strategy:

1. **Analyze Query**: Classify the query type and determine the best approach
2. **Route**: Based on query analysis, route to different retrieval strategies
3. **Retrieve**: Execute the chosen retrieval strategy
4. **Grade**: Evaluate document relevance
5. **Generate or Retry**: Produce answer or take corrective action

### Self-RAG

Self-RAG adds reflection to the generation step. After generating an answer, the system checks whether the answer is actually supported by the retrieved documents (hallucination detection):

1. **Retrieve and Grade**: Standard CRAG steps
2. **Generate**: Produce an answer
3. **Check Hallucination**: Verify every claim is supported by context
4. **Accept or Regenerate**: If grounded → return answer; if not → regenerate

## LangGraph Patterns

### Retry with Backoff

When a step fails, you can retry with a counter to prevent infinite loops:

```python
class State(TypedDict):
    retry_count: int
    max_retries: int

def should_retry(state):
    if state["retry_count"] < state["max_retries"]:
        return "retry"
    return "fallback"
```

### Human-in-the-Loop

LangGraph supports human intervention at any point in the graph:

```python
from langgraph.checkpoint import MemorySaver

graph = graph.compile(checkpointer=MemorySaver(), interrupt_before=["sensitive_action"])
```

### Subgraphs

Complex workflows can be broken into subgraphs for modularity:

```python
subgraph = StateGraph(SubState)
# ... define subgraph ...
compiled_sub = subgraph.compile()

main_graph.add_node("sub_workflow", compiled_sub)
```

## Debugging and Visualization

LangGraph provides tools for debugging and visualizing workflows:

- **Graph Visualization**: `graph.get_graph().draw_mermaid()` generates a Mermaid diagram
- **Step-by-Step Execution**: Stream events to see each node's input and output
- **LangSmith Integration**: Full tracing and debugging in the LangSmith dashboard

## Common Pitfalls

1. **Infinite Loops**: Always include retry limits or termination conditions in cycles
2. **State Bloat**: Keep state minimal; don't store large objects that aren't needed downstream
3. **Missing Error Handling**: Nodes should handle exceptions gracefully, not crash the graph
4. **Ignoring Reducers**: Using the wrong reducer (or no reducer) for list-type state can lead to data loss
