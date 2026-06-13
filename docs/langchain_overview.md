# LangChain: A Comprehensive Overview

## What is LangChain?

LangChain is a framework designed to simplify the development of applications powered by large language models (LLMs). It provides a standard interface for chains, integrations with various tools, and end-to-end chains for common applications. LangChain was created by Harrison Chase and first released as an open-source project in October 2022.

The core idea behind LangChain is to "chain" together different components to create more advanced use cases around LLMs. These components include prompt templates, LLMs, agents, and memory systems.

## Core Concepts

### Chains

Chains are the fundamental building blocks of LangChain applications. A chain is a sequence of calls — whether to an LLM, a tool, or a data preprocessing step. LangChain provides a standard interface for chains, making it easy to create sequences of calls.

The simplest chain is the LLMChain, which takes a prompt template, formats it with user input, and passes it to an LLM. More complex chains can include multiple steps, conditional logic, and integration with external tools.

### Prompt Templates

Prompt templates are predefined recipes for generating prompts for language models. A template may include instructions, few-shot examples, and specific context for a particular task. LangChain provides several types of prompt templates:

- **StringPromptTemplate**: The simplest type, formats a string with variables
- **ChatPromptTemplate**: For chat models, structures messages with roles (system, human, AI)
- **FewShotPromptTemplate**: Includes examples to guide the model's behavior

### Document Loaders

Document loaders in LangChain help load data from various sources into a standard Document format. Each Document contains the text content and associated metadata. LangChain supports loading from:

- Text files (.txt, .md, .html)
- PDFs (using PyPDF, Unstructured, or other parsers)
- Web pages (using WebBaseLoader or specific site loaders)
- Databases (SQL, NoSQL)
- APIs (Notion, Google Drive, Slack, etc.)

### Text Splitters

Text splitters break large documents into smaller chunks suitable for embedding and retrieval. The most commonly used splitter is the RecursiveCharacterTextSplitter, which tries to split text at natural boundaries (paragraphs, sentences) while maintaining a target chunk size.

Key parameters for text splitting include:
- **chunk_size**: Maximum number of characters per chunk (typically 500-2000)
- **chunk_overlap**: Number of overlapping characters between consecutive chunks (typically 50-200)
- **separators**: List of characters to split on, tried in order

### Embeddings

Embedding models in LangChain convert text into numerical vectors that capture semantic meaning. These vectors can then be used for similarity search, clustering, and other operations. Popular embedding providers include:

- **OpenAI**: text-embedding-ada-002, text-embedding-3-small
- **Google**: text-embedding-004, embedding-001
- **HuggingFace**: sentence-transformers models (all-MiniLM-L6-v2, etc.)
- **Cohere**: embed-english-v3.0

### Vector Stores

Vector stores are databases optimized for storing and querying embedding vectors. LangChain integrates with many vector store providers:

- **ChromaDB**: Open-source, runs locally, great for prototyping
- **FAISS**: Facebook AI Similarity Search, very fast
- **Pinecone**: Managed cloud service
- **Weaviate**: Open-source with cloud option
- **Qdrant**: Open-source vector search engine

### Memory

Memory in LangChain allows chains and agents to remember previous interactions. This is crucial for building conversational applications. Types of memory include:

- **ConversationBufferMemory**: Stores all messages
- **ConversationBufferWindowMemory**: Stores last k messages
- **ConversationSummaryMemory**: Summarizes conversation history
- **ConversationKGMemory**: Extracts knowledge graph from conversation

## Retrieval-Augmented Generation (RAG)

RAG is one of the most popular use cases for LangChain. It combines retrieval of relevant documents with LLM generation to produce accurate, grounded answers. A typical RAG pipeline consists of:

1. **Indexing**: Load documents → Split into chunks → Generate embeddings → Store in vector database
2. **Retrieval**: Convert user query to embedding → Search vector store → Return top-k relevant chunks
3. **Generation**: Combine retrieved chunks with user question → Send to LLM → Generate answer

### Advanced RAG Techniques

- **Multi-Query Retrieval**: Generate multiple search queries from a single question to improve recall
- **Contextual Compression**: Compress retrieved documents to only include relevant information
- **Self-Query Retrieval**: Use LLM to construct structured queries for metadata filtering
- **Parent Document Retrieval**: Store small chunks for retrieval but return larger parent documents for context
- **Ensemble Retrieval**: Combine multiple retrieval methods (dense + sparse) for better results

## LangChain Expression Language (LCEL)

LCEL is a declarative way to compose chains in LangChain. It uses the pipe operator (|) to chain components together, similar to Unix pipes. LCEL provides:

- **Streaming support**: Stream tokens as they're generated
- **Async support**: Run chains asynchronously
- **Parallel execution**: Run multiple chains in parallel
- **Fallbacks**: Define fallback chains for error handling
- **Retries**: Automatically retry failed steps

Example LCEL chain:
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_template("Tell me about {topic}")
model = ChatOpenAI()
chain = prompt | model
result = chain.invoke({"topic": "LangChain"})
```

## Integration with LangGraph

LangChain integrates seamlessly with LangGraph for building stateful, multi-step agents. While LangChain provides the building blocks (LLMs, prompts, retrievers), LangGraph provides the orchestration layer for complex workflows with conditional logic, loops, and state management.
