# RAG Patterns and Best Practices

## Introduction to RAG

Retrieval-Augmented Generation (RAG) is a technique that enhances large language model (LLM) outputs by providing relevant external knowledge as context. Instead of relying solely on the model's training data, RAG retrieves relevant documents from a knowledge base and includes them in the prompt, leading to more accurate, up-to-date, and verifiable responses.

## Why RAG?

LLMs have several limitations that RAG helps address:

1. **Knowledge Cutoff**: LLMs are trained on data up to a certain date and don't know about recent events
2. **Hallucination**: LLMs can generate plausible but incorrect information
3. **Domain Specificity**: LLMs may lack deep knowledge in specialized domains
4. **Verifiability**: Without sources, it's hard to verify LLM claims
5. **Data Privacy**: Fine-tuning with private data is expensive and risks data leakage

RAG solves these by grounding the LLM's responses in actual retrieved documents, with the ability to cite sources.

## Standard RAG Pipeline

### Step 1: Document Ingestion

Document ingestion is the process of loading, processing, and storing documents for later retrieval.

**Loading**: Use document loaders appropriate for your file format:
- Markdown: `UnstructuredMarkdownLoader`
- PDF: `PyPDFLoader` or `UnstructuredPDFLoader`
- HTML: `WebBaseLoader` or `UnstructuredHTMLLoader`
- Text: `TextLoader`

**Chunking**: Split documents into smaller, semantically meaningful pieces. The chunking strategy significantly impacts retrieval quality:

- **Fixed-size chunking**: Simple but may split in the middle of sentences
- **Recursive character splitting**: Tries natural boundaries first (paragraphs → sentences → words)
- **Semantic chunking**: Uses embeddings to find natural topic boundaries
- **Document-aware chunking**: Respects document structure (headers, sections)

Best practices for chunking:
- Chunk size of 500-1500 characters works well for most use cases
- Use 10-20% overlap to prevent information loss at boundaries
- Consider your embedding model's context window (most handle 512 tokens well)
- For technical docs, preserve code blocks and structured content intact

**Embedding**: Convert text chunks into numerical vectors:
- Use the same embedding model for indexing and querying
- Normalize embeddings if using cosine similarity
- Consider dimensionality: 384-1536 dimensions are common
- Batch embed for efficiency when processing large document sets

**Storing**: Index embeddings in a vector database:
- ChromaDB is excellent for prototyping (local, no setup)
- FAISS offers fast similarity search for large datasets
- For production, consider managed services like Pinecone or Weaviate

### Step 2: Retrieval

Retrieval finds the most relevant document chunks for a given query.

**Similarity Search**: The most common approach uses cosine similarity or dot product between the query embedding and stored document embeddings to find the top-k most similar chunks.

**Retrieval Strategies**:

- **Basic similarity search**: Query → embed → find top-k nearest vectors
- **MMR (Maximum Marginal Relevance)**: Balances relevance with diversity to avoid redundant results
- **Hybrid search**: Combines dense (embedding) and sparse (BM25/keyword) retrieval
- **Multi-query retrieval**: Generate multiple query variations for better recall

### Step 3: Generation

Generation uses the retrieved context to produce a grounded answer.

**Context Window Management**:
- Place retrieved documents clearly in the prompt
- Order documents by relevance (most relevant first)
- Include source metadata for citation
- Don't exceed the model's context window

## Advanced RAG Patterns

### Query Transformation

Transform the user's query before retrieval to improve results:

- **Query Expansion**: Add synonyms and related terms
- **Query Decomposition**: Break complex queries into sub-queries
- **HyDE (Hypothetical Document Embeddings)**: Generate a hypothetical answer and use its embedding for retrieval
- **Step-back Prompting**: Generate a broader query to capture more context

### Document Grading

After retrieval, evaluate whether documents are actually relevant:

- Use an LLM to grade each document as relevant/irrelevant
- Filter out irrelevant documents to reduce noise
- If no documents are relevant, trigger a fallback strategy
- This is the key component of Corrective RAG (CRAG)

### Hallucination Detection

Verify that the generated answer is supported by the retrieved context:

- Compare each claim in the answer against the source documents
- Use an LLM to judge whether claims are "supported" or "not supported"
- Regenerate if hallucination is detected
- This is the key component of Self-RAG

### Web Search Fallback

When the local knowledge base doesn't have relevant information:

- Use web search APIs (Tavily, Serper, Google Custom Search)
- Search for the query and retrieve web results
- Use web results as context for generation
- Clearly indicate that the answer comes from web sources, not the local corpus

### Conversation Memory

For multi-turn conversations:

- Store previous question-answer pairs
- Include recent conversation history in the query analysis step
- Resolve pronouns and references using context ("What about its API?" → "What about LangChain's API?")
- Trim history to stay within context window limits

## Evaluation Metrics

### Retrieval Metrics

- **Precision@k**: Fraction of retrieved documents that are relevant
- **Recall@k**: Fraction of relevant documents that are retrieved
- **MRR (Mean Reciprocal Rank)**: Position of the first relevant document
- **NDCG**: Measures ranking quality

### Generation Metrics

- **Faithfulness**: Is the answer supported by the context?
- **Answer Relevance**: Does the answer address the question?
- **Context Relevance**: Are the retrieved documents relevant to the question?

### Tools for RAG Evaluation

- **Ragas**: Open-source framework for RAG evaluation
- **LangSmith**: LangChain's platform for tracing and evaluation
- **TruLens**: Evaluation and tracking for LLM applications

## Common Mistakes

1. **Too small chunks**: Lose context needed for good answers
2. **Too large chunks**: Dilute relevance and waste context window
3. **No overlap**: Information at chunk boundaries gets lost
4. **Wrong embedding model**: Using a general model for domain-specific content
5. **Ignoring metadata**: Not filtering by source, date, or category
6. **No grounding check**: Not verifying if the answer is actually supported by retrieved docs
7. **Static retrieval**: Using the same number of documents for every query regardless of complexity
8. **No fallback strategy**: Failing silently when no relevant documents are found
