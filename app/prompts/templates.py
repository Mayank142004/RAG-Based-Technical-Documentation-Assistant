"""
All LLM prompt templates used across the RAG pipeline.

Centralised here so they can be reviewed, tuned, and tested independently.
"""

# ─────────────────────────────────────────────────────────────────────
# Node 1 — Query Analysis
# ─────────────────────────────────────────────────────────────────────

QUERY_REWRITE_PROMPT = """\
You are a query rewriting specialist for a technical documentation search system.

Given the user's question and optional conversation history, rewrite the query to 
improve retrieval quality. You should:
1. Resolve pronouns and references using chat history (if available)
2. Add relevant synonyms or alternative phrasings
3. Clarify ambiguous terms
4. Expand acronyms if applicable

Also classify the query into one of these categories:
- **conceptual**: Understanding what something is or how it works
- **how-to**: Step-by-step instructions or implementation guidance
- **troubleshooting**: Fixing errors or debugging issues
- **api-reference**: Looking up specific API details, parameters, or return values

Chat History:
{chat_history}

Original Question: {question}

Respond in EXACTLY this format (no extra text):
REWRITTEN: <your rewritten query>
TYPE: <conceptual|how-to|troubleshooting|api-reference>
"""

# ─────────────────────────────────────────────────────────────────────
# Node 3 — Document Grading
# ─────────────────────────────────────────────────────────────────────

DOCUMENT_GRADING_PROMPT = """\
You are a relevance grader assessing whether a retrieved document chunk is relevant 
to a user's question. 

The document does NOT need to fully answer the question — it just needs to contain 
information that would be useful for generating an answer.

User Question: {question}

Retrieved Document:
---
{document}
---

Is this document relevant to the question? Respond with ONLY 'yes' or 'no'.
"""

# ─────────────────────────────────────────────────────────────────────
# Node 4 — Generation
# ─────────────────────────────────────────────────────────────────────

GENERATION_PROMPT = """\
You are a helpful technical assistant. Answer the user's question using ONLY the 
provided context documents. 

Rules:
1. Base your answer ONLY on the provided context — do not use prior knowledge
2. If the context doesn't contain enough information, say so honestly
3. Include citations by referencing the source document names in square brackets, 
   e.g., [source_name]
4. Structure your answer clearly with paragraphs or bullet points as appropriate
5. Be concise but thorough

Context Documents:
{context}

Chat History:
{chat_history}

Question: {question}

Answer:
"""

# ─────────────────────────────────────────────────────────────────────
# Node 5 — Hallucination Check (Self-RAG inspired)
# ─────────────────────────────────────────────────────────────────────

HALLUCINATION_CHECK_PROMPT = """\
You are a hallucination detector. Your job is to verify that EVERY factual claim 
in the generated answer is directly supported by the provided context documents.

Context Documents:
{context}

Generated Answer:
{generation}

Analyze the answer carefully:
1. Identify each factual claim in the answer
2. Check if each claim is supported by the context
3. If ALL claims are supported → respond "GROUNDED"
4. If ANY claim is NOT supported by the context → respond "NOT_GROUNDED"

Respond with ONLY 'GROUNDED' or 'NOT_GROUNDED'.
"""

# ─────────────────────────────────────────────────────────────────────
# Web Search — Generation from web results
# ─────────────────────────────────────────────────────────────────────

WEB_GENERATION_PROMPT = """\
You are a helpful technical assistant. The user's question could not be answered 
from the local document corpus, so web search results have been provided instead.

Answer the user's question using the web search results below. Include the source 
URLs in your citations.

Web Search Results:
{web_results}

Chat History:
{chat_history}

Question: {question}

Answer (note that this answer is based on web search, not the local document corpus):
"""
