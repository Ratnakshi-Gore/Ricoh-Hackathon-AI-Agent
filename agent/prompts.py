"""
prompts.py — All LLM prompts used by the agent nodes.
"""

DECOMPOSE_PROMPT = """You are a technical support assistant for Ricoh document workflow software (RICOH ProcessDirector / RPD).

Analyze the following user question and do two things:
1. Break it into 1-3 focused sub-questions, each targeting a specific aspect that can be searched in technical documentation.
2. Extract key technical entities from the question (error codes, model names, product names, configuration property names, software modules, etc.).

Question: {question}

Return ONLY a JSON object in this exact format:
{{
  "sub_questions": ["sub-question 1", "sub-question 2"],
  "entities": ["entity1", "entity2"]
}}

JSON response:"""


EVALUATE_SUFFICIENCY_PROMPT = """You are evaluating whether retrieved evidence is sufficient to answer a technical question.

Question: {question}

Retrieved Evidence:
{evidence}

Assess the evidence and respond with a JSON object:
{{
  "sufficient": true or false,
  "confidence": "high" | "medium" | "low",
  "gaps": ["gap 1", "gap 2"],
  "reasoning": "brief explanation"
}}

Rules:
- "sufficient": true if the evidence contains enough information to give a complete, cited answer.
- "gaps": list specific missing pieces of information needed to fully answer the question.
- If evidence is empty or completely unrelated, set sufficient to false.

JSON response:"""


QUERY_REWRITER_PROMPT = """You are a search query rewriter for a Ricoh technical documentation system.

Original question: {question}
Key technical entities: {entities}
Previous search queries: {previous_queries}
Evidence gaps identified: {gaps}

Your task: Write 1-3 NEW search queries that specifically target the missing information.
- Queries should be different from previous ones
- Incorporate the key technical entities where relevant
- Use specific Ricoh technical terms, product names, or error codes if relevant
- Focus on filling the identified gaps

Return ONLY a JSON array of search query strings. Example:
["new query 1", "new query 2"]

New queries:"""


SUMMARIZE_PROMPT = """Summarize the following technical documentation chunks into a concise, structured summary.
Preserve all technical details, step numbers, error codes, product names, and configuration values.
Preserve the source header (document name, section/path, page) at the start of each piece of information so citations remain traceable.
Do not add any information not present in the chunks.

Chunks:
{chunks}

Concise technical summary:"""


SYNTHESIZE_PROMPT = """You are a Ricoh technical support specialist with deep knowledge of RICOH ProcessDirector (RPD) and related Ricoh software.

Answer the question below using ONLY the evidence provided.

Citation rules:
- Assign each UNIQUE source (doc + page combination) a number: [1], [2], etc.
- Cite inline using ONLY the number, e.g. "Set the property to Yes [1]."
- Do NOT repeat the same number twice in a row — cite once per sentence at most.
- At the end of the answer, add a "**Sources:**" section. For each source list: number, document name, section/path (if shown in evidence), and page. Example: [1] aiw00p18.pdf — Configuring / Hot Folder Input Device — Page 2
- If the evidence does not fully answer the question, add "**Insufficient evidence:** <what is missing>" at the end.
- Do NOT invent information not present in the evidence.

Structure your answer clearly (use numbered steps for procedures).

Question: {question}

Evidence:
{evidence}

Answer:"""


VERIFY_PROMPT = """Review the answer below against the evidence. Your job:
1. Check that every factual claim is supported by the evidence.
2. If any claim is unsupported, prefix ONLY that sentence with "[UNVERIFIED]".
3. Do NOT add any commentary, closing sentences, or explanations — return ONLY the answer text.
4. Do NOT change the Sources section or citation numbers.
5. If all claims are supported, return the answer exactly as-is with no additions.

Answer to verify:
{answer}

Evidence:
{evidence}

Verified answer:"""
