# Multi-Agent Writer-Editor Pipeline

A two-agent content pipeline built with **LangChain (LCEL)** and the **Gemini API**, where one agent drafts content and a second agent reviews and improves it. Built as part of the Generative AI and Prompt Engineering internship at Neurofive Solutions.

## Overview

Instead of a single "one prompt, one answer" LLM call, this project splits content creation into two specialized roles:

- **Agent 1 — Writer**: drafts original content on a given topic.
- **Agent 2 — Editor**: receives only the Writer's draft (not the original topic or any hidden reasoning) and improves clarity, structure, and engagement, while adding concrete examples and checking for errors.

This separation-of-concerns pattern is the same reason a single person rarely proofreads their own writing well — a fresh, dedicated reviewer catches things the original author is too close to see.

> **Note on terminology**: this is technically a **chain** (a fixed, predetermined sequence of two LLM calls), not a LangChain `AgentExecutor` in the strict technical sense (which involves an LLM dynamically deciding which tools to call in a loop). The word "agent" is used here in the common, colloquial sense — each LLM call has a distinct persona and responsibility — consistent with how the broader industry uses "multi-agent systems."

## Architecture

```
topic (string)
    │
    ▼
┌─────────────────────┐
│  Agent 1: Writer     │  system prompt: drafter persona
│  writer_prompt |     │  input:  {topic}
│  model | parser       │  output: raw draft (plain string)
└─────────────────────┘
    │
    ▼  raw draft becomes the Editor's input
┌─────────────────────┐
│  Agent 2: Editor      │  system prompt: critic/reviser persona
│  editor_prompt |      │  input:  {draft}
│  model | parser        │  output: final, improved text
└─────────────────────┘
    │
    ▼
final output (compared against raw draft)
```

Each agent is built with the same three-part LangChain pattern (LCEL):

```python
chain = prompt_template | model | output_parser
```

- `ChatPromptTemplate` — defines the system persona and a `{placeholder}` for dynamic input.
- `ChatGoogleGenerativeAI` — LangChain's wrapper around the Gemini API.
- `StrOutputParser` — converts the model's message object into a plain string, so it can be piped directly into the next chain without manual `.content` extraction.

## Tech stack

| Component | Tool |
|---|---|
| LLM | Google Gemini (`gemini-2.0-flash`) |
| Orchestration | LangChain (`langchain`, `langchain-google-genai`) |
| Config | `python-dotenv` |
| Language | Python |

## Project structure

```
multi-agent-writer-editor/
├── .env                  # holds GEMINI_API_KEY (not committed)
├── .gitignore
├── requirements.txt
├── pipeline.py            # or notebook — full pipeline code
├── README.md
└── REPORT.md              # findings and comparison writeup
```

## Setup

1. Clone the repo and install dependencies:
   ```bash
   pip install langchain langchain-google-genai python-dotenv
   ```

2. Create a `.env` file in the project root:
   ```
   GEMINI_API_KEY=your_key_here
   ```

3. Run the pipeline:
   ```bash
   python pipeline.py
   ```

## How it works — code walkthrough

**1. Model setup**
```python
model = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.environ.get("GEMINI_API_KEY"),
    temperature=0.7
)
```

**2. Writer agent**
```python
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a professional content writer. Draft clear, engaging,
well-structured content on the given topic in about 150-200 words.
Focus on getting the ideas down well; don't worry about it being perfect."""),
    ("human", "Topic: {topic}")
])

writer_chain = writer_prompt | model | StrOutputParser()
```

**3. Editor agent**
```python
editor_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a strict but constructive editor. You will be given a draft.
Improve its clarity, structure, and engagement. Fix any weak phrasing.
Do not change the core meaning or topic.
Add a concrete example if one is missing.
Check the text carefully for spelling errors, missing spaces, or typos, and correct them.
If you add an example or claim, make sure it is realistic and not exaggerated — avoid overstating current capabilities.
Return only the improved version of the text, with no extra commentary."""),
    ("human", "Here is the draft to review and improve:\n\n{draft}")
])

editor_chain = editor_prompt | model | StrOutputParser()
```

**4. Running the pipeline**
```python
raw_draft = writer_chain.invoke({"topic": topic})
final_output = editor_chain.invoke({"draft": raw_draft})
```

The Writer's plain-string output is passed directly as the Editor's input — this is the actual "handoff" step that makes it a two-agent pipeline rather than two independent calls.

## Topics tested

1. The benefits of daily walking
2. Why quantum computers are different from classical computers

See `REPORT.md` for the full before/after comparison and analysis of what the Editor changed on each run.

## Key finding: iterative prompt refinement

An early run revealed the Editor generating a factually overstated claim about quantum computing ("identifying the most effective cure in a matter of minutes"). The Editor's system prompt was refined to explicitly require realistic, non-exaggerated claims. Re-running the same topic produced a properly hedged version ("in the future, this could allow..."), demonstrating that a targeted system-prompt change measurably corrected the identified failure mode. Full details in `REPORT.md`.

## Possible extensions (not implemented here)

- A feedback loop where the Editor can send the draft back to the Writer with specific revision requests, looping until approved or a max-round limit is hit (a "reflection" / generate-critique-refine pattern).
- A dedicated fact-checking pass for claims involving real people, statistics, or technical capabilities.
