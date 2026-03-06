<a name="readme-top"></a>

<div align="center">
  <img src="./assets/ai_agents_logo.svg" alt="Logo" width="200">
  <h1 align="center">AI Agents & Agentic Workflows<br/>End-to-End University Tutorial</h1>
  <p align="center">A comprehensive guide for university students — from foundational concepts to hands-on LangChain + Mistral AI implementations</p>
</div>

<div align="center">
  <a href="#"><img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white&style=for-the-badge" alt="Python"></a>
  <a href="#"><img src="https://img.shields.io/badge/LangChain-000000?logo=langchain&logoColor=white&style=for-the-badge" alt="LangChain"></a>
  <a href="#"><img src="https://img.shields.io/badge/Mistral-000000?style=for-the-badge" alt="Mistral"></a>
  <a href="#"><img src="https://img.shields.io/badge/OpenAI-412991?logo=openai&logoColor=white&style=for-the-badge" alt="OpenAI"></a>
  <a href="#"><img src="https://img.shields.io/badge/Hugging%20Face-f9d71c?logo=huggingface&logoColor=black&style=for-the-badge" alt="Hugging Face"></a>
  <hr>
</div>

## Table of Contents

1. [Evolution of Software — From Static Code to Autonomous Agents](#1-evolution-of-software)
2. [AI Concepts Decoded — AI vs ML vs LLM vs Agent](#2-ai-concepts-decoded)
3. [What is an LLM?](#3-what-is-an-llm)
4. [LLM vs AI Agent — Key Differences](#4-llm-vs-ai-agent)
5. [Function Calling vs AI Agents](#5-function-calling-vs-ai-agents)
6. [Types of AI Agents](#6-types-of-ai-agents)
7. [Components of an AI Agent](#7-components-of-an-ai-agent)
8. [Agent Architecture Diagrams](#8-agent-architecture-diagrams)
9. [Agentic Design Patterns](#9-agentic-design-patterns)
10. [Building Agents with LangChain + Python](#10-building-agents-with-langchain--python)
11. [LangChain Agent Types Reference](#11-langchain-agent-types-reference)
12. [Hands-On Lab: 5 Agent Patterns with Mistral AI](#12-hands-on-lab-5-agent-patterns-with-mistral-ai)
13. [Building Agents with n8n (No-Code)](#13-building-agents-with-n8n-no-code)
14. [Business Use Cases](#14-business-use-cases)
15. [Limitations of LLMs as Agentic Systems](#15-limitations-of-llms-as-agentic-systems)
16. [AI Agent Frameworks in the Market](#16-ai-agent-frameworks-in-the-market)
17. [Future of AI Agents](#17-future-of-ai-agents)
18. [Key Takeaways](#18-key-takeaways)

---

## 1. Evolution of Software

### One-line Definitions

- **Software v1.0** — Rule-based systems that follow static, predefined instructions.
- **Software v2.0** — Data-driven applications that automate decisions using machine learning and APIs.
- **AI Agents (Software v3.0)** — Autonomous, goal-oriented systems that plan, reason, and act using tools and memory.

### Software Evolution Table

| Feature               | Software v1.0             | Software v2.0                | AI Agents (v3.0)                 |
| --------------------- | ------------------------- | ---------------------------- | -------------------------------- |
| **Nature**            | Rule-based, deterministic | Data-driven, predictive      | Goal-driven, autonomous          |
| **Execution**         | Manual / Triggered        | Scheduled / Event-based      | Continuous, self-initiated       |
| **Intelligence**      | None                      | Machine Learning / Analytics | Reasoning, Planning, Learning    |
| **Adaptability**      | Static                    | Configurable                 | Dynamic, self-improving          |
| **Context Awareness** | No                        | Partial (based on rules)     | Fully contextual (via memory)    |
| **Autonomy**          | No                        | Partial (automation scripts) | Full (multi-step workflows)      |
| **Tool Integration**  | Manual API calls          | Predefined toolchains        | Tool use + orchestration         |
| **Examples**          | Excel macros, legacy apps | ML dashboards, bots          | LangChain Agents, AutoGPT, Devin |

### AI Architecture Comparison by Capability

| System Type                | Reactivity           | Tool Use                           | Reasoning                    | Planning                                | Proactivity                 |
| -------------------------- | -------------------- | ---------------------------------- | ---------------------------- | --------------------------------------- | --------------------------- |
| **RAG Chatbot**            | Reactive only        | No tool use                        | Shallow (based on retrieval) | None                                    | Passive                     |
| **Tool-Augmented Chatbot** | Reactive             | Uses predefined tools (e.g., APIs) | Moderate (tool logic)        | Minimal (single-step tasks)             | Passive                     |
| **Agentic AI**             | Reactive + Proactive | Dynamic, multi-tool capable        | Deep multi-step reasoning    | Yes (task decomposition, re-evaluation) | Proactive & self-initiating |

### Generative AI vs Agentic AI

| Feature / Capability   | Generative AI                          | Agentic AI                                                    |
| ---------------------- | -------------------------------------- | ------------------------------------------------------------- |
| **Core Function**      | Content generation (text, image, code) | Autonomous task completion and decision-making                |
| **Prompt Interaction** | Single-shot                            | Multi-turn dialogue with goal tracking                        |
| **State/Memory**       | Stateless                              | Stateful with memory (short-term and long-term)               |
| **Tool Use**           | None or minimal                        | Uses external tools/APIs/plugins                              |
| **Autonomy**           | Low                                    | High — plans and executes actions independently               |
| **Examples**           | GPT-4, DALL-E, Mistral                 | LangChain Agent, AutoGPT, OpenAgents                          |
| **Use Cases**          | Writing, summarizing, designing        | Research assistant, workflow automation, multi-tool execution |

> **Summary:** AI Agents represent the next paradigm in software evolution — moving from static instructions to intelligent actors capable of adapting, planning, and executing goals with minimal human input.

---

## 2. AI Concepts Decoded

### AI vs ML vs Model

- **AI (Artificial Intelligence):** Umbrella term for systems mimicking human intelligence.
- **ML (Machine Learning):** A subset of AI using data to learn patterns.
- **Model:** A trained artifact (e.g., GPT) used to make predictions or generate content.

### Agent, MCP, A2A Definitions

- **Agent:** Autonomous system that uses models and tools to complete tasks.
- **MCP (Model-Context-Protocol):** A design pattern structuring the **Model** (reasoning engine), **Context** (memory/state), and **Protocol** (structured interaction rules).
- **A2A (Agent-to-Agent):** Agents that communicate and collaborate to solve multi-part problems.

### Relationship Graph

```mermaid
graph LR
  A[AI - Artificial Intelligence]
  B[ML - Machine Learning]
  C[Model - e.g. LLM]
  D[Agent - Uses Models + Tools]
  E[MCP - Model-Context-Protocol]
  F[A2A - Agent-to-Agent]

  A --> B
  B --> C
  C --> D
  D --> E
  E --> F
```

---

## 3. What is an LLM?

A **Large Language Model (LLM)** is a type of AI model trained on vast amounts of text data to understand and generate human-like language.

### Key Characteristics

- Trained on billions of words
- Understands context and syntax
- Generates human-like responses
- Can perform multiple tasks: summarization, translation, coding, Q&A, etc.

> LLMs use **transformer-based neural networks** to predict the next token in a sequence — enabling sentence completion, reasoning, and more.

### Notable LLMs

| Model   | Creator         | Notes             |
| ------- | --------------- | ----------------- |
| GPT-4   | OpenAI          | ~1 Trillion+ params|
| Claude  | Anthropic       | Hundreds Bn params |
| Gemini  | Google DeepMind | Multi-modal        |
| LLaMA 3 | Meta            | Open weights       |
| Mistral | Mistral AI      | Open + efficient   |

### LLM Flow

```mermaid
flowchart TB
    subgraph LLM["LLM (Large Language Model)"]
        L1["User Prompt"]
        L2["LLM Processes Input"]
        L3["Text Output"]
        L1 --> L2 --> L3
    end
```

---

## 4. LLM vs AI Agent

An AI Agent is an autonomous system that can perceive its environment, make decisions, and take actions to achieve specific goals. Unlike a single LLM call, agents can:

- Plan multi-step approaches to complex problems
- Execute actions using external tools
- Reflect on their performance and adjust strategies
- Maintain context across multiple interactions
- Collaborate with other agents

### AI Agent Flow

```mermaid
flowchart TB
    subgraph Agent["AI Agent"]
        A1["User Goal / Task Instruction"]
        A2["Planner & Reasoner"]
        A3["Tool/Function Caller"]
        A4["Memory (Vector DB / Logs)"]
        A5["LLM (Used Internally)"]
        A6["Environment / Action Executor"]
        A1 --> A2
        A2 --> A4
        A2 --> A3
        A2 --> A5
        A3 --> A6
        A5 --> A3
    end
```

### Comparison Table

| Feature/Aspect            | LLM (Large Language Model)                         | AI Agent                                             |
| ------------------------- | -------------------------------------------------- | ---------------------------------------------------- |
| Core Functionality        | Text generation, summarization, Q&A                | Autonomous task execution using tools + context      |
| Goal                      | Respond accurately to input prompts                | Achieve specific goals with minimal human input      |
| Input/Output Style        | Stateless prompt → response                        | Stateful loop: observe → plan → act → learn          |
| Tool Usage                | Limited or none                                    | Integrates with tools (APIs, databases, browsers)    |
| Memory/Context            | Short-term context window                          | Long-term memory, contextual grounding               |
| Autonomy                  | Reactive, responds to prompts                      | Proactive, plans and executes sequences              |
| Architecture              | Single model inference                             | Orchestration of LLMs, tools, memory, reasoning loop |
| Human Involvement         | Requires constant prompting                        | Minimal prompting, works towards goals independently |
| Example Use Case          | Write a paragraph about climate change             | Research a topic, extract data, generate report      |
| Popular Frameworks        | OpenAI GPT, Claude, LLaMA, Gemini                  | AutoGPT, LangGraph, CrewAI, MetaGPT                  |

> **Tip:** Think of agents as digital assistants that can actually *do* things, not just *tell* you what to do.

---

## 5. Function Calling vs AI Agents

**Function calling** allows an LLM to call external functions or APIs based on user intent. Instead of returning plain text, the model identifies when an action is needed, forms the function call with proper arguments, and delegates to a system or tool.

**Example:**
> User: "What's the weather in Seattle today?"
> LLM with function calling: Calls `getWeather(location='Seattle')` → returns "It's 72°F and sunny in Seattle."

| Feature/Aspect     | Function Calling in LLMs                             | AI Agents                                               |
| ------------------ | ---------------------------------------------------- | ------------------------------------------------------- |
| Purpose            | Let LLMs trigger specific functions with parameters  | Achieve a goal by planning, reasoning, and using tools  |
| Intelligence       | Shallow: reactive to prompt → function               | Deeper: feedback loops, memory, and reasoning           |
| Workflow           | Single-turn function execution                       | Multi-step, stateful execution                          |
| Tool Usage         | Requires predefined function schema                  | Can select, switch, and chain tools dynamically         |
| Memory/State       | Stateless per call                                   | Maintains memory across tasks or sessions               |
| Example Use Case   | Fetch current stock price                            | Monitor stock, analyze trend, trigger buy/sell alerts   |

---

## 6. Types of AI Agents

```mermaid
flowchart TD
  A[Reactive Agent]:::basic --> B[Tool-Using Agent]:::tool
  B --> C[Planning Agent]:::planning
  C --> D[Memory-Augmented Agent]:::memory
  D --> E[Autonomous Agent]:::autonomous
  E --> F[Multi-Agent System]:::multi

  classDef basic fill:#e0f7fa,stroke:#00796b,color:#004d40,font-weight:bold
  classDef tool fill:#f1f8e9,stroke:#689f38,color:#33691e,font-weight:bold
  classDef planning fill:#fff3e0,stroke:#f57c00,color:#e65100,font-weight:bold
  classDef memory fill:#ede7f6,stroke:#673ab7,color:#4527a0,font-weight:bold
  classDef autonomous fill:#fce4ec,stroke:#d81b60,color:#880e4f,font-weight:bold
  classDef multi fill:#e3f2fd,stroke:#1976d2,color:#0d47a1,font-weight:bold
```

| Agent Type               | Description                                                    | Key Features                                          | Example Tools/Frameworks             |
| ------------------------ | -------------------------------------------------------------- | ----------------------------------------------------- | ------------------------------------ |
| **Reactive Agent**       | Basic "input → output" with no memory or planning              | Stateless, prompt-based responses                     | Vanilla LLM (GPT-3.5, Claude)        |
| **Tool-Using Agent**     | Uses external tools/APIs via function or tool calling          | Tool invocation, basic planning                       | GPT-4 Function Calling, Claude Tools |
| **Planning Agent**       | Plans multi-step actions to accomplish a goal                  | Reasoning, task decomposition, step chaining          | AutoGPT, ReAct, LangChain Agents     |
| **Memory-Augmented**     | Retains and recalls context from past interactions             | Long-term memory, vector DB, context continuity       | LangGraph + Weaviate, Pinecone       |
| **Autonomous Agent**     | Operates independently with feedback loops and goal tracking   | Self-correcting, autonomous execution                 | AutoGPT, Aomni, Voyager              |
| **Multi-Agent System**   | Coordinates multiple agents with specialized roles             | Communication, collaboration, task delegation         | CrewAI, MetaGPT, LangGraph           |

### Classical vs Modern AI Agents

**Classical Agents:**
- Simple Reflex
- Model-Based Reflex
- Goal-Based
- Utility-Based
- Learning Agents

**Modern AI Agents:**
- Use LLMs for planning
- Integrate APIs, tools, and databases
- Feature persistent memory
- Multi-step reasoning capable

---

## 7. Components of an AI Agent

| Component            | Description                                                              |
| -------------------- | ------------------------------------------------------------------------ |
| Perception Layer     | Gathers input from environment (text, images, API responses, sensors)    |
| Reasoning & Planning | Decides next action using logic, LLMs, or symbolic methods               |
| Memory               | Retains context or knowledge (session, vector DBs, or persistent stores) |
| Tools & Actuators    | Executes actions via APIs, commands, file system, or web automation      |
| Execution Controller | Orchestrates steps, flow, and handles planning strategies                |
| Feedback Loop        | Evaluates results, logs behavior, optionally enables learning            |

```mermaid
graph TD
  A[Perception] --> B[Reasoning & Planning]
  B --> C[Execution Controller]
  C --> D[Tools & Actuators]
  C --> E[Memory]
  D --> F[Environment]
  E --> B
  F --> A
  D --> G[Feedback Loop]
  G --> B
```

### What is an Environment in AI Agents?

The **environment** is the world or system the agent interacts with — external systems, APIs, databases, UIs, user inputs, and sensors. Agents perceive their environment, make decisions, and perform actions that may affect it.

Examples:
- A chatbot's environment = user input text + knowledge base
- A warehouse robot's environment = location, shelves, obstacles
- An AI Ops agent's environment = log streams, CPU metrics, alerts

---

## 8. Agent Architecture Diagrams

### Basic Agent Architecture

```mermaid
graph TD
    A[User Input] --> B[Agent Controller]
    B --> C[Intent Recognition]
    C --> D{Needs Tools?}
    D -->|Yes| E[Tool Selection]
    D -->|No| F[Direct Response]
    E --> G[Tool Execution]
    G --> H[Result Integration]
    H --> I[Response Generation]
    F --> I
    I --> J[User Output]
```

### Multi-Agent System Architecture

```mermaid
graph TB
    subgraph "Multi-Agent System"
        A[Coordinator Agent]
        B[Research Agent]
        C[Analysis Agent]
        D[Writing Agent]
        E[Quality Agent]
    end

    F[User Request] --> A
    A --> B
    A --> C
    A --> D
    B --> G[Knowledge Base]
    C --> G
    D --> G
    E --> H[Quality Metrics]
    A --> I[Final Response]
```

### Agentic Workflow — Sequence Diagram

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant T1 as Tool 1
    participant T2 as Tool 2
    participant LLM as LLM

    U->>A: Complex Query
    A->>LLM: Plan Creation
    LLM->>A: Step-by-step Plan

    loop For each step
        A->>T1: Execute Step 1
        T1->>A: Result 1
        A->>LLM: Analyze Result
        LLM->>A: Next Action
        A->>T2: Execute Step 2
        T2->>A: Result 2
    end

    A->>LLM: Synthesize Results
    LLM->>A: Final Response
    A->>U: Complete Answer
```

---

## 9. Agentic Design Patterns

### 1. Reflection Pattern

Agents evaluate and improve their own work through self-reflection.

**Flow:**
```
1. Initial Response Generation
2. Self-Evaluation
3. Improvement/Refinement
4. Final Output
```

**Use Cases:** Code review, writing improvement, fact-checking, QA.

```python
class ReflectionAgent:
    def __init__(self, llm):
        self.llm = llm

    def generate_with_reflection(self, prompt):
        initial_response = self.llm.generate(prompt)

        reflection_prompt = f"""
        Review this response for accuracy, completeness, and clarity:
        Original Query: {prompt}
        Response: {initial_response}
        Identify areas for improvement and provide a better version.
        """
        reflection = self.llm.generate(reflection_prompt)
        return self.extract_improved_response(reflection)
```

### 2. Tool Use Pattern

Agents extend their capabilities by calling external tools.

```python
from langchain.tools import Tool

# Define a tool
def get_weather(location: str) -> str:
    return f"The weather in {location} is sunny, 72 degrees F"

weather_tool = Tool(
    name="Weather",
    func=get_weather,
    description="Useful for getting weather information for a specific location"
)
```

### 3. Planning Pattern

Agents create and execute multi-step plans to achieve complex goals.

```python
class PlanningAgent:
    def create_plan(self, objective):
        planning_prompt = f"""
        Create a detailed plan to achieve: {objective}
        STEPS:
        1. [First step]
        2. [Second step]
        RESOURCES_NEEDED: [tools/resources]
        SUCCESS_CRITERIA: [how to measure success]
        """
        return self.llm.generate(planning_prompt)
```

**Example Plan:**
```python
plan = {
    "objective": "Research and summarize latest renewable energy developments",
    "steps": [
        {"id": 1, "action": "Search for recent renewable energy news", "tool": "web_search"},
        {"id": 2, "action": "Identify top 5 significant developments", "tool": "llm_analysis"},
        {"id": 3, "action": "Research details for each development", "tool": "web_search"},
        {"id": 4, "action": "Synthesize findings into a summary", "tool": "llm_synthesis"}
    ]
}
```

### 4. Reflection Pattern — Flow

```mermaid
flowchart LR
    A[Initial Response] --> B[Self-Evaluation]
    B --> C{Quality Check}
    C -->|Pass| D[Final Output]
    C -->|Fail| E[Identify Issues]
    E --> F[Generate Improvement]
    F --> G[Updated Response]
    G --> B
```

### 5. Multi-Agent Collaboration Pattern

Multiple specialized agents work in parallel or sequence.

```python
coordinator = MultiAgentCoordinator()
coordinator.add_agent("researcher", research_agent)
coordinator.add_agent("analyst", analysis_agent)
coordinator.add_agent("writer", writing_agent)

result = await coordinator.coordinate_task(
    "Create a comprehensive report on renewable energy market trends"
)
```

---

## 10. Building Agents with LangChain + Python

LangChain is a modular Python framework for building AI applications with LLM orchestration, prompt templates, memory, custom tools, and agent executors.

### Key Concepts

| Concept       | Description                                |
| ------------- | ------------------------------------------ |
| LLM           | The brain of the agent                     |
| Tool          | A function the agent can call              |
| AgentType     | Defines reasoning strategy                 |
| Memory        | Keeps context across turns                 |
| AgentExecutor | Orchestrates the full agent loop           |

### Complete Basic Agent

```python
from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool
from langchain.llms import OpenAI
from langchain.memory import ConversationBufferMemory

# Initialize LLM
llm = OpenAI(temperature=0)

# Define tools
def get_weather(location: str) -> str:
    return f"The weather in {location} is sunny, 72 degrees F"

def calculate_math(expression: str) -> str:
    try:
        result = eval(expression)
        return f"The result of {expression} is {result}"
    except:
        return "Invalid mathematical expression"

tools = [
    Tool(name="Weather", func=get_weather,
         description="Useful for getting weather information for a specific location"),
    Tool(name="Calculator", func=calculate_math,
         description="Useful for mathematical calculations"),
]

# Initialize memory
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Create agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
    memory=memory,
    verbose=True
)

# Use the agent
response = agent.run("What's the weather in San Francisco?")
print(response)
```

### Agent with Mistral AI

```python
from langchain_mistralai.chat_models import ChatMistralAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate

# Initialize Mistral LLM
llm = ChatMistralAI(
    model="mistral-large-latest",
    temperature=0,
    mistral_api_key="your-mistral-api-key"
)

# Create prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant with access to tools."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# Create agent
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

result = agent_executor.invoke({"input": "What is 15% tip on an $85 dinner?"})
print(result["output"])
```

### Chained Reasoning (The Agent Approach)

Traditional LLM — single prompt/response:
```
User: "What's the weather in New York and should I wear a jacket?"
LLM: "I don't have access to current weather data..."
```

Agent approach — multi-step:
```
1. User Query: "What's the weather in New York and should I wear a jacket?"
2. Agent Planning: "I need to get current weather data"
3. Tool Call: Weather API → "72 degrees F, sunny"
4. Agent Reasoning: "Based on 72 degrees F, a light jacket might be comfortable"
5. Response: "It's 72 degrees F and sunny. A light jacket would be perfect!"
```

---

## 11. LangChain Agent Types Reference

| Agent Type                    | Constant                                      | Description                                                       | Best Use Cases                                           |
| ----------------------------- | --------------------------------------------- | ----------------------------------------------------------------- | -------------------------------------------------------- |
| **Zero-Shot ReAct**           | `ZERO_SHOT_REACT_DESCRIPTION`                 | Reasoning + Action, no prior examples needed                      | Quick prototyping, simple tool usage                     |
| **ReAct DocStore**            | `REACT_DOCSTORE`                              | Zero-shot with document store access                              | Q&A systems, knowledge-intensive tasks                   |
| **Self-Ask with Search**      | `SELF_ASK_WITH_SEARCH`                        | Breaks complex questions into simpler sub-questions               | Complex research queries, fact-checking                  |
| **Conversational ReAct**      | `CONVERSATIONAL_REACT_DESCRIPTION`            | ReAct with conversation memory                                    | Interactive apps, customer support, personal assistants  |
| **Chat Zero-Shot ReAct**      | `CHAT_ZERO_SHOT_REACT_DESCRIPTION`            | Zero-shot optimized for chat models                               | Modern LLM integration, chat-based interfaces            |
| **Chat Conversational ReAct** | `CHAT_CONVERSATIONAL_REACT_DESCRIPTION`       | Full conversational memory, chat model optimized                  | Advanced chatbots, multi-session interactions            |
| **Structured Chat Zero-Shot** | `STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION` | Handles multi-input tools                                         | Advanced tool usage, API integrations                    |
| **OpenAI Functions**          | `OPENAI_FUNCTIONS`                            | OpenAI-style function calling                                     | Production applications, reliable tool execution         |

### Selection Guide

- **Start with**: `ZERO_SHOT_REACT_DESCRIPTION` for general use cases
- **Add memory**: Use `CONVERSATIONAL_REACT_DESCRIPTION` for multi-turn interactions
- **Complex tools**: Use `STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION`
- **Production**: Use `OPENAI_FUNCTIONS` for reliable function calling

### Usage Examples

```python
from langchain.agents import AgentType, initialize_agent
from langchain.memory import ConversationBufferMemory

# Zero-Shot ReAct Agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

# Conversational Agent with Memory
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
    memory=ConversationBufferMemory(),
    verbose=True
)

# OpenAI Functions Agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.OPENAI_FUNCTIONS,
    verbose=True
)
```

---

## 12. Hands-On Lab: 5 Agent Patterns with Mistral AI

> **Notebook:** [university_langchain_agents.ipynb](university_langchain_agents.ipynb)

This hands-on notebook walks you through building 5 real agent patterns using **LangChain** and **Mistral AI**, progressing from beginner to advanced.

### Prerequisites

- Python 3.12+
- A Mistral AI API key (free tier available at https://console.mistral.ai/)
- Basic Python knowledge (functions, classes, dictionaries)

### What You Will Build

| # | Agent Pattern             | Complexity    | Key Feature                      |
|---|---------------------------|---------------|----------------------------------|
| 1 | Zero-Shot ReAct           | Beginner      | Simple reasoning with tools      |
| 2 | ReAct Agent               | Intermediate  | Hub prompt + reasoning loops     |
| 3 | Tool-Calling Agent        | Intermediate  | Native function calling          |
| 4 | Conversational Agent      | Intermediate  | Multi-turn memory                |
| 5 | Structured Tools Agent    | Advanced      | Type-safe, production-ready      |

### Setup

```bash
pip install langchain langchain-mistralai python-dotenv
```

```python
import os
from dotenv import load_dotenv
load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
```

### Lab 1 — Zero-Shot ReAct Agent (Beginner)

The simplest agent pattern: no memory, no conversation history. The agent uses ReAct (Reason + Act) to decide which tools to call.

```python
from langchain_mistralai.chat_models import ChatMistralAI
from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool
import math

llm = ChatMistralAI(model="mistral-large-latest", temperature=0)

# Define tools
def calculator(expression: str) -> str:
    try:
        result = eval(expression, {"__builtins__": {}}, {"math": math})
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"

def get_weather(location: str) -> str:
    weather_data = {
        "london": "Cloudy, 15 degrees C",
        "paris": "Sunny, 22 degrees C",
        "new york": "Partly cloudy, 18 degrees C",
    }
    return weather_data.get(location.lower(), f"Weather data unavailable for {location}")

tools = [
    Tool(name="Calculator", func=calculator,
         description="Evaluate math expressions. Input: a math expression string."),
    Tool(name="Weather", func=get_weather,
         description="Get weather for a city. Input: city name."),
]

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    max_iterations=5
)

print(agent.run("What is the square root of 144?"))
print(agent.run("What is the weather in London?"))
```

### Lab 2 — ReAct Agent with Hub Prompt (Intermediate)

Uses LangChain Hub's standard ReAct prompt for better reasoning structure.

```python
from langchain import hub
from langchain.agents import AgentExecutor, create_react_agent

# Pull standard ReAct prompt from LangChain Hub
react_prompt = hub.pull("hwchase17/react")

react_agent = create_react_agent(llm, tools, react_prompt)
react_executor = AgentExecutor(
    agent=react_agent,
    tools=tools,
    verbose=True,
    max_iterations=5,
    handle_parsing_errors=True
)

result = react_executor.invoke({
    "input": "What is the weather in Paris and what is 25 * 4?"
})
print(result["output"])
```

### Lab 3 — Tool-Calling Agent (Intermediate)

Uses Mistral's native function-calling capability — the most reliable and production-ready pattern.

```python
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_tool_calling_agent, AgentExecutor

@tool
def advanced_calculator(expression: str) -> str:
    """Evaluate mathematical expressions safely."""
    try:
        result = eval(expression, {"__builtins__": {}}, {"math": math})
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

@tool
def get_city_info(city: str) -> str:
    """Get information about a city including weather, population, and country."""
    city_data = {
        "london":   {"country": "UK",     "population": "9M", "weather": "Cloudy 15C"},
        "paris":    {"country": "France", "population": "2M", "weather": "Sunny 22C"},
        "new york": {"country": "USA",    "population": "8M", "weather": "Partly cloudy 18C"},
    }
    info = city_data.get(city.lower())
    if info:
        return f"{city}: {info['country']}, pop {info['population']}, {info['weather']}"
    return f"No data for {city}"

tool_calling_tools = [advanced_calculator, get_city_info]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use tools when needed."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

tool_agent = create_tool_calling_agent(llm, tool_calling_tools, prompt)
tool_executor = AgentExecutor(agent=tool_agent, tools=tool_calling_tools, verbose=True)

result = tool_executor.invoke({"input": "What is the population of London and what is 100 / 4?"})
print(result["output"])
```

### Lab 4 — Conversational Agent with Memory (Intermediate)

Adds multi-turn memory so the agent remembers what was discussed earlier in the session.

```python
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import MessagesPlaceholder

memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

conversational_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that remembers our conversation. Use tools when needed."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

conv_agent = create_tool_calling_agent(llm, tool_calling_tools, conversational_prompt)
conv_executor = AgentExecutor(
    agent=conv_agent,
    tools=tool_calling_tools,
    memory=memory,
    verbose=True
)

# Multi-turn conversation
conv_executor.invoke({"input": "What is the weather in Paris?"})
conv_executor.invoke({"input": "What is its population?"})  # Uses context from previous turn
conv_executor.invoke({"input": "Compare that to London's weather."})
```

### Lab 5 — Structured Tools Agent (Advanced / Production-Ready)

Uses Pydantic schemas for type-safe, validated tool inputs — the production-ready pattern.

```python
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

class WeatherInput(BaseModel):
    city: str = Field(description="The city name to get weather for")
    units: str = Field(default="celsius", description="Temperature units: celsius or fahrenheit")

class CalculatorInput(BaseModel):
    expression: str = Field(description="Mathematical expression to evaluate")
    precision: int = Field(default=2, description="Decimal places in result")

def structured_weather(city: str, units: str = "celsius") -> str:
    data = {"london": 15, "paris": 22, "new york": 18}
    temp = data.get(city.lower(), 20)
    if units == "fahrenheit":
        temp = (temp * 9/5) + 32
    return f"{city}: {temp} degrees {units}"

def structured_calculator(expression: str, precision: int = 2) -> str:
    try:
        result = eval(expression, {"__builtins__": {}}, {"math": math})
        return f"Result: {round(float(result), precision)}"
    except Exception as e:
        return f"Error: {str(e)}"

structured_tools = [
    StructuredTool.from_function(
        func=structured_weather,
        name="StructuredWeather",
        description="Get weather with unit options",
        args_schema=WeatherInput
    ),
    StructuredTool.from_function(
        func=structured_calculator,
        name="StructuredCalculator",
        description="Calculate with precision control",
        args_schema=CalculatorInput
    ),
]

struct_agent = create_tool_calling_agent(llm, structured_tools, prompt)
struct_executor = AgentExecutor(agent=struct_agent, tools=structured_tools, verbose=True)

result = struct_executor.invoke({
    "input": "Get weather for London in Fahrenheit and calculate 2 to the power of 10."
})
print(result["output"])
```

### Summary: Agent Pattern Comparison

| Pattern              | Memory | Tool Calling | Type Safety | Best For                      |
| -------------------- | ------ | ------------ | ----------- | ----------------------------- |
| Zero-Shot ReAct      | No     | Text-based   | No          | Learning/prototyping          |
| ReAct (Hub)          | No     | Text-based   | No          | Standard reasoning tasks      |
| Tool-Calling         | No     | Native API   | Partial     | Reliable production use       |
| Conversational       | Yes    | Native API   | Partial     | Multi-turn chat apps          |
| Structured Tools     | Yes    | Native API   | Yes         | Enterprise/production systems |

---

## 13. Building Agents with n8n (No-Code)

n8n enables visual agent workflows without writing code:

- **Brain:** LLM node (OpenAI, Claude, Mistral, etc.)
- **Prompt:** Role definition and behavior
- **Memory:** Store variables, use Redis
- **Tools:** Gmail, HTTP request, Slack, databases, etc.

```mermaid
graph TD
  A[User Input] --> B[LLM Node]
  B --> C[Tool Node: Gmail]
  B --> D[Tool Node: HTTP API]
  B --> E[Tool Node: Redis / Memory]
  E --> B
```

**When to use n8n:**
- Rapid prototyping without coding
- Business workflow automation
- Non-technical users building automations
- Integrating with SaaS platforms (Slack, HubSpot, Airtable, etc.)

---

## 14. Business Use Cases

### Agent as a Human-like Department

Think of an AI Agent as a digital version of a human department:

| HR Department Task        | AI Agent Behavior                                     |
| ------------------------- | ----------------------------------------------------- |
| Reads incoming resumes    | Scans inputs via text embeddings                      |
| Matches candidate to job  | Uses goal-oriented filtering logic                    |
| Schedules interviews      | Calls calendar APIs, picks open slots                 |
| Emails confirmations      | Automates email workflow using SMTP or Gmail API      |
| Logs candidate feedback   | Writes context to memory (Chroma, Redis, etc.)        |
| Reports to hiring manager | Generates status reports, sends Slack/email summaries |

### Customer Service Automation

```python
class CustomerServiceAgent:
    def handle_inquiry(self, customer_message):
        inquiry_type = self.classify_inquiry(customer_message)
        if inquiry_type == "order_status":
            return self.handle_order_inquiry(customer_message)
        elif inquiry_type == "refund_request":
            return self.process_refund(customer_message)
```

**Benefits:** 24/7 availability, consistent responses, handles routine inquiries, escalates complex issues.

### Financial Analysis

```python
class FinancialAnalysisAgent:
    def analyze_company_performance(self, company_symbol):
        financial_data = self.fetch_financial_data(company_symbol)
        market_data = self.fetch_market_data(company_symbol)
        news_sentiment = self.analyze_news_sentiment(company_symbol)
        ratio_analysis = self.calculate_financial_ratios(financial_data)
        return self.generate_analysis_report(ratio_analysis, news_sentiment)
```

### Software Development Assistant

```python
class DevAgent:
    def solve_coding_problem(self, problem_description):
        requirements = self.analyze_requirements(problem_description)
        architecture = self.design_solution(requirements)
        code = self.generate_code(architecture)
        tests = self.generate_tests(code, requirements)
        test_results = self.run_tests(code, tests)
        if not test_results.all_pass:
            code = self.fix_issues(code, test_results)
        return SolutionPackage(code=code, tests=tests)
```

---

## 15. Limitations of LLMs as Agentic Systems

### 1. Reasoning Limitations

LLMs can struggle with complex multi-step logical reasoning.

**Mitigation:** Step-by-step verification, reflection patterns, cross-check with tools.

### 2. Hallucination and Reliability

LLMs may generate plausible-sounding but incorrect information.

```python
class ReliabilityEnhancer:
    def verify_facts(self, claim):
        sources = [self.search_web(claim), self.check_knowledge_base(claim)]
        confidence_score = self.calculate_confidence(sources)
        if confidence_score < RELIABILITY_THRESHOLD:
            return {"verified": False, "reason": "Insufficient evidence"}
        return {"verified": True, "sources": sources}
```

### 3. Context Window Limitations

Limited context window restricts the amount of information an agent can consider at once.

```python
class ContextManager:
    def compress_context(self):
        old_context = self.context_buffer[:len(self.context_buffer)//2]
        summary = self.summarize_context(old_context)
        self.context_buffer = [summary] + self.context_buffer[len(self.context_buffer)//2:]
```

### 4. Cost and Latency

Multiple LLM calls can be expensive and slow.

**Mitigation:** Response caching, use smaller models for simple tasks, batch processing.

### 5. Security and Safety Concerns

Agents might access sensitive data or perform unintended actions.

```python
class SecurityLayer:
    def validate_action(self, action):
        if action.type not in self.allowed_actions:
            raise SecurityError(f"Action {action.type} not permitted")
        if any(data in self.restricted_data for data in action.required_data):
            raise SecurityError("Attempting to access restricted data")
        return True
```

> **Always implement proper security measures, cost controls, and human oversight for production agent systems.**

---

## 16. AI Agent Frameworks in the Market

| Framework / Builder          | Type                  | Main Features                                                                     | Vendor         | Best For                                    |
| ---------------------------- | --------------------- | --------------------------------------------------------------------------------- | -------------- | ------------------------------------------- |
| OpenAI Agents SDK            | SDK/Framework         | Networked/single agent orchestration, API support                                 | OpenAI         | Custom/embedded agent solutions             |
| Microsoft AutoGen            | Open-source, Python   | Multi-agent orchestration, async workflow, human-in-the-loop, Azure integration   | Microsoft      | Enterprise, research, Python devs           |
| Microsoft Copilot Studio     | Visual + platform API | Enterprise multi-agent, Copilot integration, Teams, WhatsApp, proactive agents    | Microsoft      | Enterprise automation, workflow bots        |
| LangChain                    | Open-source/managed   | Modular chains, API/tool integration, memory, large ecosystem                     | Community      | Flexible, production, research              |
| LangGraph                    | Open-source/managed   | Graph-based workflows, error recovery, stateful LLM agents                        | Community      | Complex, stateful pipelines                 |
| AutoGPT                      | Community/open        | Goal driven, plug-and-play agents, memory, tool use                               | Community      | Quick experiments, automation               |
| CrewAI                       | Open-source/hybrid    | Role-based teamwork, natural decomposition of tasks                               | CrewAI         | Collaborative workflows, beginners          |
| SuperAGI                     | Open-source           | Parallel agents, integrated UI, external tool support                             | SuperAGI       | Dev UIs, concurrent tasks                   |
| LlamaIndex                   | Open-source toolkit   | RAG, doc QA, multi-agent, data connectors                                         | Community      | Knowledge agents, RAG apps                  |
| Google ADK                   | SDK                   | Google Gemini/Vertex AI, multi-agent, quickstart templates                        | Google         | Enterprise Google users                     |
| Vercel AI SDK                | SDK/Framework         | Edge-optimized agents, streaming responses, React/Next.js integration             | Vercel         | Web apps, frontend integration              |
| Phidata                      | Open-source           | Adaptive agent creation, LLM integration, API support                             | Phidata        | Complex workflows, adaptability             |
| Smolagents                   | Open-source           | Tiny agents, memory, Python, integrations                                         | Community      | Lightweight, embedded                       |

---

## 17. Future of AI Agents

- **Multi-agent collaboration** — fleets of specialized agents working together
- **Autonomous microservices** — agents as persistent, self-managing services
- **Agent marketplaces** — discover and deploy pre-built agents
- **Embedded agents in every SaaS tool** — agents natively inside productivity software
- **Regulatory and ethical constraints** — governance frameworks for autonomous AI

---

## 18. Key Takeaways

- AI Agents are more than chatbots — they plan, act, and remember
- Agentic AI is a **design shift**, not just a tool
- The ReAct pattern (Reason + Act) is the foundation of most modern agents
- LangChain + Mistral AI provide a powerful open-source stack for building agents
- Tools like n8n make agentic workflows accessible to non-programmers
- Every software team can benefit from delegating tasks to AI Agents

> **AI Agents represent the next paradigm in software evolution — moving from static instructions to intelligent actors capable of adapting, planning, and executing goals with minimal human input.**

---

## Getting Started Checklist

- [ ] Read sections 1–4 to understand the theory
- [ ] Set up Python environment: `pip install langchain langchain-mistralai python-dotenv`
- [ ] Get a free Mistral AI API key at https://console.mistral.ai/
- [ ] Open [university_langchain_agents.ipynb](university_langchain_agents.ipynb) and run Lab 1
- [ ] Progress through Labs 2–5 at your own pace
- [ ] Experiment: add your own tools to the agent in Lab 3 or 4
- [ ] Explore LangGraph for stateful multi-step agent workflows

---

<div align="center">
  <p>Built for university students learning AI agents from the ground up.</p>
</div>
