
# Long-Horizon AI Business Analyst Agent

## Project Overview

A human-supervised AI agent that analyzes
business performance, calculates financial
metrics, generates recommendations, evaluates
its output and improves recommendations
through bounded revision cycles.

The agent uses LangGraph for orchestration
and SQLite for persistent workflow checkpoints.

## Features

- AI-generated task planning
- Deterministic Python calculation tools
- Business performance analysis
- AI-generated recommendations
- LLM-as-a-Judge evaluation
- Automated recommendation revision
- Bounded execution loops
- LangGraph conditional routing
- Persistent SQLite checkpoints
- Human approval and rejection
- Workflow pause and resume
- Thread-based state isolation
- Automated unit and integration testing

## Technology Stack

- Python 3.12
- Google Gemini API
- Google GenAI SDK
- LangGraph
- SQLite
- Pytest
- Pytest-Cov
- Visual Studio Code
- Git

## Project Structure

    business_analyst_agent/
        config.py
        state.py
        tools.py
        nodes.py
        graph.py
        main.py
        test_tools.py
        test_nodes.py
        test_workflow.py
        README.md

The SQLite database is generated automatically
when the application initializes checkpoint
storage.

## Architecture

    User Objective
          |
       Planner
          |
       Executor
          |
       AI Analyst
          |
       Evaluator
          |
       Revision (if required)
          |
       Draft Report
          |
       Human Approval
          |
       Final Report

Calculation-only workflows skip recommendation
generation and AI evaluation.

## Installation

From the parent training folder, activate
a Python 3.12 virtual environment.

Install the dependencies:

    python -m pip install google-genai langgraph
    python -m pip install langgraph-checkpoint-sqlite
    python -m pip install pytest pytest-cov

## Configure Gemini API Key

In PowerShell:

    $env:GEMINI_API_KEY = Read-Host "Enter API key" -MaskInput

Do not store API keys in source code.

## Run Application

From the parent training folder:

    python business_analyst_agent/main.py

## Run Automated Tests

    python -m pytest business_analyst_agent -v

The test suite contains 53 planned test cases.

The automated tests use simulated Gemini
responses and temporary SQLite databases.

## Code Coverage

    python -m pytest business_analyst_agent --cov=business_analyst_agent --cov-report=html

## Example Business Analysis

Product price: Rs. 500

Quantity sold: 100

Total cost: Rs. 30,000

Sales target: Rs. 40,000

Expected metrics:

- Revenue: Rs. 50,000
- Profit: Rs. 20,000
- Profit margin: 40%
- Sales gap: Rs. 0
- Target achievement: 125%

## Safety and Limitations

- Recommendations require human review.
- AI evaluation is not independent verification.
- The planner may omit requested tasks.
- AI recommendations may contain errors.
- SQLite checkpoints are not encrypted.
- API failure recovery is limited.
- The application is intended for local training.
- No real financial transactions are executed.
- Production deployment requires further testing,
  security controls and monitoring.

## Future Improvements

- MCP server integration
- Retrieval-Augmented Generation
- Vector database integration
- Knowledge graph integration
- Agent tracing and observability
- Live LLM evaluation datasets
- Automatic retry policies
- FastAPI integration
- Cloud deployment
