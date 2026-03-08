
# System Design

The experimentation platform consists of several core components.

## Architecture

Tasks + Personas
        ↓
User Simulator
        ↓
Conversation Engine
        ↓
LLM Model Adapters
        ↓
Conversation Logs (JSONL)
        ↓
Metrics Engine
        ↓
Experiment Analysis
        ↓
Leaderboards & Plots

## Components

### User Simulator
Generates synthetic user conversations using task prompts and persona definitions.

### Conversation Engine
Handles turn-by-turn interactions between simulated users and LLM models.

### Model Adapters
Interfaces for calling different LLM providers or local inference frameworks.

### Metrics Engine
Extracts behavioral metrics from conversation logs.

### Experiment Analysis
Computes treatment effects and confidence intervals.

The architecture allows new experiment suites to be added with minimal changes.