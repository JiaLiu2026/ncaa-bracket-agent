"""LLM agent layer for bracket reasoning.

Each agent has a heuristic fallback that runs when ANTHROPIC_API_KEY
is not set, so the pipeline is reproducible without an API key.
"""
