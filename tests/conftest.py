"""Keeps test runs out of LangSmith, even when .env has a key. Must run before paperscout is imported."""

import os

os.environ["LANGSMITH_TRACING"] = "false"
