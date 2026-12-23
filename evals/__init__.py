"""The evals score the normal models, so the Gemini backup is switched off for them."""

from paperscout import config

config.GEMINI_API_KEY = ""
