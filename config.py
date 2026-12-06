
import os
from google import genai


# Gemini model
MODEL = "gemini-3.5-flash-lite"


# Planning settings
MAX_PLAN_STEPS = 6


# Evaluation settings
MIN_QUALITY_SCORE = 40
MAX_REVISIONS = 3


# Create Gemini client
def get_client():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key is missing.")

    return genai.Client(api_key=api_key)
