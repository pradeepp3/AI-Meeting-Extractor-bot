import os
import sys
from extractor import _call_groq_with_retries
from dotenv import load_dotenv

load_dotenv()
print("GROQ_API_KEY length:", len(os.getenv("GROQ_API_KEY", "")))

try:
    res = _call_groq_with_retries("This is a test transcript.", "2026-08-26", 1, 'corporate')
    print("Result:", res)
except Exception as e:
    print("Error:", e)
