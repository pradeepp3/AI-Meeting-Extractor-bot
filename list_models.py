import os
import requests
from dotenv import load_dotenv
load_dotenv()
key = os.getenv("GROQ_API_KEY")
res = requests.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {key}"})
models = [m['id'] for m in res.json().get('data', [])]
print("Available models:")
for m in sorted(models):
    print(m)
