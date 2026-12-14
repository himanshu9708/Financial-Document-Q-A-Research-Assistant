
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if api_key:
    print("SUCCESS: Groq API key is configured.")
    print("Key exists:", True)
    print("Key length:", len(api_key))
else:
    print("ERROR: GROQ_API_KEY not found.")
