import os, time, json, requests
from dotenv import load_dotenv

load_dotenv()                                   # reads .env into environment variables
BASE, KEY = os.environ["RAG_BASE_URL"], os.environ["RAG_API_KEY"]
HEADERS = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

q = "What is WOLF?"

# 1) Retrieval only
t = time.time()
ctx = requests.post(f"{BASE}/v1/context", headers=HEADERS, json={"query": q}, timeout=60)
print("CONTEXT", ctx.status_code, f"{time.time()-t:.2f}s")

# 2) Retrieval + generation
t = time.time()
chat = requests.post(f"{BASE}/v1/chat/completions", headers=HEADERS,
                     json={"messages": [{"role": "user", "content": q}]}, timeout=120)
print("CHAT", chat.status_code, f"{time.time()-t:.2f}s")

# 3) Cache the raw responses so we never need to request them again
os.makedirs("raw", exist_ok=True)
with open("raw/probe_wolf.json", "w") as f:
    json.dump({"question": q, "context": ctx.json(), "chat": chat.json()}, f, indent=2)
print("Saved raw/probe_wolf.json")