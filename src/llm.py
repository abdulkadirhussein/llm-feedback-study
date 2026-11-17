"""Single wrapper for all model calls. Change the backend here only."""
import requests

MODEL = "qwen2.5-coder:7b-instruct-q8_0"
TEMPERATURE = 0.2
URL = "http://localhost:11434/api/chat"
TIMEOUT = 300  # seconds; the first call loads the model and is slow


def chat(messages, temperature=TEMPERATURE, seed=None):
    """Send a list of {"role", "content"} messages. Returns text and token counts.
    seed: optional int passed to Ollama so a run can be repeated exactly (None = unseeded)."""
    options = {"temperature": temperature}
    if seed is not None:
        options["seed"] = seed
    response = requests.post(
        URL,
        json={
            "model": MODEL,
            "messages": messages,
            "stream": False,
            "options": options,
        },
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    return {
        "text": data["message"]["content"],
        "prompt_tokens": data.get("prompt_eval_count"),
        "completion_tokens": data.get("eval_count"),
    }
