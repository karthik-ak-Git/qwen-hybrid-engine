"""Local OpenAI-compatible replay; report counts and latency only."""
import json
import time
import urllib.error
import urllib.request

url = "http://127.0.0.1:8080/v1/"


def get(endpoint):
    with urllib.request.urlopen(url + endpoint, timeout=10) as response:
        return json.load(response)


def chat(question, stream=False, limit=4):
    body = dict(model=model, temperature=0, stream=stream, max_tokens=limit,
                messages=[dict(role="system", content="Return only the requested number."),
                          dict(role="user", content=question)])
    request = urllib.request.Request(url+"chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=900) as response:
        if not stream:
            result = json.load(response)
            usage = result["usage"]
            print("seconds", time.monotonic()-start, usage, flush=True)
            assert usage["completion_tokens"] > 0
            assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
            return result["choices"][0]["message"]["content"].strip()
        text = ""
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                return text.strip()
            delta = json.loads(data)["choices"][0]["delta"].get("content") or ""
            if delta and not text:
                print("visible_ttft", time.monotonic()-start)
            text += delta
        raise ValueError("missing stream terminator")


model = get("models")["data"][0]["id"]
get("status")
try:
    chat("Reply 7", limit=1_000_000_000)
except urllib.error.HTTPError as error:
    assert error.code == 400
else:
    raise ValueError("overflow accepted")
first = chat("Reply 7")
second = chat("Reply 7", stream=True)
third = chat("Reply 9")
print("correct", first == second == "7", third == "9")
assert first == second == "7" and third == "9"
