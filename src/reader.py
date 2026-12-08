import hashlib
import json
import time
from pathlib import Path

from openai import OpenAI

SYSTEM_INSTRUCTION = (
    'As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding questions meticulously. '
    'Your response start after "Thought: ", where you will methodically break down the reasoning process, illustrating how you arrive at conclusions. '
    'Conclude with "Answer: " to present a concise, definitive response, devoid of additional elaborations.')


def load_demos(prompt_file):
    # same parsing as legacy parse_prompt(has_context=True)
    content = Path(prompt_file).read_text(encoding="utf-8")
    demos = []
    for part in content.split("# METADATA: ")[1:]:
        _, rest = part.split("\n", 1)
        sections = rest.strip().split("\n\nQ: ")
        question, thought_and_answer = sections[1].split("\nA: ")
        thought, answer = thought_and_answer.strip().split("So the answer is: ")
        demos.append({"document": sections[0].strip(), "question": question.strip(),
                      "thought": thought.strip(), "answer": answer.strip()})
    return demos


def build_messages(question, passages, demos):
    messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
    for d in demos:
        messages.append({"role": "user", "content": f'{d["document"]}\n\nQuestion: {d["question"]}\nThought: '})
        messages.append({"role": "assistant", "content": f'{d["thought"]}\nAnswer: {d["answer"]}'})
    user = "".join(f"Wikipedia Title: {p}\n\n" for p in passages)
    user += "Question: " + question + "\nThought: "
    messages.append({"role": "user", "content": user})
    return messages


def parse_answer(response):
    try:
        return response.split("Answer:")[1].strip(), True
    except IndexError:
        return response.strip(), False


class Reader:
    def __init__(self, model, base_url, cache_file, temperature=0.0, max_tokens=1024,
                 seed=0, context_window=4096, unload_every=0, ollama_host="http://localhost:11434"):
        self.client = OpenAI(base_url=base_url, api_key="ollama")
        self.model, self.temperature, self.max_tokens, self.seed = model, temperature, max_tokens, seed
        self.context_window = context_window
        # Ollama's prompt cache fills WSL's RAM; reload the model every N calls.
        # Reload time is logged separately, not in latency.
        self.unload_every, self.ollama_host = unload_every, ollama_host
        self.calls_since_load = 0
        self.reloads = []
        self.cache_file = Path(cache_file)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        if self.cache_file.exists():
            for line in self.cache_file.open(encoding="utf-8"):
                rec = json.loads(line)
                self.cache[rec["key"]] = rec

    def _key(self, messages):
        payload = json.dumps([self.model, self.temperature, self.max_tokens, self.seed, messages],
                             ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def answer(self, messages):
        key = self._key(messages)
        if key in self.cache:
            return {**self.cache[key], "from_cache": True}
        if self.unload_every and self.calls_since_load >= self.unload_every:
            t0 = time.perf_counter()
            unload_ollama_model(self.model, self.ollama_host)
            load_ollama_model(self.model, self.ollama_host)
            self.reloads.append(round(time.perf_counter() - t0, 3))
            self.calls_since_load = 0
        self.calls_since_load += 1
        t = time.perf_counter()
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature,
            max_tokens=self.max_tokens, seed=self.seed)
        latency = time.perf_counter() - t
        rec = {
            "key": key,
            "response": r.choices[0].message.content,
            "finish_reason": r.choices[0].finish_reason,
            "prompt_tokens": r.usage.prompt_tokens,
            "completion_tokens": r.usage.completion_tokens,
            "latency_s": round(latency, 4),
            # Ollama silently truncates prompts longer than the context window
            "possibly_truncated": r.usage.prompt_tokens >= self.context_window - 8,
        }
        with self.cache_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.cache[key] = rec
        return {**rec, "from_cache": False}


def load_ollama_model(model, host="http://localhost:11434"):
    import urllib.request
    body = json.dumps({"model": model, "keep_alive": "10m"}).encode()
    req = urllib.request.Request(f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    urllib.request.urlopen(req, timeout=300).read()
    return round(time.perf_counter() - t, 3)


def unload_ollama_model(model, host="http://localhost:11434"):
    import urllib.request
    body = json.dumps({"model": model, "keep_alive": 0}).encode()
    req = urllib.request.Request(f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=60).read()
