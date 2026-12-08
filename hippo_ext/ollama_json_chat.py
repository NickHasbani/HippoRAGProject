import ast
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from openai import OpenAI

MAX_RETRIES = 2
RETRY_TEMPERATURE = 0.5

# legacy task, by the start of its system message
TASK_BY_SYSTEM_PREFIX = {
    "Your task is to extract named entities from the given paragraph.": "ner_passage",
    "Your task is to construct an RDF": "openie",
    "You're a very effective entity extraction system.": "ner_query",
}

ROLE = {"system": "system", "human": "user", "ai": "assistant"}

_STATE = {"cache": None, "calls_since_load": 0}


def _cfg(name, default=None):
    v = os.environ.get(name, default)
    if v is None:
        raise RuntimeError(f"environment variable {name} must be set")
    return v


def detect_task(messages):
    first = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
    for prefix, task in TASK_BY_SYSTEM_PREFIX.items():
        if first.startswith(prefix):
            return task
    return "unknown"


def validate(task, content):
    # legacy parses with eval; literal_eval accepts the same literals
    try:
        obj = ast.literal_eval(content.strip())
    except Exception as e:
        return False, f"not a Python/JSON literal ({type(e).__name__})"
    if not isinstance(obj, dict):
        return False, "not a dict"
    if task in ("ner_passage", "ner_query"):
        ents = obj.get("named_entities")
        if not isinstance(ents, list):
            return False, "no 'named_entities' list"
        if not all(isinstance(e, str) for e in ents):
            return False, "non-string entity"
        return True, ""
    if task == "openie":
        triples = obj.get("triples")
        if not isinstance(triples, list):
            return False, "no 'triples' list"
        if not all(isinstance(t, list) for t in triples):
            return False, "a triple is not a list"
        return True, ""  # wrong-length triples are dropped by legacy later
    return True, ""


def _load_cache(path):
    cache = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            rec = json.loads(line)
            if "key" in rec:
                cache[rec["key"]] = rec
    return cache


def _append(path, rec):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _ollama_post(host, body, timeout):
    req = urllib.request.Request(f"{host}/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=timeout).read()


class OllamaJSONChat(ChatOpenAI):
    def invoke(self, input, config=None, **kwargs):
        host = _cfg("HIPPO_OLLAMA_HOST", "http://localhost:11434")
        model = _cfg("HIPPO_OLLAMA_MODEL", "llama3.1:8b")
        num_ctx = int(_cfg("HIPPO_NUM_CTX", "4096"))
        unload_every = int(_cfg("HIPPO_UNLOAD_EVERY", "10"))
        cache_path = Path(_cfg("HIPPO_LLM_CACHE"))
        if _STATE["cache"] is None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            _STATE["cache"] = _load_cache(cache_path)
        cache = _STATE["cache"]

        messages = [{"role": ROLE.get(m.type, m.type), "content": m.content} for m in input]
        task = detect_task(messages)
        base = {k: kwargs[k] for k in ("temperature", "max_tokens", "stop", "response_format") if k in kwargs}
        base.setdefault("temperature", 0)

        attempts, content, finish = [], "", None
        for attempt in range(MAX_RETRIES + 1):
            params = dict(base)
            if attempt > 0:
                params["temperature"] = RETRY_TEMPERATURE
                params["seed"] = attempt
            key = hashlib.sha256(json.dumps([model, num_ctx, messages, params], sort_keys=True,
                                            ensure_ascii=False).encode()).hexdigest()
            rec = cache.get(key)
            if rec is None:
                if unload_every and _STATE["calls_since_load"] >= unload_every:
                    t0 = time.perf_counter()
                    _ollama_post(host, {"model": model, "keep_alive": 0}, 60)
                    _ollama_post(host, {"model": model, "keep_alive": "10m"}, 300)
                    _append(cache_path, {"event": "reload", "seconds": round(time.perf_counter() - t0, 3)})
                    _STATE["calls_since_load"] = 0
                _STATE["calls_since_load"] += 1
                client = OpenAI(base_url=f"{host}/v1", api_key="ollama")
                t = time.perf_counter()
                r = client.chat.completions.create(model=model, messages=messages, **params)
                latency = time.perf_counter() - t
                content = r.choices[0].message.content or ""
                ok, reason = validate(task, content)
                rec = {"key": key, "task": task, "attempt": attempt, "params": params,
                       "content": content, "finish_reason": r.choices[0].finish_reason,
                       "prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens,
                       "latency_s": round(latency, 4), "valid": ok, "invalid_reason": reason,
                       "fills_context": r.usage.prompt_tokens + r.usage.completion_tokens >= num_ctx - 8}
                if task == "ner_query":
                    rec["question_message"] = messages[-1]["content"]
                _append(cache_path, rec)
                cache[key] = rec
            attempts.append(rec)
            content, finish = rec["content"], rec["finish_reason"]
            if rec["valid"]:
                break

        if not attempts[-1]["valid"] and task == "ner_passage":
            content = '{"named_entities": []}'
            _append(cache_path, {"event": "fallback_empty", "task": task, "first_key": attempts[0]["key"]})

        p = sum(a["prompt_tokens"] for a in attempts)
        c = sum(a["completion_tokens"] for a in attempts)
        return AIMessage(content=content, response_metadata={
            "token_usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c},
            "finish_reason": finish, "model_name": model, "attempts": len(attempts)})
