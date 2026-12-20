"""One switch for every unit: offline (default) or live against LM Studio.

Offline: ScriptedLLM answers from a rule you pass in, so the notebook's asserts test the
plumbing (templates, parsing, retries) deterministically, with no network and no key.
Live (GENAI_LIVE=1): LiveLLM talks to an OpenAI-compatible server, LM Studio by default.
Asserts about model *quality* are only reported in live mode, never enforced.
"""
import json
import os
import urllib.request

LIVE = os.environ.get("GENAI_LIVE") == "1"
BASE_URL = os.environ.get("GENAI_BASE_URL", "http://localhost:1234/v1")
MODEL = os.environ.get("GENAI_MODEL", "")  # empty: use whatever LM Studio has loaded


class ScriptedLLM:
    """chat(messages) -> str, where `rule` is a function(messages) -> str (or a list of replies, used in order)."""

    def __init__(self, rule):
        self.rule = rule
        self.calls = []  # every messages list we were given, so notebooks can assert on prompts

    def chat(self, messages, temperature=0.0):
        self.calls.append(messages)
        if callable(self.rule):
            return self.rule(messages)
        return self.rule[min(len(self.calls) - 1, len(self.rule) - 1)]


class LiveLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages, temperature=0.0):
        self.calls.append(messages)
        body = json.dumps({"model": MODEL, "messages": messages, "temperature": temperature}).encode()
        req = urllib.request.Request(f"{BASE_URL}/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)["choices"][0]["message"]["content"]


def get_llm(rule):
    """Return LiveLLM when GENAI_LIVE=1, otherwise a ScriptedLLM driven by `rule`."""
    return LiveLLM() if LIVE else ScriptedLLM(rule)
