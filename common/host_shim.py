"""Stand-in for the Claude Science `host` object, so the coding harnesses run outside that platform.

The harnesses call host.llm(list_of_requests, max_concurrency=...) for the hosted free-text proposer and
host.reasoning_model() to pick the proposer model. This shim forwards those calls to any OpenAI-compatible
chat-completions endpoint (for example a local vLLM server, or a provider's API).

Usage, before exec(open('harness/runner3.py').read()):
    import sys; sys.path.insert(0, '../common'); from host_shim import host
Environment variables:
    SHIM_BASE_URL   e.g. http://localhost:8000/v1
    SHIM_API_KEY    optional bearer token (read from the environment; never commit it)
    PROPOSER_MODEL  model name passed to the endpoint
"""
import json, os, urllib.request
from concurrent.futures import ThreadPoolExecutor


class _Host:
    def reasoning_model(self):
        return os.environ["PROPOSER_MODEL"]

    def _one(self, req):
        body = {"model": req.get("model") or self.reasoning_model(),
                "messages": req["messages"] if "messages" in req else [{"role": "user", "content": req["prompt"]}],
                "max_tokens": req.get("max_tokens", 1024), "temperature": req.get("temperature", 1.0)}
        hdr = {"Content-Type": "application/json"}
        if os.environ.get("SHIM_API_KEY"):
            hdr["Authorization"] = "Bearer " + os.environ["SHIM_API_KEY"]
        url = os.environ.get("SHIM_BASE_URL", "http://localhost:8000/v1").rstrip("/") + "/chat/completions"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), hdr), timeout=600) as r:
                d = json.load(r)
            c = d["choices"][0]
            u = d.get("usage", {})
            return {"text": c["message"]["content"], "stop_reason": c.get("finish_reason"), "model": d.get("model"),
                    "usage": {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")}}
        except Exception as e:  # the harness treats rows with "error" as failures and retries them
            return {"error": str(e)[:500]}

    def llm(self, reqs, max_concurrency=8, **_):
        single = isinstance(reqs, (dict, str))
        reqs = [reqs] if single else reqs
        reqs = [{"prompt": r} if isinstance(r, str) else r for r in reqs]
        with ThreadPoolExecutor(max_concurrency) as ex:
            out = list(ex.map(self._one, reqs))
        return out[0] if single else out


host = _Host()
