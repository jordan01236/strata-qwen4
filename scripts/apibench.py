import json, os, sys, time, random, urllib.request
URL, MODEL, KEY = sys.argv[1], sys.argv[2], os.environ.get("BENCH_KEY", "")
def run(q, mt, effort="low"):
    b = {"model": MODEL, "messages": [{"role": "user", "content": q}], "max_tokens": mt, "reasoning_effort": effort, "stream": True, "stream_options": {"include_usage": True}}
    h = {"Content-Type": "application/json", "Origin": URL}
    if KEY: h["Authorization"] = "Bearer " + KEY
    t0 = time.time(); first = None; usage = None; text = ""
    for line in urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), h), timeout=900):
        line = line.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]": continue
        d = json.loads(line[5:]); usage = d.get("usage") or usage
        for c in d.get("choices", []):
            dl = c.get("delta", {})
            if first is None and (dl.get("content") or dl.get("reasoning_content")): first = time.time()
            text += dl.get("content") or ""
    t1 = time.time(); return usage, t0, first, t1, text
for q in ["Write a Python class implementing a thread-safe bounded queue with put/get timeouts, with docstrings.",
          "Explain how vaccines train the immune system, in about 250 words.",
          "Write a JavaScript function that debounces another function, with JSDoc comments and an example."]:
    u, t0, f, t1, _ = run(q, 900); print(f"write: {u['completion_tokens']} tok at {u['completion_tokens']/(t1-f):.1f} tok/s  ({q[:30]}...)")
random.seed(1); w = "the river carried old boats past quiet towns while workers counted crates and sang about distant cities".split()
fl = " ".join(random.choice(w) for _ in range(38000)); fl = fl[:len(fl)//2] + " The secret code word is PELICAN-42. " + fl[len(fl)//2:]
u, t0, f, t1, txt = run("Read this text. What is the secret code word? Answer with only the code word.\n\n" + fl, 1500)
print(f"38K: read {u['prompt_tokens']/(f-t0):.0f} tok/s, write {u['completion_tokens']/(t1-f):.1f} tok/s, answer {txt.strip()[:20]!r}")
