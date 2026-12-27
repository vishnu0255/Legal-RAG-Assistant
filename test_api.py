"""Try the API from a terminal.

python test_api.py             -> no route sent, so the API should use basic
python test_api.py basic       -> basic route
python test_api.py agentic     -> agentic route
python test_api.py abc         -> should print a 422 error
python test_api.py agentic "Your own question"
"""
import json
import sys
import time

import requests

URL = "http://127.0.0.1:8000/query"
DEFAULT_QUESTION = "In the Shree Hanuman Cotton Mills case, which questions were argued before the Supreme Court?"

route = sys.argv[1] if len(sys.argv) > 1 else None
question = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_QUESTION

body = {"question": question}
if route:
    body["route"] = route

print(f"Route: {route or 'not sent (API default)'}\nQuestion: {question}\n")
start = time.perf_counter()

# stream=True reads events as they arrive
with requests.post(URL, json=body, stream=True, timeout=90) as response:
    print("Status:", response.status_code, "| Request id:", response.headers.get("X-Request-ID"))
    if response.status_code != 200:
        print(response.text)
        sys.exit(1)

    for line in response.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue

        data_str = line.removeprefix("data: ")
        if data_str == "[DONE]":
            break

        event = json.loads(data_str)
        elapsed = time.perf_counter() - start

        if event["type"] == "status":  # agentic only
            print(f"[{elapsed:5.1f}s] {event['message']}", flush=True)

        elif event["type"] == "sources":
            print(f"[{elapsed:5.1f}s] Sources: {len(event['sources'])}")
            for s in event["sources"]:
                print(f"  - {s['doc_id']}, page {s['page']}, chunk {s['chunk_index']}")

        elif event["type"] == "final_answer":
            if "decision" in event:  # agentic only
                print(f"[{elapsed:5.1f}s] Decision: {event['decision']}")
            print(f"\n\nFinal answer with sources:\n{event['content']}")

        elif event["type"] == "error":
            print(f"\nError: {event['detail']} (request id {event['request_id']})")

        elif event["type"] == "disclaimer":
            print(f"\nDisclaimer: {event['content']}")

        elif event["type"] == "token":
            print(event["content"], end="", flush=True)

print(f"\nTotal: {time.perf_counter() - start:.1f}s")