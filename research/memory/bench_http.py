"""Time one serial Moltar HTTP block. Run against an isolated, stateless server."""
import argparse
import http.client
import json
import os
import time


def measure(conn, token, message=None, stream=False, keep=False):
    headers = {"Connection": "keep-alive" if keep else "close"}
    if token:
        headers["Authorization"] = "Bearer " + token
    if message is None:
        method, path, body = "GET", "/api/status", None
    else:
        method = "POST"
        path = "/api/chat/stream" if stream else "/api/chat"
        body = json.dumps({"message": message}).encode()
        headers["Content-Type"] = "application/json"
    previous = conn.sock
    start = time.perf_counter_ns()
    conn.request(method, path, body, headers)
    reused = previous is not None and conn.sock is previous
    r = conn.getresponse()
    head = time.perf_counter_ns() - start
    if r.status != 200:
        raise RuntimeError((r.status, r.read()))
    times = []
    if stream and message is not None:
        pieces = []
        while True:
            line = r.readline()
            received = time.perf_counter_ns() - start
            if not line.endswith(b"\n"):
                raise ValueError("Missing terminal record")
            item = json.loads(line.decode("utf-8"))
            if item["type"] == "delta" and item["text"]:
                pieces.append(item["text"])
                times.append(received)
            elif item["type"] == "done":
                reply = item["result"]
                if r.read() or "".join(pieces) != reply["response"]:
                    raise ValueError("Stream disagrees with final response")
                break
            else:
                raise ValueError(item)
    else:
        data = r.read()
    end = time.perf_counter_ns() - start
    if not stream or message is None:
        reply = json.loads(data)
    return dict(reply=reply, http_ns=end, headers_ns=head, delta_ns=times, reused=reused)


def main():
    from research.colbert.test_retrieval import FOLLOWUP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--keep-alive", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--status-only", type=int, metavar="COUNT")
    args = parser.parse_args()
    token = os.environ.get("MOLTAR_TOKEN")
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=90)
    try:
        if args.status_only is not None:
            if args.status_only < 1:
                parser.error("COUNT must be positive")
            messages = [None] * args.status_only
        else:
            status = measure(conn, token)["reply"]
            if status["memory"] or status["rag_status"] != "enabled" or status["rag_chunks"] != 50:
                parser.error("Use --no-memory --rag with the 50-chunk benchmark index")
            messages = [q for _, q in FOLLOWUP[::3]]
            if args.reverse:
                messages.reverse()
        for message in messages:
            timing = measure(conn, token, message, args.stream, args.keep_alive)
            print(json.dumps(dict(message=message, **timing)), flush=True)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
