"""Time one serial Moltar HTTP block. Run against an isolated, stateless server."""
import argparse
import http.client
import json
import os
import re
import time


def measure(conn, token, message=None, stream=False, keep=False, ticket=False):
    headers = {"Connection": "keep-alive" if keep else "close"}
    if token:
        headers["Authorization"] = "Bearer " + token
    ticket_ns = None
    if message is None:
        method, path, body = "GET", "/api/status?ticket=1" if ticket else "/api/status", None
    else:
        method = "POST"
        path = "/api/chat/stream" if stream else "/api/chat"
        payload = {"message": message}
        if ticket:
            status = measure(conn, token, keep=keep, ticket=True)
            ticket_ns = status["complete_ns"]
            payload["ticket"] = status["reply"]["ticket"]
        body = json.dumps(payload).encode()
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
    first_text = None
    if stream and message is not None:
        pieces = []
        while True:
            line = r.readline()
            received = time.perf_counter_ns() - start
            if not line.endswith(b"\n"):
                raise ValueError("Missing terminal record")
            item = json.loads(line.decode("utf-8"))
            if item["type"] == "delta" and isinstance(item["text"], str) and item["text"]:
                if not times:
                    first_text = time.perf_counter_ns() - start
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
    complete = time.perf_counter_ns() - start
    if message is None and ticket and not re.fullmatch("[0-9a-f]{32}", reply.get("ticket", "")):
        raise ValueError("No valid chat ticket in status response")
    if message is not None and not stream and reply["response"]:
        first_text = complete
    # Keep the historical http_ns boundary. Complete includes client parsing on both paths.
    return dict(reply=reply, http_ns=end, headers_ns=head, delta_ns=times, reused=reused,
                complete_ns=complete, first_text_ns=first_text, ticket_ns=ticket_ns)


def main():
    from research.colbert.test_retrieval import FOLLOWUP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--keep-alive", action="store_true")
    parser.add_argument("--ticket", action="store_true", help="request a single-use ticket with status")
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
            timing = measure(conn, token, message, args.stream, args.keep_alive, args.ticket)
            if message is None:
                timing["reply"].pop("ticket", None)
            print(json.dumps(dict(message=message, **timing)), flush=True)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
