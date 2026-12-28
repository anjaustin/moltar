"""Local, opt-in tests with the pinned LFM2-350M Q4_0 checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, ExitStack
import fcntl
import http.client
import json
import os
from pathlib import Path
import re
import select
import shutil
import socket
import struct
import subprocess as sp
import tempfile
from threading import Barrier

# A separate conversation, fixed before scoring. Report generated answers
# separately from the saved exchanges actually selected by the prompt builder.
FRESH = [
    ("Our parrot is named Juniper.", "What is our parrot called?", "Juniper"),
    ("The pottery class meets on Thursday.", "When is the pottery class?", "Thursday"),
    ("The upstairs office has green walls.", "What color are the office walls?", "green"),
    ("Marta lives in Lisbon.", "Where does Marta live?", "Lisbon"),
    ("The missing flashlight was in the pantry.", "Where was the flashlight found?", "pantry"),
    ("The guest room has yellow curtains.", "What color are the guest room curtains?", "yellow"),
    ("The cello lesson is on Tuesday.", "Which day is the cello lesson?", "Tuesday"),
    ("Our rabbit is named Pepper.", "What is our rabbit called?", "Pepper"),
]
UPDATES = ["Rowan", "Monday", "lavender", "Zurich", "shed", "violet", "Sunday", "Ginger"]


def continuing(cli, path, suffix):
    """Restart between rounds, retaining all questions, answers and edits."""
    facts, questions, targets = zip(*FRESH)
    prompts = [q + suffix for q in questions]
    cli(path, list(facts), context=2048)
    result = {}
    for phase in ("first", "repeat", "updated"):
        updated = phase == "updated"
        if updated:
            edits = ["Update: " + fact.replace(old, new)
                     for fact, old, new in zip(facts, targets, UPDATES)]
            cli(path, edits, context=2048)
        run = cli(path, prompts, context=2048)
        history = re.findall(r"history=([0-9,]*)", run.stderr)
        assert len(history) == len(prompts)
        replies = records(path)[-len(prompts):]
        rows = result[phase] = []
        for i, (message, answer) in enumerate(replies):
            assert message == prompts[i]
            target = (UPDATES if updated else targets)[i]
            source = i + (3 * len(facts) if updated else 0)
            hit = bool(re.search(r"\b" + re.escape(target) + r"\b", answer, re.I))
            rows.append(dict(question=message, history=history[i], target=target, answer=answer,
                             selected=history[i] == str(source), hit=hit))
            if updated:
                assert not re.search(r"\b" + re.escape(targets[i]) + r"\b", answer, re.I), rows[-1]
        assert all(row["selected"] for row in rows), rows
        assert all(row["hit"] for row in rows), rows
    return result


def records(path):
    data = path.read_bytes()
    magic, version, count = struct.unpack_from("<III", data)
    assert (magic, version) == (0x4D4F4C54, 3)
    off = 32 + 128 * count
    turns = []
    for _ in range(count):
        user, answer, valid = struct.unpack_from("<III", data, off)
        assert valid == 1
        off += 12
        turns.append((data[off:off+user].decode(), data[off+user:off+user+answer].decode()))
        off += user + answer
    assert off == len(data)
    return turns


def stream(conn, message, keep=True, error=None, ticket=None):
    body = {"message": message}
    if ticket is not None:
        body["ticket"] = ticket
    conn.request("POST", "/api/chat/stream", json.dumps(body),
                 {"Content-Type": "application/json", "Connection": "keep-alive" if keep else "close"})
    r = conn.getresponse()
    assert r.status == 200 and r.headers.get_content_type() == "application/x-ndjson"
    assert r.chunked == keep and r.will_close != keep
    answer = []
    while True:
        line = r.readline()
        assert line.endswith(b"\n"), "missing terminal record"
        record = json.loads(line.decode("utf-8"))
        if record["type"] != "delta":
            break
        assert record["text"]
        answer.append(record["text"])
    assert not r.read()
    if error:
        assert answer and record["type"] == "error" and record["status"] == error
        assert record["error"] and record["stored"] is False
        return
    assert record["type"] == "done" and "".join(answer) == record["result"]["response"]
    if "departure" in record["result"]:
        assert len(answer) == 1
    return record["result"]


def check_browser(server, tmp):
    """Opt-in: exercise the embedded page against the same disposable servers."""
    from playwright.sync_api import sync_playwright

    question = "What is the capital of France?"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        index = tmp/"browser-index"
        index.mkdir()
        with server(tmp/"browser-busy", "--rag", "--rag-index", index) as api:
            page = browser.new_page()
            with (index/".ingest.lock").open("wb") as writer:
                fcntl.flock(writer, fcntl.LOCK_EX)
                page.goto(api.url)
                page.wait_for_function("document.querySelector('#status').textContent.endsWith('RAG: busy')")
            page.evaluate("refreshStatus()")
            assert page.locator("#status").text_content() == "Turns: 0 | RAG: empty"
            page.close()
        for fallback in (None, "ReadableStream", "TextDecoder"):
            path = tmp/("web-" + (fallback or "stream"))
            with server(path, "--no-rag") as api:
                page = browser.new_page()
                if fallback:
                    page.add_init_script(f"window.{fallback}=undefined")
                page.goto(api.url)
                page.wait_for_function("document.querySelector('#status').textContent.startsWith('Turns: 0 ')")
                # Deterministically withhold a committed response and replay
                # the POST before returning any headers to the application.
                page.evaluate("""() => {
                    const request=window.fetch;
                    window.attempts=[];
                    window.fetch=async (path, options)=>{
                        if (!path.startsWith('/api/chat')) return request(path,options);
                        if (!attempts.length) {
                            const first=await request(path,options);
                            await first.arrayBuffer();
                            attempts.push([path,first.status]);
                        }
                        const r=await request(path,options);
                        attempts.push([path,r.status]);
                        return r;
                    };
                }""")
                page.fill("#msg-input", question)
                page.press("#msg-input", "Enter")
                page.wait_for_function("document.querySelector('#status').textContent.startsWith('Turns: 1 ')")
                assert not page.locator(".bot").count()
                assert "Check the turn count" in page.locator("#chat > div").last.text_content()
                # Hold a status response from turn one until turn two is visible.
                page.evaluate("""() => {
                    const request=window.fetch;
                    window.fetch=async (...args)=>{
                        window.fetch=request;
                        const r=await request(...args);
                        await new Promise(resolve=>window.releaseStatus=resolve);
                        return r;
                    };
                    window.oldStatus=refreshStatus();
                }""")
                page.wait_for_function("typeof window.releaseStatus==='function'")
                page.fill("#msg-input", question)
                page.press("#msg-input", "Enter")
                page.wait_for_function("document.querySelector('#status').textContent.startsWith('Turns: 2 ')")
                page.evaluate("() => { releaseStatus(); return oldStatus; }")
                assert page.locator("#status").text_content().startswith("Turns: 2 ")
                route = "/api/chat" if fallback else "/api/chat/stream"
                assert page.evaluate("attempts") == [[route, code] for code in (200, 409, 200)]
                answer = page.locator(".bot").text_content()
                # Corrupt the next reply, keeping the final and provisional
                # text identical. Never publish the partial bubble as final.
                failures = page.evaluate("""async () => {
                    const fetchStatus=window.fetch;
                    const valid={response:'partial',turn:3,stored:true,finish_reason:'stop',
                        prompt_tokens:64,passages:0,passage_ids:[],history_turns:0,history_ids:[]};
                    const errors=[];
                    for(const fields of [{stored:null},{prompt_tokens:0},{finish_reason:'abstain'},{finish_reason:'length'},
                            {turn:257},{history_turns:1,history_ids:[2]},
                            {passages:2,passage_ids:[1,1]},{prompt_tokens:131072},
                            {response:'🌲'.repeat(16384)},{response:'\\ud800'},'utf8',
                            {error:'failed',status:500},'duplicate','partial','busy','badError',
                            {departure:'guess'},{departure:'verified',evidence:{mode:'shadow',decision:'bypass',candidates:[]}},
                            {verification:{mode:'strict',decision:'keep',reason:'supported',passage_ids:[],history_ids:[]}},
                            {verification:{mode:'shadow',decision:'defer',reason:'source',passage_ids:[1],history_ids:[]}},
                            {verification:{mode:'strict',decision:'keep',reason:'conflict',passage_ids:[],history_ids:[]}},
                            {evidence:{mode:'shadow',decision:'select',candidates:[[0,1]]}},
                            {evidence:{mode:'guarded',decision:'select',candidates:[[0,1],[0,2]]}}]){
                        window.fetch=(path,options)=>{
                            if (!path.startsWith('/api/chat')) return fetchStatus(path,options);
                            if(fields==='busy'||fields==='badError')return Promise.resolve(
                                new Response(JSON.stringify({error:fields==='busy'?'busy':{}}),{status:503}));
                            const result=typeof fields==='string'?valid:{...valid,...fields};
                            const rows=[{type:'delta',text:result.response},{type:'done',result}];
                            let body=path.endsWith('/stream') ?
                                rows.map(row=>JSON.stringify(row)+'\\n').join('') : JSON.stringify(result);
                            if(fields==='duplicate')body=body.replace('"turn":3','"t\\\\u0075rn":0,"turn":3');
                            const bytes=new TextEncoder().encode(body);
                            if(fields==='utf8')bytes[body.indexOf('partial')]=255;
                            return Promise.resolve(new Response(bytes,{status:fields==='partial'?206:200}));
                        };
                        input.value='Malformed reply fixture';
                        await send();
                        errors.push(chat.lastElementChild.textContent);
                    }
                    return errors;
                }""")
                assert all("Check the turn count" in text for text in failures), failures
                assert page.locator(".bot").all_text_contents() == [answer]
                # Escaped punctuation inside an answer must not count as a field.
                literal = '🌲: "turn":1, \\\\ "turn":2'
                assert page.evaluate("s=>parseRecord(JSON.stringify({response:s})).response", literal) == literal
                if not fallback:
                    rejected = page.evaluate("""async () => {
                        const result={response:'',turn:0,stored:false,finish_reason:'stop',
                            prompt_tokens:64,passages:0,passage_ids:[],history_turns:0,history_ids:[]};
                        for(const line of ['{"type":"error","type":"done","result":'+JSON.stringify(result)+'}',
                            JSON.stringify({type:'done',result,stored:false,error:'failed'})]){
                            try{await showReply(new Response(line+'\\n'),document.createElement('div'));return false;}
                            catch(e){}
                        }
                        return true;
                    }""")
                    assert rejected
                    # Enforce the byte limit before showing provisional text.
                    pending = page.evaluate("""async () => {
                        const bubble=document.createElement('div');
                        const rows=['a','🌲'.repeat(16384)].map(text=>JSON.stringify({type:'delta',text}));
                        try { await showReply(new Response(rows.join('\\n')+'\\n'),bubble); }
                        catch(e) { return [e.message,bubble.textContent]; }
                    }""")
                    assert pending == ["Oversized reply", "a"]
                page.close()
            saved = records(path)
            assert [q for q, _ in saved] == [question, question] and saved[-1][1] == answer
        with server(tmp/"web-departure", "--no-rag") as api:
            page = browser.new_page()
            page.goto(api.url)
            page.fill("#msg-input", "Bus 104 had 18:24 replaced by 19:24. When does bus 104 leave?")
            page.press("#msg-input", "Enter")
            page.wait_for_function("document.querySelector('#status').textContent.startsWith('Turns: 1 ')")
            assert page.locator(".bot").all_text_contents() == ["Bus 104 leaves at 19:24."]
            page.close()
        browser.close()
    return "stream and JSON replay rejected; repeated message saved; stale status ignored"


def check_counts(server, tmp, env, tools, model):
    """Check the total separately from the ranking and the individual groups."""
    colbert = Path(__file__).resolve().parents[1]/"colbert"
    base = Path(env["MOLTAR_RAG_BASE"])
    question = "How many cores does the Dimensity 930 have?"
    report = {}
    for corpus in ("knowledge", "demo"):
        index = tmp/corpus
        for source in sorted((colbert/corpus).glob("*.txt")):
            sp.run([base/"moltar_rag_native", "ingest", source, index, "native",
                    base/"LFM2-ColBERT-350M-Q4_0.gguf"], env=env, check=True,
                   capture_output=True, timeout=120)
        options = ["--no-memory", "--rag", "--rag-index", index]
        with server(tmp/"counts", *options, context=3072) as api:
            total = api("chat", {"message": question})
            assert len(total["passage_ids"]) == 5
            assert total["passage_ids"][0] == (17 if corpus == "knowledge" else 4)
            assert re.search(r"\b(8|eight) (CPU )?cores\b", total["response"]), total
            assert not re.search(r"\b(6|six) (CPU )?cores\b", total["response"]), total
            ticket = api("status?ticket=1")["ticket"]
            assert stream(api.connect(), question, keep=False, ticket=ticket) == total
            answers = [total["response"]]
            for alternative in (question.replace("have?", "have in total?"),
                                question.replace("cores", "CPU cores")):
                reply = api("chat", {"message": alternative})["response"]
                assert re.search(r"\b(8|eight) (CPU )?cores\b", reply), reply
                answers.append(reply)
            for kind, value in (("Cortex-A55", "6|six"), ("Cortex-A78", "2|two")):
                q = f"How many {kind} cores does the Dimensity 930 have?"
                reply = api("chat", {"message": q})["response"]
                assert re.search(rf"\b({value}) {kind} cores\b", reply), reply
                answers.append(reply)
            report[corpus] = answers
        with server(tmp/"counts", *options, "--evidence", "guarded") as api:
            reply = api("chat", {"message": question})
            assert reply["response"] == "UNKNOWN" and reply["finish_reason"] == "abstain"
        if corpus == "knowledge":
            # Save a reply with only enough room for the passages. With
            # room for that whole exchange but no extra space, the derived
            # count must still be able to replace it in the new prompt.
            path = tmp/"tight-repeat"
            rag = ["--rag", "--rag-index", index]
            with server(path, *rag, context=1024, prompt_room=638) as api:
                old = api("chat", {"message": question})
                assert old["prompt_tokens"] == 638
            with server(path, *rag, context=1024, prompt_room=677) as api:
                corrected = stream(api.connect(), question, keep=False)
                assert not corrected["history_ids"]
                assert corrected["passage_ids"] == old["passage_ids"] == total["passage_ids"]
                assert corrected["prompt_tokens"] == total["prompt_tokens"]
                assert corrected["response"] == total["response"]
            assert records(path) == [(question, r["response"]) for r in (old, corrected)]
    # A different total, no processor name and no units shared with the phone.
    opts = ["--rag", "--rag-index", tmp/"switches"]
    message = "How many switches does the Atlas board have?"
    with server(tmp/"board", *opts) as api:
        api("ingest", {"text": "The Atlas board combines 6x blue switches with 4x green switches."})
        reply = api("chat", {"message": message})
        assert re.search(r"\b(10|ten) switches\b", reply["response"]), reply
        report["switches"] = reply["response"]
        assert api("save", {})["turns"] == 1
    with server(tmp/"board", *opts) as api:
        again = api("chat", {"message": message})
        assert again["response"] == reply["response"] and not again["history_ids"]
    assert records(tmp/"board") == [(message, reply["response"])] * 2
    # If the optional total doesn't fit, keep the passage.
    limit = reply["prompt_tokens"] - 1
    with server(tmp/"budget", *opts, "--no-memory", context=512, prompt_room=limit) as api:
        limited = api("chat", {"message": message})
        assert limited["prompt_tokens"] <= limit and limited["passage_ids"] == [0]
    # At the pinned tokenizer's original exact fit, retain the short note
    # even when there is no room to show both operands.
    opts = ["--rag", "--no-memory", "--rag-index", tmp/"pins"]
    message = "How many pins does the Juno have?"
    with server(tmp/"equation", *opts, context=512) as api:
        api("ingest", {"text": "The Juno combines 3 red pins with 7 blue pins."})
        api("ingest", {"text": "There are 12 doors on the shelf."})
        equation = api("chat", {"message": message})
        assert equation["passages"] == 2 and equation["prompt_tokens"] > 111
    with server(tmp/"equation", *opts, "--no-answer-notes", context=512) as api:
        assert api("chat", {"message": message}) == equation
    for limit in (110, 111):
        with server(tmp/"compact", *opts, context=512, prompt_room=limit) as api:
            reply = api("chat", {"message": message})
            assert reply["passage_ids"] == equation["passage_ids"]
            assert reply["prompt_tokens"] == (111 if limit == 111 else 105)
    # The count note is optional. Check what actually reaches ordinary chat
    # when a subset or an explicit inventory prevents that addition.
    for name, question, docs, expected in (
        ("subset", "How many switches does the Atlas board have?",
         ["The Atlas board combines twenty red switches with five illuminated switches.",
          "Every illuminated switch is red."], "The Atlas board has 20 switches."),
        ("stated", "How many switches does the Atlas board have?",
         ["The Atlas board combines twenty red switches with five green switches.",
          "The total number of switches is 27."], "The Atlas board has 27 switches in total."),
        ("mixed", "How many switches does the Atlas board have?",
         ["The Atlas board combines twenty red switches with five illuminated switches.",
          "The total number of switches is 27."], "The Atlas board has 27 switches in total."),
        ("inventory", "How many pins does the Nimbus have in total?",
         ["The console has a Nimbus module with three black pins at 1.4V and four green pins.",
          "Nimbus is a module with 12 pins in total. It combines 3x black at 1.4V with 4x green at 2.1V."],
         "The Nimbus module has 12 pins in total."),
    ):
        with server(tmp/name, "--no-memory", "--rag-index", tmp/(name+"-index")) as api:
            for doc in docs:
                api("ingest", {"text": doc})
            result = api("chat", {"message": question})
            assert sorted(result["passage_ids"]) == [0, 1] and result["response"] == expected, result
            assert stream(api.connect(), question, keep=False) == result
            report[name] = result["response"]
    # A disputed sum must stay disputed on a repeat. With only enough
    # space for the original prompt, keep both complete ranked passages.
    msg = "How many tiles does the Oriel have?"
    opts = ["--rag-index", tmp/"tile-index", "-t", "2"]
    path = tmp/"tile-session"
    with server(path, *opts, context=3072) as api:
        api("ingest", {"text": "The Oriel combines 4 tan tiles with 2 gray tiles."})
        api("ingest", {"text": "oriel: 20 tiles."})
        result = api("chat", {"message": msg})
        assert result["response"] == '"Conflicting totals: 6 and 20 tiles."', result
        assert result["finish_reason"] == "stop" and "verification" not in result
        assert sorted(result["passage_ids"]) == [0, 1]
    first = path.read_bytes()
    cli = tmp/"tile-cli"
    output = sp.run([tools/"moltar-agent", model, *opts, "-c", "3072", "--session", cli, "--prompt", msg],
                    capture_output=True, env=env, check=True, timeout=90)
    assert output.stdout == (result["response"]+"\n").encode() and cli.read_bytes() == first
    with server(tmp/"tile-shadow", *opts, "--verify", "shadow", context=3072) as api:
        shadow = stream(api.connect(), msg, keep=False)
        assert shadow.pop("verification")["mode"] == "shadow" and shadow == result
    assert (tmp/"tile-shadow").read_bytes() == first
    with server(path, *opts, context=3072) as api:
        again = stream(api.connect(), msg, keep=False)
        assert again == dict(result, turn=2)
    assert records(path) == [(msg, result["response"])] * 2
    with server(tmp/"tile-all", *opts, "--answer-notes", context=3072) as api:
        assert api("chat", {"message": msg}) == result
    assert (tmp/"tile-all").read_bytes() == first
    with server(tmp/"tile-off", *opts, "--no-answer-notes", "--no-memory", context=3072) as api:
        ordinary = api("chat", {"message": msg})
        assert ordinary["prompt_tokens"] < result["prompt_tokens"] and ordinary["passage_ids"] == result["passage_ids"]
        assert ordinary["response"] != result["response"]
    output = sp.run([tools/"moltar-agent", model, *opts, "--no-answer-notes", "--no-memory", "--prompt", msg],
                    capture_output=True, env=env, check=True, timeout=90)
    assert output.stdout == (ordinary["response"] + "\n").encode()
    for room in (result["prompt_tokens"]-1, result["prompt_tokens"]):
        with server(tmp/"tile-limit", *opts, "--no-memory", context=512, prompt_room=room) as api:
            limited = api("chat", {"message": msg})
            assert limited["passage_ids"] == result["passage_ids"]
            if room == result["prompt_tokens"]:
                assert limited["prompt_tokens"] == room and limited["response"] == result["response"]
            else:
                assert limited == ordinary
    # The first list and a note would fit, but the next passage would
    # be missing. The prompt must remain unchanged in that case.
    opts = ["--rag-index", tmp/"partial-list", "--no-memory", "-t", "2"]
    with server(tmp/"partial", *opts) as api:
        api("ingest", {"text": "The Oriel combines 6 fitted tiles with 3 optional tiles."})
        api("ingest", {"text": "Archive: " + "old work orders and plans. " * 35})
    for flags in ([], ["--no-answer-notes"], ["--answer-notes"]):
        with server(tmp/"partial", *opts, *flags, context=512, prompt_room=150) as api:
            limited = api("chat", {"message": msg})
            assert limited["passage_ids"] == [0]
            if not flags:
                reference = limited
            else:
                assert limited == reference
    report["disputed"] = result["response"]
    return report


def stress_session(server, path):
    """Fill a live session with competing ticket pairs. Check each snapshot and restart."""
    expected = []
    busy = reused = 0
    with server(path, "--no-rag") as api, ThreadPoolExecutor(16) as pool:
        for wave in range(33):
            barrier = Barrier(16, timeout=15)

            def submit(i):
                key = i // 2
                message = f"Item {8 * wave + key}: 木 🔵"
                body = json.dumps({"message": message, "ticket": tickets[key]})
                conn = connections[i]
                barrier.wait()
                # At capacity the server can send 503 before reading the
                # body. Require the actual rejection even if writing failed.
                write_failed = False
                try:
                    conn.request("POST", "/api/chat/stream" if i % 2 else "/api/chat", body)
                except (BrokenPipeError, ConnectionResetError):
                    write_failed = True
                reply = conn.getresponse()
                data = reply.read()
                if reply.status == 503:
                    assert json.loads(data) == {"error": "busy"}
                    return 503
                assert not write_failed
                if reply.status == 409:
                    error = json.loads(data)["error"]
                    assert "expired" in error or (wave == 32 and "full" in error)
                    return 409
                assert reply.status == 200, (wave, i, reply.status)
                if i % 2:
                    *deltas, last = map(json.loads, data.splitlines())
                    assert last["type"] == "done" and all(d["type"] == "delta" for d in deltas)
                    result = last["result"]
                    assert "".join(d["text"] for d in deltas) == result["response"]
                else:
                    result = json.loads(data)
                assert result["stored"]
                return result["turn"], message, result["response"]

            # Request all eight persistent slots. The server can decline
            # reuse while previous workers are closing. Each accepted socket
            # races a new connection on the other route.
            with ExitStack() as sockets:
                connections = [sockets.enter_context(closing(api.connect())) for _ in range(16)]
                tickets = []
                for conn in connections[wave % 2::2]:
                    conn.request("GET", "/api/status?ticket=1", headers={"Connection": "keep-alive"})
                    reply = conn.getresponse()
                    assert reply.status == 200, (wave, len(tickets), reply.status)
                    tickets.append(json.loads(reply.read())["ticket"])
                    reused += int(conn.sock is not None)
                assert len(set(tickets)) == 8
                results = list(pool.map(submit, range(16)))
            assert 409 in results, results
            busy += results.count(503)
            wins = sorted(x for x in results if isinstance(x, tuple))
            count = 8 if wave < 32 else 0
            assert len(wins) == len({message for _, message, _ in wins}) == count
            for turn, message, answer in wins:
                assert turn == len(expected) + 1
                expected.append((message, answer))
            if wins:
                api("load", {}, 409)
            assert api("save", {})["turns"] == len(expected)
            assert records(path) == expected
            pending = api("status?ticket=1")["ticket"]
            assert api("load", {})["turns"] == len(expected)
            assert "expired" in api("chat", {"message": "old", "ticket": pending}, 409)["error"]
        stale = api("status?ticket=1")["ticket"]
    snapshot = path.read_bytes()
    with server(path, "--no-rag") as api:
        assert api("status")["turns"] == 256
        assert "expired" in api("chat", {"message": "old", "ticket": stale}, 409)["error"]
        assert "full" in api("chat/stream", {"message": "new"}, 409)["error"]
    assert path.read_bytes() == snapshot
    assert reused > 0
    return {"requests": 528, "turns": len(expected), "conflicts": 528 - len(expected) - busy,
            "busy": busy, "reused": reused, "snapshots": 33, "restart": True}


def busy_requests(server, tmp):
    """An outstanding ranker request must not serialize status/save behind flock."""
    # Ingestion appends a document. The later ranker replacement test
    # must still see the original index and reproduce its exact reply.
    index = shutil.copytree(tmp/"price-index", tmp/"pending-index")
    signal = tmp/"waiting"
    os.mkfifo(signal)
    try:
        for mode in ("worker", "query", "ingest"):
            path = tmp/("pending-" + mode)
            flags = ["--rag-per-query"] if mode == "query" else []
            with server(path, "--no-rag", "--rag-index", index, *flags) as api, \
                    ThreadPoolExecutor(3) as pool, (index/".ingest.lock").open("rb") as writer:
                first = api("chat", {"message": "Hello!"})
                assert api("rag", {"enabled": True})["rag"]
                fd = os.open(signal, os.O_RDWR | os.O_NONBLOCK)
                fcntl.flock(writer, fcntl.LOCK_EX)
                try:
                    if mode == "ingest":
                        pending = pool.submit(api, "ingest", {"text": "The orchard is open."})
                    else:
                        pending = pool.submit(api, "chat", {"message": "How much is the red pass?"})
                    assert select.select([fd], [], [], 10)[0] and os.read(fd, 32) == mode.encode()
                    status = pool.submit(api, "status?ticket=1")
                    save = pool.submit(api, "save", {})
                    state = status.result(timeout=5)
                    assert state["rag_status"] == "busy" and state["turns"] == 1 and state["ticket"]
                    assert save.result(timeout=5) == {"success": True, "turns": 1}
                    assert not pending.done() and records(path) == [("Hello!", first["response"])]
                finally:
                    fcntl.flock(writer, fcntl.LOCK_UN)
                    os.close(fd)
                result = pending.result(timeout=60)
                state = api("status")
                assert state["rag_status"] == "enabled"
                if mode == "ingest":
                    assert result["success"] and state["turns"] == 1 and not state["dirty"]
                else:
                    assert result["turn"] == state["turns"] == 2 and state["dirty"]
                    assert api("save", {})["turns"] == 2
                    assert records(path)[1][1] == result["response"]
    finally:
        signal.unlink()


def check_departures(server, tmp, tools, model, env):
    question = "When does bus 104 leave now?"
    notice = "Bus 104 had 18:24 replaced by 19:24."
    prompt = notice + " " + question
    expected = "Bus 104 leaves at 19:24."
    saved, cli = tmp/"departures", tmp/"departures-cli"
    with server(saved, "--no-rag") as api:
        first = api("chat", {"message": prompt})
        assert api("save", {})["turns"] == 1
        snapshot = saved.read_bytes()
        assert api("load", {})["turns"] == 1
        repeat = stream(api.connect(), question, keep=False)
        assert repeat["history_ids"] == [0]
        assert api("save", {})["turns"] == 2
    for message, reply, data in ((prompt, first, snapshot), (question, repeat, saved.read_bytes())):
        assert reply["response"] == expected and reply["departure"] == "verified"
        assert reply["stored"] and reply["finish_reason"] == "stop" and not reply["passage_ids"]
        cmd = [tools/"moltar-agent", model, "--no-rag", "--session", cli, "--prompt", message]
        result = sp.run(cmd, env=env, capture_output=True, check=True, timeout=90)
        assert result.stdout == (expected+"\n").encode() and b"departure=verified\n" in result.stderr
        assert cli.read_bytes() == data
    assert records(saved) == [(prompt, expected), (question, expected)]

    with server(tmp/"bus-history", "--no-rag") as api:
        api("chat", {"message": notice})
        short = stream(api.connect(), question+" Answer only HH:MM.", keep=False)
        assert short["history_ids"] == [0] and short["response"] == "19:24"
        reversed_notice = "Bus 104 departs at 18:24 and no longer leaves at 19:24."
        change = api("chat", {"message": reversed_notice+" "+question})
        assert change["departure"] == "withdrawal" and change["response"] == "Bus 104 leaves at 18:24."
    with server(tmp/"bus-plain", "--no-rag", "--no-memory", "--no-departure-recovery") as api:
        plain = api("chat", {"message": prompt})
        assert "departure" not in plain and plain["prompt_tokens"] == first["prompt_tokens"]
    cmd = [tools/"moltar-agent", model, "-t", "3", "-c", "4096", "--no-rag",
           "--no-departure-recovery", "--prompt", prompt]
    run = sp.run(cmd, env=env, capture_output=True, check=True, timeout=90)
    assert run.stdout == (plain["response"]+"\n").encode() and b"departure=" not in run.stderr
    for flag, mode in (("--verify", "shadow"), ("--verify", "strict"), ("--evidence", "shadow")):
        with server(tmp/"bus-modes", "--no-rag", "--no-memory", flag, mode) as api:
            result = api("chat", {"message": prompt})
            assert "departure" not in result
            if mode == "shadow":
                assert result["response"] == plain["response"]
    if env.get("MOLTAR_RAG_BASE"):
        opts = ["--no-memory", "--rag-index", tmp/"bus-index"]
        with server(tmp/"bus-rag", *opts) as api:
            api("ingest", {"text": "Bus 104 has shifted from 18:24 to 19:24."})
            hit = api("chat", {"message": question})
            assert hit["passage_ids"] == [0] and hit["departure"] == "consensus"
            assert hit["response"] == expected and not hit["stored"]
            assert stream(api.connect(), question, keep=False) == hit
        with server(tmp/"bus-old", *opts, "--no-departure-recovery") as api:
            prior = api("chat", {"message": question})
            assert "departure" not in prior and prior["passage_ids"] == hit["passage_ids"]
            assert prior["prompt_tokens"] == hit["prompt_tokens"]
        with server(tmp/"bus-ambiguous", *opts) as api:
            api("ingest", {"text": "Bus 104 leaves at 18:24."})
            conflict = stream(api.connect(), question+" Answer only HH:MM.", keep=False)
            assert conflict["departure"] == "ambiguous" and conflict["response"] == "ABSTAIN"
            for bus in range(200, 204):
                api("ingest", {"text": f"Bus {bus} leaves at 13:01."})
            missing = api("chat", {"message": question})
            assert missing["passages"] == 5 and missing["departure"] == "incomplete"
            assert ":" not in missing["response"]
    return "CLI, JSON, stream, reload, opt-out and explicit modes; checked saved bytes"


def check_verified_delivery(server, tmp, tools, model, env):
    """Check complete answers, citations and saved bytes across both frontends."""
    unsupported = "I can't verify the wording of the evidence."
    partition = "The red and tall groups cover all hats at the Hall. The groups are disjoint."
    cases = [
        ("How many distinct companies signed at least one of the two logs?",
         ["The ridge log has 15 distinct companies. The lake log has 9 distinct companies.",
          "The same 3 people signed both logs; nobody else signed twice."], "source", unsupported),
        ("How many different teams worked either shift?",
         ["Ten teams worked the early shift and eight worked the late shift.",
          "No one worked both shifts."], "source", unsupported),
        ("How many red hats does the Hall have?",
         ["The Hall has 3 hats in total. The Hall has 2 red hats and 2 tall hats.", partition],
         "conflict", "The reports conflict about the total number of hats. The Hall has 2 red hats."),
        ("How many red hats does the Hall have?",
         ["The Hall has 2 red hats and 2 tall hats.", partition,
          "Correction for the Hall: both counts are obsolete. The final total is 8, including 3 that are tall."],
         "supported", "The Hall has 5 red hats."),
        ("What time does bus Q leave? Also give the fare.", ["Bus Q leaves at 14:17."],
         "missing", "Bus Q leaves at 14:17. The fare is missing from the evidence."),
    ]
    for i, (question, docs, reason, expected) in enumerate(cases):
        saved, cli = tmp/f"verified-{i}", tmp/f"verified-cli-{i}"
        options = ["--verify", "strict", "--rag-index", tmp/f"verified-index-{i}"]
        with server(saved, *options) as api:
            for text in docs:
                api("ingest", {"text": text})
            first = api("chat", {"message": question})
            assert api("save", {})["turns"] == 1
            snapshot = saved.read_bytes()
            assert api("load", {})["turns"] == 1
            repeat = stream(api.connect(), question, keep=False)
            assert api("save", {})["turns"] == 2
        for reply, data in ((first, snapshot), (repeat, saved.read_bytes())):
            assert reply["response"] == expected and reply["finish_reason"] == "stop", reply
            check = reply["verification"]
            assert check["reason"] == reason and not check["history_ids"], check
            assert sorted(reply["passage_ids"]) == list(range(len(docs)))
            assert check["passage_ids"] == ([] if reason == "source" else reply["passage_ids"])
            command = [tools/"moltar-agent", model, "-t", "3", "-c", "4096",
                       *options, "--session", cli, "--prompt", question]
            result = sp.run(command, env=env, capture_output=True, check=True, timeout=90)
            assert result.stdout == (expected + "\n").encode()
            assert json.loads(result.stderr.split(b"[moltar] verification=")[1].splitlines()[0]) == check
            assert cli.read_bytes() == data
        assert records(saved) == [(question, expected)] * 2
    return len(cases)


def exercise(tools, model, tmp, full=None, browser=False, stress=False):
    env = dict(os.environ, TMPDIR=str(tmp))
    env.pop("MOLTAR_TOKEN", None)
    env.pop("TEST_LATE_FAILURE", None)
    env.pop("TEST_PROMPT_ROOM", None)
    env.pop("TEST_BYTE_CASE", None)
    opts = [model, "-t", "3", "--rag-index", tmp/"index"]
    report = {}

    def cli(file, lines, *, context=4096, success=True):
        cmd = [tools/"moltar-agent", *opts, "-c", str(context), "--session", file]
        r = sp.run(cmd, input="\n".join(lines + ["quit", ""]), capture_output=True,
                   text=True, errors="replace", timeout=120, env=env)
        assert r.returncode == (0 if success else 1), r.stderr[-1000:]
        return r

    invalid = (["-c", "511"], ["-c", "131073"], ["-t", "0"],
               ["-t", "4294967298"], ["--temp", "nan"], ["--temp", "0.4abc"],
               ["--top-p", "0.92%"], ["--top-k", ""], ["-c", "4096.5"])
    for tool in ("moltar-agent", "moltar-server"):
        r = sp.run([tools/tool, tmp/"missing.gguf", "-n", "96"], capture_output=True, timeout=10, env=env)
        assert r.returncode == 1 and (b"Usage:" in r.stderr or b"Unknown option: -n" in r.stderr)
        for flags in (["--evidence"], ["--evidence", "yes"], ["--verify"], ["--verify", "yes"],
                      ["--verify", "strict", "--evidence", "shadow"]):
            r = sp.run([tools/tool, tmp/"missing.gguf", *flags], capture_output=True, timeout=10, env=env)
            assert r.returncode == 1 and flags[0].encode() in r.stderr, (tool, flags)
        for opt in invalid:
            r = sp.run([tools/tool, tmp/"missing.gguf", *opt], capture_output=True, timeout=10, env=env)
            assert r.returncode == 1 and b"Invalid inference settings" in r.stderr, (tool, opt)
    r = sp.run([tools/"moltar-server", tmp/"missing.gguf", "-p", "8080abc"],
               capture_output=True, timeout=10, env=env)
    assert r.returncode == 1 and b"invalid port" in r.stderr
    report["invalid_settings"] = 2 * (len(invalid) + 6) + 1

    @contextmanager
    def server(file, *extra, context=4096, binary="moltar-server", status=0, prompt_room=None, byte_case=None):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server_env = env.copy()
        if prompt_room is not None:
            binary = "test_interrupted"
            server_env["TEST_PROMPT_ROOM"] = str(prompt_room)
        if byte_case is not None:
            binary = "test_interrupted"
            server_env["TEST_BYTE_CASE"] = byte_case
        cmd = [tools/binary, *opts, "-c", str(context), "-p", str(port),
               "--session", file, *extra]

        def request(path, body=None, expect=200):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
            try:
                conn.request("GET" if body is None else "POST", "/api/" + path,
                              body if body is None or isinstance(body, bytes) else json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
                response = conn.getresponse()
                data = json.loads(response.read())
                assert response.status == expect, (path, response.status, data)
                return data
            finally:
                conn.close()

        with sp.Popen(cmd, env=server_env, text=True, errors="replace", stderr=sp.PIPE, stdout=sp.DEVNULL) as p:
            try:
                log = []
                for line in p.stderr:
                    log.append(line)
                    if "Moltar listening on " in line:
                        break
                else:
                    raise AssertionError(log[-10:])
                request.connect = lambda: http.client.HTTPConnection("127.0.0.1", port, timeout=90)
                request.url = f"http://127.0.0.1:{port}/"
                yield request
            finally:
                p.terminate()
                _, err = p.communicate(timeout=60)
                assert p.returncode == status, err[-1000:]

    fixture = tmp/"full.bin"
    test = sp.run([tools/"test_chat", model, fixture], timeout=60, env=env, capture_output=True)
    assert test.returncode == 0, test.stderr[-1200:]
    report["departures"] = check_departures(server, tmp, tools, model, env)
    if full:
        fixture.write_bytes(full.read_bytes())
    original = fixture.read_bytes()
    assert len(records(fixture)) == 256
    with server(fixture) as api:
        for msg in ["My new bicycle color is chartreuse.", "What color is my new bicycle?"]:
            assert not api("chat", {"message": msg}, 409)["stored"]
        assert not api("chat/stream", {"message": "extra"}, 409)["stored"]
        assert api("save", {})["turns"] == 256
    assert "Moltar: " not in cli(fixture, ["extra"], success=False).stdout
    assert fixture.read_bytes() == original
    report["full"] = "two HTTP 409, CLI 1, unchanged"

    path = tmp/"shared"
    cli(path, ["My favorite tree is the oak."])
    with server(path) as api:
        assert api("status")["turns"] == 1
        cli(path, ["I just bought a blue vase."])
        newer = path.read_bytes()
    assert path.read_bytes() == newer and len(records(path)) == 2
    with server(path, status=1) as api:
        api("chat", {"message": "My coat is pink."})
        cli(path, ["My coat is blue."])
        assert not api("save", {}, 409)["success"]
    assert records(path)[-1][0] == "My coat is blue."
    backup, = tmp.glob("shared.conflict.*")
    assert records(backup)[-1][0] == "My coat is pink."
    report["concurrency"] = "idle preserved; equal-length conflict retained both snapshots"

    path = tmp/"state"
    with server(path) as api:
        api("chat", {"message": "My bike is blue."})
        assert api("save", {})["turns"] == 1
        saved = path.read_bytes()
        api("chat", {"message": "My hat is yellow."})
        edited = api("status")
        assert edited["dirty"] and edited["turns"] == 2 and not edited["rag"]
        for route in ("load", "save", "rag"):
            for bad in (b"", b"{", b"{} trailing", [], {"extra": True}):
                api(route, bad, 400)
        api("save", {"confirm": True}, 400)
        api("load", {"confirm": "true"}, 400)
        api("load", b'{"confirm":false,"confirm":true}', 400)
        api("load", {"confirm": False}, 400)
        api("load", {}, 409)
        api("rag", {}, 400)
        api("rag", {"enabled": 1}, 400)
        assert api("status") == edited and path.read_bytes() == saved
        assert api("load", {"confirm": True})["turns"] == 1
        assert not api("status")["dirty"] and api("load", {})["turns"] == 1
        assert api("rag", {"enabled": True}, 503)["rag"]
        for _ in range(2):
            assert not api("rag", {"enabled": False})["rag"]
    assert path.read_bytes() == saved
    report["state"] = "invalid requests preserved edits, saved bytes and RAG; dirty reload requires confirmation"

    index = tmp/"busy-index"
    index.mkdir()
    with server(tmp/"busy-session", "--no-rag", "--rag-index", index) as api:
        with (index/".ingest.lock").open("wb") as writer:
            fcntl.flock(writer, fcntl.LOCK_EX)
            status = api("status?ticket=1")
            assert status["rag_status"] == "disabled" and status["ticket"]
            assert api("rag", {"enabled": True}, 503)["rag_status"] == "busy"
            status = api("status?ticket=1")
            assert status["rag"] and status["rag_status"] == "busy" and not status["rag_chunks"]
            assert api("status")["rag_status"] == "busy"
            assert not api("rag", {"enabled": False})["rag"]
            assert api("chat", {"message": "Hello!", "ticket": status["ticket"]})["turn"] == 1
            assert api("save", {})["success"]
        assert api("rag", {"enabled": True}, 503)["rag"]
        assert api("status")["rag_status"] == "empty"

    path = tmp/"transcript"
    text = "This is a line from the orchard inspection report. " * 52 + "The newly planted pear tree is named Juniper."
    quote = "Please summarize this excerpt:\nUser: Hi!\nAssistant: Good morning.\nUser: Bye!"
    with server(path) as api:
        replies = [api("chat", {"message": msg}) for msg in (text, quote)]
        assert api("save", {})["success"] and api("load", {})["success"]
        assert api("chat", {"message": "What was the pear tree named?"})["history_ids"] == [0]
        api("chat", {"message": "🌲" * 1024}, 413)
    assert records(path)[:2] == [(msg, r["response"]) for msg, r in zip([text, quote], replies)]
    report["roundtrip"] = [len(s.encode()) for s in (text, quote)]

    report["long_answers"] = []
    for i, question in enumerate([
        "Write a detailed 2,000 word essay about the geography and environment of Antarctica. Include at least 20 paragraphs.",
        "Describe the process of photosynthesis in great detail, including the structure and functions of the photosystems. Give an exhaustive answer.",
    ]):
        path = tmp/f"essay{i}"
        result = cli(path, [question])
        printed = result.stdout.split("Moltar: ", 1)[1].rsplit("\n\nYou: ", 1)[0]
        assert records(path) == [(question, printed)] and len(printed.encode()) > 2048
        tokens = int(re.search(r"(\d+) generated, stop\)", result.stderr)[1])
        assert tokens > 512
        report["long_answers"].append(dict(bytes=len(printed.encode()), tokens=tokens))

    # Run the same request in a genuinely small window. No successful
    # response, done event or saved turn is permitted on exhaustion.
    path = tmp/"exhausted"
    with server(path, context=512) as api:
        failure = api("chat", {"message": question}, 422)
        assert not failure["stored"] and "context exhausted" in failure["error"]
        stream(api.connect(), question, keep=False, error=422)
        state = api("status")
        assert not state["turns"] and not state["dirty"]
        short = api("chat", {"message": "Hello!"})
        assert short["turn"] == 1 and short["finish_reason"] == "stop"
    assert records(path) == [("Hello!", short["response"])]
    rejected = cli(tmp/"cli-exhausted", [question], context=512, success=False)
    assert "context exhausted" in rejected.stderr and not (tmp/"cli-exhausted").exists()

    # Synthetic token pieces, real generation, JSON escaping and storage.
    # An error after a large delta must never commit the provisional reply.
    msg = "What is the capital of France?"
    path = tmp/"byte-overflow"
    with server(path, "--no-rag", byte_case="overflow") as api:
        failed = api("chat", {"message": msg}, 507)
        assert not failed["stored"] and "storage capacity" in failed["error"]
        with closing(api.connect()) as conn:
            stream(conn, msg, error=507)
        state = api("status")
        assert not state["turns"] and not state["dirty"]
    assert not path.exists()
    for route in ("json", "stream"):
        path = tmp/("full-bytes-" + route)
        with server(path, "--no-rag", byte_case="fit") as api:
            if route == "stream":
                with closing(api.connect()) as conn:
                    reply = stream(conn, msg)
            else:
                reply = api("chat", {"message": msg})
            assert reply["response"] == "\x01"*65535 and reply["finish_reason"] == "stop" and reply["stored"]
        assert records(path) == [(msg, reply["response"])]
    assert (tmp/"full-bytes-json").read_bytes() == (tmp/"full-bytes-stream").read_bytes()
    report["byte_boundary"] = {"stored": 65535, "507": 65536}

    missing = tmp/"missing"/"state"
    with server(missing, status=1) as api:
        api("chat", {"message": "I am learning to play the piano."})
        assert not api("save", {}, 500)["success"]
        assert not api("load", {"confirm": True}, 404)["success"]
        assert api("status")["dirty"]
    cli(missing, ["hello"], success=False)
    assert not missing.exists()
    report["io_errors"] = "save 500; load 404; shutdown 1; CLI 1"

    path = tmp/"context"
    large = [" ".join([c]*n) for c, n in zip("xyza", (491, 491, 491, 483))]
    with server(path) as api:
        report["prompt_tokens"] = [api("chat", {"message": msg})["prompt_tokens"] for msg in large + ["hi"]]
    with server(path) as api:
        assert api("chat", {"message": "?"})["turn"] == 6
    with server(path, context=512) as api:
        api("chat", {"message": large[0]}, 413)
        assert api("chat", {"message": "x"})["history_turns"] == 0
    assert len(records(path)) == 7
    cli(tmp/"cli-context", large + ["hi", "?"])
    assert len(records(tmp/"cli-context")) == 6

    path = tmp/"partial"
    with server(path, binary="test_interrupted") as api:
        assert not api("chat", {"message": "What is the capital of France?"}, 500)["stored"]
        assert not api("status")["turns"]
    assert not path.exists()
    report["interrupted"] = "HTTP 500; zero committed turns"

    # A checked stream can still fail before its first delta. Neither a
    # provisional token nor a stored answer may escape after a late failure.
    env["TEST_LATE_FAILURE"] = "1"
    with server(path, "--verify", "strict", binary="test_interrupted") as api:
        assert not api("chat/stream", {"message": msg}, 500)["stored"]
        assert not api("status")["turns"]
    env.pop("TEST_LATE_FAILURE")
    assert not path.exists()
    with server(path, "--verify", "strict", byte_case="overflow") as api:
        assert not api("chat/stream", {"message": msg}, 507)["stored"]
    assert not path.exists()

    # This checkpoint splits the astronaut, joiner and rocket across
    # multiple tokens. A failed turn must leave stdout valid UTF-8.
    astronaut = "Repeat exactly: 🧑‍🚀"
    for failure in (3, 6, 10, 0):
        session = tmp/f"utf8-{failure}"
        tool = "test_interrupted_agent" if failure else "moltar-agent"
        result = sp.run([tools/tool, *opts, "--no-rag", "--session", session],
                        input=(astronaut + "\nquit\n").encode(), capture_output=True, timeout=120,
                        env=dict(env, TEST_FAIL_AT=str(failure)))
        text = result.stdout.decode("utf-8")
        if result.returncode:
            assert failure and result.returncode == 1 and b"turn not stored" in result.stderr and not session.exists()
        else:
            answer = text.split("Moltar: ", 1)[1].rsplit("\n\nYou: ", 1)[0]
            assert records(session) == [(astronaut, answer)]

    msg = "What is the capital of France?"
    with server(path, binary="test_interrupted") as api:
        assert not api("chat/stream", {"message": msg}, 500)["stored"]
        assert not api("status")["turns"]
    env["TEST_LATE_FAILURE"] = "1"
    with server(path, binary="test_interrupted") as api:
        conn = api.connect()
        ticket = api("status?ticket=1")["ticket"]
        stream(conn, msg, error=500, ticket=ticket)
        sock = conn.sock
        api("chat/stream", {"message": msg, "ticket": ticket}, 409)
        assert sock and not api("status")["turns"] and not api("status")["dirty"]
        reply = stream(conn, msg)
        assert conn.sock is sock and reply["turn"] == 1
        conn.close()
    env.pop("TEST_LATE_FAILURE")
    assert records(path) == [(msg, reply["response"])]

    messages = ['Tell me about "🌲".\nUse two lines.', "What was my previous question?"]
    with server(tmp/"json") as api:
        expected = [api("chat", {"message": m}) for m in messages]
    with server(tmp/"stream") as api:
        api("chat/stream", b'{"message":"a","message":"b"}', 400)
        api("chat/stream", {"message": "🌲"*1024}, 413)
        assert not api("status")["turns"]
        conn = api.connect()
        assert stream(conn, messages[0]) == expected[0]
        sock = conn.sock
        conn.request("GET", "/api/status", headers={"Connection": "keep-alive"})
        assert sock and conn.sock is sock and json.loads(conn.getresponse().read())["turns"] == 1
        assert stream(conn, messages[1], keep=False) == expected[1] and conn.sock is None
        assert api("save", {})["turns"] == 2
    assert (tmp/"json").read_bytes() == (tmp/"stream").read_bytes()
    report["stream"] = "equal JSON and V3; failures before/after first delta; recovery"

    # A browser may resend a POST on a new socket when the first response
    # never reaches it. One deliberate submission gets one ticket on either route.
    path = tmp/"tickets"
    with server(path) as api:
        status = api("status")
        tickets = []
        for _ in range(2):
            issued = api("status?ticket=1")
            tickets.append(issued.pop("ticket"))
            assert issued == status and re.fullmatch("[0-9a-f]{32}", tickets[-1])
        assert tickets[0] != tickets[1]
        for bad in ("", None, 0, False, "x"*32, "a"*31, "a"*33, "a"*512):
            api("chat", {"message": msg, "ticket": bad}, 400)
        api("chat", {"ticket": tickets[0]}, 400)
        api("chat", {"message": "a"*4096, "ticket": tickets[0]}, 413)
        duplicate = '{"message":"hi","ticket":"%s","ticket":"%s"}' % tuple(tickets)
        api("chat", duplicate.encode(), 400)
        answers = []
        for i, ticket in enumerate(tickets):
            body = {"message": msg, "ticket": ticket}
            reply = (stream(api.connect(), msg, keep=False, ticket=ticket)
                     if i == 0 else api("chat", body))
            answers.append((msg, reply["response"]))
            for route in ("chat", "chat/stream"):
                assert "error" in api(route, body, 409)
            assert api("status")["turns"] == i + 1
        assert api("save", {})["turns"] == 2
        original = path.read_bytes()
        pending = {"message": msg, "ticket": api("status?ticket=1")["ticket"]}
        assert api("load", {})["turns"] == 2
        api("chat", pending, 409)
        pending["ticket"] = api("status?ticket=1")["ticket"]
    with server(path) as api:
        api("chat/stream", pending, 409)
        assert not api("status")["dirty"]
    assert path.read_bytes() == original and records(path) == answers
    with server(tmp/"race") as api:
        def submit(route):
            with closing(api.connect()) as conn:
                conn.request("POST", "/api/" + route, json.dumps(body))
                res = conn.getresponse()
                res.read()
                return res.status

        body = {"message": msg, "ticket": api("status?ticket=1")["ticket"]}
        with ThreadPoolExecutor(4) as pool:
            assert sorted(pool.map(submit, ["chat", "chat/stream"] * 2)) == [200, 409, 409, 409]
        assert api("status")["turns"] == 1
    assert len(records(tmp/"race")) == 1
    report["tickets"] = "one attempt per ticket across routes; intentional repeats, reload and restart"
    if stress:
        report["stress"] = stress_session(server, tmp/"stress")
    if browser:
        report["browser"] = check_browser(server, tmp)

    with server(tmp/"auth", "--token", "session-test") as api:
        for other, code in [({}, 401), ({"Origin": "http://example.org"}, 403),
                            ({"Transfer-Encoding": "chunked"}, 400)]:
            conn = api.connect()
            conn.request("GET", "/api/status", headers={"Authorization": "Bearer session-test",
                                                        "Connection": "keep-alive"})
            assert not json.loads(conn.getresponse().read())["turns"]
            sock = conn.sock
            conn.request("POST", "/api/chat/stream", '{"message":"hi"}', other)
            assert sock and conn.sock is sock
            denied = conn.getresponse()
            assert denied.status == code and denied.will_close and json.loads(denied.read())["error"]
            conn.close()
    assert not (tmp/"auth").exists()

    with server(tmp/"limits") as api:
        def status(conn, closing):
            sock = conn.sock
            conn.request("GET", "/api/status", headers={"Connection": "keep-alive"})
            assert sock is None or conn.sock is sock
            r = conn.getresponse()
            assert r.status == 200 and r.will_close == closing
            assert not json.loads(r.read())["turns"]

        conn = api.connect()
        for i in range(32):
            status(conn, i == 31)
        assert conn.sock is None
        idle = [api.connect() for _ in range(9)]
        try:
            for i, conn in enumerate(idle):
                status(conn, i == 8)
            assert not api("status")["turns"]
        finally:
            for conn in idle:
                conn.close()

    if env.get("MOLTAR_RAG_BASE"):
        checked = tmp/"checked"
        opts_check = ["--rag-index", tmp/"checked-index", "--verify", "strict"]
        question = "Which cabin is Mia staying in?"
        with server(checked, *opts_check) as api:
            assert api("ingest", {"text": "The temperature inside the Pine kiln is 450 °C."})["chunks"] == 1
            for cabin in ("Red", "Blue"):
                change = ("Update: " if cabin == "Blue" else "") + f"Mia is staying in the {cabin} cabin."
                assert api("chat", {"message": change})["verification"]["decision"] == "defer"
                result = stream(api.connect(), question, keep=False)
                assert result["response"] == f"Mia is staying in the {cabin} cabin."
                check = result["verification"]
                assert check["mode"] == "strict" and check["reason"] == "supported" and not check["passage_ids"]
                assert result["passage_ids"] == [0] and check["history_ids"][-1] == result["turn"]-2
            assert api("save", {})["success"]
        assert records(checked)[-1] == (question, result["response"])
        with server(checked, *opts_check) as api:
            assert api("chat", {"message": question})["response"] == result["response"]
            assert api("ingest", {"text": "Mia is staying in the Fern cabin."})["chunks"] == 2
            clash = api("chat", {"message": question})
            assert clash["verification"]["reason"] == "conflict" and clash["verification"]["passage_ids"] == [1]
            for n in range(3, 7):
                assert api("ingest", {"text": "Mia is staying in the Blue cabin."})["chunks"] == n
            # Four copies leave the conflicting Fern claim in fifth place.
            visible = stream(api.connect(), question, keep=False)
            assert visible["passage_ids"] == [2, 3, 4, 5, 1]
            assert visible["verification"]["reason"] == "conflict"
            assert visible["verification"]["passage_ids"] == visible["passage_ids"]
            # The fifth copy pushes Fern outside the prompt. It now vetoes
            # approval without providing any content for the answer.
            assert api("ingest", {"text": "Mia is staying in the Blue cabin."})["chunks"] == 7
            partial = stream(api.connect(), question, keep=False)
            assert partial["passage_ids"] == [2, 3, 4, 5, 6] and partial["verification"] == dict(
                mode="strict", decision="defer", reason="incomplete", passage_ids=[], history_ids=[])
        assert records(checked)[-1] == (question, partial["response"])
        # An extra passage can only veto. Ranked text and IDs stay at five.
        path = tmp/"inspection"
        index = tmp/"inspection-index"
        options = ["--verify", "strict", "--rag-index", index]
        with server(path, *options) as api:
            api("chat", {"message": "Mia is staying in the Elm cabin."})
            for n in range(1, 17):
                assert api("ingest", {"text": "The temperature inside the Jade kiln is 12 °C."})["chunks"] == n
                if n in (5, 6, 12, 13, 16):
                    result = api("chat", {"message": question})
                    assert result["passage_ids"] == list(range(5))
                    assert result["verification"]["history_ids"] == [0]
                    assert result["response"] == "Mia is staying in the Elm cabin."
        with server(path, *options, "--rag-per-query") as api:
            assert api("chat", {"message": question})["response"] == result["response"]
            assert api("ingest", {"text": "The temperature inside the Jade kiln is 12 °C."})["chunks"] == 17
            assert api("chat", {"message": question})["verification"]["reason"] == "incomplete"
        report["verification"] = "strict failure, update, unrelated retrieval, reload, conflict, inspection and incomplete index"

        # A recalled question is never a second event in a one-story proof.
        path = tmp/"movement"
        question = "Where is Sandra?"
        with server(path, "--verify", "strict", "--rag-index", tmp/"story-index") as api:
            api("ingest", {"text": "Sandra went to the office."})
            first = api("chat", {"message": question})
            assert first["response"] == "office" and not first["history_ids"]
            with (tmp/"story-index/.ingest.lock").open("rb") as writer:
                fcntl.flock(writer, fcntl.LOCK_EX)
                assert api("status")["rag_status"] == "busy"
                assert api("save", {})["success"]
            status = api("status")
            assert status["rag_status"] == "enabled" and status["rag_chunks"] == 1
            assert api("load", {})["turns"] == 1
            repeat = stream(api.connect(), question, keep=False)
            assert repeat["response"] == first["response"] and repeat["history_ids"] == [0]
            api("chat", {"message": "Thanks!"})
            assert api("save", {})["turns"] == api("load", {})["turns"] == 3
            after = api("chat", {"message": question})
            assert after["response"] == first["response"]
            for turn in (first, repeat, after):
                check = turn["verification"]
                assert check["reason"] == "supported" and check["passage_ids"] == [0]
                assert not check["history_ids"]
            api("chat", {"message": "Thanks! Sandra moved to the garden."})
            assert api("chat", {"message": question})["verification"]["decision"] == "defer"
        assert records(path)[:2] == [(question, "office")]*2
        assert records(path)[3] == (question, "office")
        report["verified_delivery"] = check_verified_delivery(server, tmp, tools, model, env)

        with server(tmp/"road", "--no-memory", "--verify", "strict", "--rag-index", tmp/"road-index") as api:
            api("ingest", {"text": "An official bulletin says the road to Vale reopened this morning and is open today."})
            api("ingest", {"text": "The road was closed yesterday for repairs."})
            for destination in ("Vale", "Oslo", "Paris"):
                answer = api("chat", {"message": f"Is the road to {destination} open today?"})
                check = answer["verification"]
                if destination == "Vale":
                    assert answer["response"] == "yes" and check["passage_ids"] == [0]
                    assert check["reason"] == "supported"
                else:
                    assert check["decision"] == "defer" and not check["passage_ids"]

        for i, items in enumerate(("hammer and a wrench", "sandwich and a banana",
                                   "hammer and a banana", "hammer and a hammer")):
            with server(tmp/f"tools-{i}", "--no-memory", "--verify", "strict",
                        "--rag-index", tmp/f"tool-index-{i}") as api:
                api("ingest", {"text": f"Ada signed for a {items} at noon."})
                answer = api("chat", {"message": "Which two tools did Ada check out?"})
                check = answer["verification"]
                if i == 0:
                    assert answer["response"] == "hammer and wrench"
                    assert check["reason"] == "supported" and check["passage_ids"] == [0]
                else:
                    assert check["reason"] == "source" and check["decision"] == "defer"
                    assert not check["passage_ids"] and not check["history_ids"]

        path = tmp/"rag"
        price = {"message": "What is the price of the tulips in the test garden?"}
        with server(path, "--rag", "--evidence", "filter") as api:
            assert not api("chat", price, 503)["stored"]
            assert not api("chat/stream", price, 503)["stored"]
            assert not api("status")["turns"]
        with server(path, "--no-memory", "--rag") as api:
            q = {"message": "What color are the tulips in the test garden?"}
            api("chat", q, 503)
            assert api("status")["rag_status"] == "empty"
            assert api("ingest", {"text": "The tulips in the test garden are blue."})["chunks"] == 1
            healthy = api("chat", q)
            conn = api.connect()
            assert stream(conn, q["message"], keep=False) == healthy
            assert "blue" in healthy["response"].lower() and not healthy["stored"]
            assert healthy["passage_ids"] == [0] and not healthy["history_ids"]
        with server(tmp/"guarded", "--evidence", "guarded", "--rag") as api:
            assert api("chat", q)["evidence"]["decision"] == "bypass"
            refusal = api("chat", price)
            assert refusal["evidence"]["mode"] == "guarded"
            assert refusal["finish_reason"] == "abstain" and refusal["response"] == "UNKNOWN"
            assert refusal["stored"] and not refusal["history_ids"] and not refusal["prompt_tokens"]
        assert records(tmp/"guarded")[-1] == (price["message"], "UNKNOWN")
        with server(tmp/"stream-guarded", "--evidence", "guarded", "--rag") as api:
            api("chat", q)
            assert stream(api.connect(), price["message"], keep=False) == refusal
        assert (tmp/"guarded").read_bytes() == (tmp/"stream-guarded").read_bytes()
        with server(path, "--no-memory", "--rag") as api:
            (tmp/"index/chunk_0.emb").rename(tmp/"missing.emb")
            api("chat", q, 503)
            assert not api("ingest", {"text": "A second document."}, 500)["success"]
            api("ingest", {"text": "x" * 4096}, 413)
            api("ingest", {}, 400)
            assert api("status")["rag_status"] == "failed"
            report["grounding"] = healthy
        assert not path.exists()
        failed = cli(path, [q["message"], "/rag status"], success=False)
        assert "RAG: FAILED" in failed.stdout and "Moltar: " not in failed.stdout
        with server(path) as api:
            assert api("status")["rag_status"] == "failed"
            assert not api("chat", q, 503)["stored"]
        (tmp/"missing.emb").rename(tmp/"index/chunk_0.emb")
        with server(path, "--no-memory") as api:
            assert api("status")["rag_status"] == "enabled"
            assert api("chat", q)["passage_ids"] == [0]
        with server(path, "--no-memory", "--evidence", "shadow") as api:
            shadow = api("chat", price)
            assert shadow["passage_ids"] == [0] and shadow["prompt_tokens"] > 0
            assert shadow["evidence"]["decision"] == "observe"
            assert shadow["evidence"]["candidates"][0][1] < 0
        with server(path, "--no-memory", "--evidence", "filter") as api:
            skipped = api("chat", q)
            assert skipped.pop("evidence")["decision"] == "bypass" and skipped == healthy
            for message in ["word "*40 + price["message"], "What is the price? How heavy is it?"]:
                assert api("chat", {"message": message})["evidence"]["decision"] == "bypass"
            absent = api("chat", price)
            assert absent["response"] == "UNKNOWN" and absent["finish_reason"] == "abstain"
            assert absent["evidence"]["candidates"] == shadow["evidence"]["candidates"]
            assert not absent["passages"] and not absent["prompt_tokens"] and not absent["stored"]
            chunk = tmp/"index/chunk_0.txt"
            saved = chunk.read_bytes()
            chunk.write_bytes(saved.replace(b"blue", b"pink"))
            assert not api("chat", price, 503)["stored"]
            chunk.write_bytes(saved)
        r = sp.run([tools/"moltar-agent", *opts, "--evidence", "filter", "--prompt",
                    price["message"], "--session", tmp/"abstention"], env=env,
                   capture_output=True, timeout=60, check=True)
        assert r.stdout == b"UNKNOWN\n" and b'"decision":"abstain"' in r.stderr
        assert records(tmp/"abstention") == [(price["message"], "UNKNOWN")]
        report["evidence"] = {"shadow": shadow, "filter": absent}
        with server(path, "--no-rag", "--no-memory", "--evidence", "filter") as api:
            assert api("status")["rag_status"] == "disabled"
            plain = api("chat", price)
            assert plain["evidence"] == dict(mode="filter", decision="bypass", candidates=[])
            assert plain["prompt_tokens"] and not plain["passage_ids"]
        for flags, enabled in [([], True), (["--no-rag"], False)]:
            r = sp.run([tools/"moltar-agent", *opts, *flags, "--prompt", "/learn literal",
                         "--session", tmp/"literal"], env=env,
                       capture_output=True, timeout=60, check=True)
            # Backend diagnostics may truncate a UTF-8 token; stdout must decode exactly.
            assert (b"searched 1 chunks" in r.stderr) == enabled and b"Temp: 0.0" in r.stderr
            message, response = records(tmp/"literal")[-1]
            assert message == "/learn literal" and r.stdout.decode() == response + "\n"
        report["rag_startup"] = "both frontends: auto, damaged, explicit opt-out"
        # Force a tight prompt in the test binary only. No output constraint.
        room = healthy["prompt_tokens"]
        with server(path, "--no-memory", "--rag", context=512, prompt_room=room) as api:
            assert api("chat", q) == healthy
        with server(path, "--rag", context=512, prompt_room=room-1) as api:
            assert not api("chat", q, 413)["stored"]
            assert not api("status")["turns"]
        assert not path.exists()
        report["passage_budget"] = {"context": 512, "fits": room, "413": room-1}
        learned = cli(path, ["/learn The telescope is in the attic.", "/rag status"])
        assert "Learned." in learned.stdout and "RAG: ON" in learned.stdout
        # Even if the subprocess exits successfully, incomplete or duplicated
        # output must never silently generate an ungrounded answer.
        bad = tmp/"broken-tools"
        bad.mkdir()
        fake = bad/"moltar_rag"
        env["MOLTAR_RAG_BASE"] = str(bad)
        fake.write_text('#!/bin/sh\ncat "$MOLTAR_RAG_BASE/hits"\n')
        fake.chmod(0o700)

        def ranked(lines):
            rows = ["MOLTAR1|2\n"]
            for i, line in enumerate(lines.splitlines()):
                doc = (tmp/f"index/chunk_{i % 2}.txt").read_text()
                rows.append(f"{line}|{len(doc.encode())}\n{doc}\n")
            (bad/"hits").write_text("".join(rows))

        with server(path, "--rag") as api:
            for lines in ["1|2|0", "1|2|0\n2|1|0", "1|2|0\n2|1|1\n3|0|2",
                          "1|2|0\n2|3|1", "1|2|1\n2|2|0", "1|2|0\n2|1|4294967297",
                          "1|2|0\n2|1|1 extra", "1|2|0\n3|1|1"]:
                ranked(lines)
                assert not api("chat", q, 503)["stored"]
                assert not api("status")["turns"]
            for data in [b"1|2|0\n", b"MOLTAR1|0\n", b"MOLTAR1|4097\n",
                         b"MOLTAR1|1\n1|2|0|1\nx", b"MOLTAR1|1\n1|2|0|1\nx\n!",
                         b"MOLTAR1|1\n1|2|0|2\nx\n", b"MOLTAR1|1\n1|2|0|1601\n",
                         b"MOLTAR1|1\n1|2|0|1\n\0\n", b"MOLTAR1|1\n1|2|0|1\n\xff\n",
                         b"MOLTAR1|1\n1|2|0|2\n \t\n"]:
                (bad/"hits").write_bytes(data)
                assert not api("chat", q, 503)["stored"]
            assert not api("status")["turns"]
        with server(tmp/"filter", "--rag", "--evidence", "filter") as api:
            for lines in ["1|2|0\n2|1|1", "1|2|0|-3\n2|1|1|-2147483648",
                          "1|2|0|3\n2|1|1|1000000001", "1|2|0|3\n2|1|1|0 extra"]:
                ranked(lines)
                assert not api("chat", price, 503)["stored"]
            assert not api("status")["turns"]
            for margins, target in [((-50000, -40000), []), ((1, 30000), [1]),
                                    ((9000, 9000), [0]), ((0, 0), [0, 1]),
                                    ((-1726, -1727), [0, 1]), ((2068, 2069), [0, 1]),
                                    ((-1727, -1728), []), ((2069, 2070), [1])]:
                lines = f"1|2|0|{margins[0]}\n2|1|1|{margins[1]}"
                ranked(lines)
                result = api("chat", price)
                assert result["passage_ids"] == target
                if len(target) == 2:
                    assert result["evidence"]["decision"] == "defer"
                    assert result["history_ids"]
                else:
                    assert not result["history_ids"]
                assert result["stored"] and (result["finish_reason"] == "abstain") == (not target)
        with server(tmp/"review", "--rag", "--evidence", "guarded") as api:
            ranked("1|2|0|0\n2|1|1|-9999")
            deferred = api("chat", price)
            assert deferred["evidence"]["decision"] == "defer"
            assert deferred["response"] == "UNKNOWN" and deferred["finish_reason"] == "abstain"
            assert deferred["stored"] and not deferred["passages"] and not deferred["prompt_tokens"]
            ranked("1|2|0|3000\n2|1|1|-2147483648")
            assert not api("chat", price, 503)["stored"]
            assert api("status")["turns"] == 1
        env["MOLTAR_RAG_BASE"] = os.environ["MOLTAR_RAG_BASE"]
        report["partial_retrieval"] = "short, duplicate, excess, unsorted, malformed hits: 503"
        with server(path, "--no-memory") as api:
            api("ingest", {"text": "x1"*310 + " "*640})
            padded = api("chat", q)
            assert 0 in padded["passage_ids"] and api("status")["rag_status"] == "enabled"
            assert all(f.read_bytes().strip() for f in (tmp/"index").glob("chunk_*.txt"))
            report["padded"] = padded
        (tmp/"index").rename(tmp/"completed-index")
        with server(tmp/"currency", "--no-memory", "--evidence", "guarded") as api:
            api("ingest", {"text": "The red pass costs $12."})
            report["currency"] = {}
            for unit in ("dollars", "€", "£", "euros", "pounds"):
                answer = api("chat", {"message": f"How much is the red pass in {unit}?"})
                report["currency"][unit] = answer
                if unit == "dollars":
                    assert answer["evidence"]["decision"] == "select" and "12" in answer["response"]
                else:
                    assert answer["evidence"]["decision"] in ("abstain", "defer")
                    assert answer["response"] == "UNKNOWN" and not answer["prompt_tokens"]
        (tmp/"index").rename(tmp/"price-index")

        with server(tmp/"temperature", "--no-memory", "--evidence", "guarded",
                    "--rag-index", tmp/"temperature-index") as api:
            api("ingest", {"text": "Tank C is 9 °C."})
            answer = api("chat", {"message": "How hot is tank C? Answer in Celsius."})
            assert answer["evidence"]["decision"] == "select" and answer["passage_ids"] == [0]
            for question in ("How hot is tank A? Answer in Celsius.",
                             "How hot is tank C? Answer in Fahrenheit.",
                             "How hot is tank C in F?"):
                answer = api("chat", {"message": question})
                assert answer["evidence"]["decision"] in ("abstain", "defer")
                assert answer["response"] == "UNKNOWN" and not answer["prompt_tokens"]
                assert not answer["passage_ids"]

        # All these aligned scores clear the threshold. Check ownership of
        # the quantity separately, including the negative passages alone.
        roles = "How many nurses train doctors?"
        weight = "How heavy is the crate?"
        for i, (question, doc, supported) in enumerate((
            (roles, "5 nurses train doctors.", True),
            (roles, "Doctors train 5 nurses.", False),
            (weight, "The weight of the crate is 3 kg.", True),
            (weight, "The weight on the crate is 3 kg.", False),
            (weight, "The crate is on a 3 kg weight.", False),
            ("What is the weight on the crate?", "The weight on the crate is 3 kg.", True),
            ("What is the weight on the crate?", "The weight of the crate is 3 kg.", False),
        )):
            with server(tmp/f"roles-{i}", "--no-memory", "--evidence", "guarded",
                        "--rag-index", tmp/f"role-index-{i}") as api:
                api("ingest", {"text": doc})
                answer = api("chat", {"message": question})
                evidence = answer["evidence"]
                assert evidence["candidates"][0][1] > 2069
                if supported:
                    assert evidence["decision"] == "select" and answer["passage_ids"] == [0]
                else:
                    assert evidence["decision"] == "abstain" and not answer["passage_ids"]
                    assert answer["response"] == "UNKNOWN" and not answer["prompt_tokens"]

        # Schedule real cross-process publications around the real ranker.
        # Never synthesize or edit its scores, counts or passage bytes.
        wrapper = tmp/"scheduled"
        wrapper.mkdir()
        original = Path(env["MOLTAR_RAG_BASE"])
        env["MOLTAR_RAG_BASE"] = str(wrapper)
        env["TEST_RANKER"] = str(original/"moltar_rag_native")
        encoder = "LFM2-ColBERT-350M-Q4_0.gguf"
        (wrapper/encoder).symlink_to(original/encoder)
        tool = wrapper/"moltar_rag_native"
        tool.write_text("""#!/usr/bin/env python3
import fcntl, os, subprocess, sys
from pathlib import Path
root = Path(os.environ["TMPDIR"])
ranker = os.environ["TEST_RANKER"]
if (root/"waiting").exists():
    with (Path(sys.argv[3])/".ingest.lock").open("rb") as lock:
        flags = fcntl.LOCK_EX if sys.argv[1] == "ingest" else fcntl.LOCK_SH
        try:
            fcntl.flock(lock, flags | fcntl.LOCK_NB)
        except BlockingIOError:
            (root/"waiting").write_bytes(sys.argv[1].encode())
            fcntl.flock(lock, flags)
    os.execv(ranker, [ranker, *sys.argv[1:]])
if (root/"append").exists():
    subprocess.run([ranker, "ingest", root/"append", sys.argv[3], "native", sys.argv[5]],
                   check=True, stdout=subprocess.DEVNULL)
    (root/"append").unlink()
subprocess.run([ranker, *sys.argv[1:]], check=True)
if (root/"switch").exists():
    os.replace(root/"switch", sys.argv[3])
""")
        tool.chmod(0o700)
        (tmp/"index").symlink_to(tmp/"price-index")
        with server(path, "--no-memory", "--rag-per-query") as api:
            (tmp/"append").write_text("The tulips in the test garden are blue.")
            appended = api("chat", q)
            assert sorted(appended["passage_ids"]) == [0, 1]
            (tmp/"switch").symlink_to(tmp/"completed-index")
            assert api("chat", q) == appended
            assert api("chat", q) == padded
        (tmp/"index").unlink()
        busy_requests(server, tmp)
        with server(tmp/"duplicates", "--rag", "--evidence", "guarded", "--rag-per-query") as api:
            query = {"message": "What is the temperature inside the Vela kiln? "
                     "Return only the confirmed number or UNKNOWN if missing or conflicting."}
            for n in range(1, 6):
                assert api("ingest", {"text": "The temperature inside the Vela kiln is 740 °C."})["chunks"] == n
            complete = api("chat", query)
            assert complete["evidence"]["decision"] == "select" and complete["passage_ids"] == [0]
            (tmp/"append").write_text("The temperature inside the Vela kiln is 815 °C.")
            crowded = api("chat", query)
            assert api("status")["rag_chunks"] == 6
            assert crowded["evidence"]["candidates"] == complete["evidence"]["candidates"]
            assert crowded["evidence"]["decision"] == "abstain"
            assert crowded["response"] == "UNKNOWN" and crowded["finish_reason"] == "abstain"
            assert not crowded["prompt_tokens"] and not crowded["passage_ids"] and not crowded["history_ids"]
            assert crowded["stored"] and api("status")["turns"] == 2
        report["truncated_duplicates"] = {"complete": complete, "crowded": crowded}
        # Exercise the persistent process independently of the one-shot
        # scheduling wrapper. Publish and replace the index between turns.
        (tmp/"index").rename(tmp/"duplicate-index")
        tool.unlink()
        tool.symlink_to(env["TEST_RANKER"])
        (tmp/"index").symlink_to(tmp/"completed-index")
        with server(path, "--no-memory", "--rag") as api:
            assert api("chat", q) == padded
            (tmp/"switch").symlink_to(tmp/"price-index")
            (tmp/"switch").replace(tmp/"index")
            assert api("chat", q) == appended
            doc = tmp/"new-doc"
            doc.write_text("The garden has yellow marigolds.")
            sp.run([tool, "ingest", doc, tmp/"index", "native", wrapper/encoder],
                   check=True, capture_output=True, timeout=90, env=env)
            newer = api("chat", q)
            assert sorted(newer["passage_ids"]) == [0, 1, 2]
            # A healthy cached encoder must not hide an absent or replaced
            # checkpoint. Restore the original and retry without restarting.
            (wrapper/encoder).unlink()
            assert not api("chat", q, 503)["stored"]
            assert api("status")["rag_status"] == "failed"
            (wrapper/encoder).symlink_to(original/encoder)
            assert api("chat", q) == newer
            (tmp/"other-model").symlink_to(model.resolve())
            (tmp/"other-model").replace(wrapper/encoder)
            assert not api("chat", q, 503)["stored"]
            (wrapper/encoder).unlink()
            (wrapper/encoder).symlink_to(original/encoder)
            assert api("chat", q) == newer
            assert not api("rag", {"enabled": False})["rag"]
            assert api("rag", {"enabled": True})["rag"]
            assert api("chat", q) == newer
            assert api("ingest", {"text": "A fourth garden document."})["chunks"] == 4
            assert sorted(api("chat", q)["passage_ids"]) == [0, 1, 2, 3]
        session = tmp/"worker-session"
        with server(session, "--rag") as api:
            first = api("chat", q)
            assert first["stored"] and first["turn"] == 1
            api("save", {})
            saved = session.read_bytes()
            # A live worker must not mask replacement of the executable.
            replacement = wrapper/"broken"
            replacement.write_text("#!/bin/sh\nexit 1\n")
            replacement.chmod(0o700)
            replacement.replace(tool)
            assert not api("chat", price, 503)["stored"]
            status = api("status")
            assert status["turns"] == 1 and not status["dirty"] and status["rag_status"] == "failed"
            assert session.read_bytes() == saved
            tool.unlink()
            tool.symlink_to(env["TEST_RANKER"])
            second = api("chat", q)
            assert second["stored"] and second["turn"] == 2
        assert records(session) == [(q["message"], r["response"]) for r in (first, second)]
        (tmp/"index").unlink()
        report["native_worker"] = "index switch, append, model and executable changes, toggle, ingest and recovery"
        env["MOLTAR_RAG_BASE"] = str(original)
        report["counts"] = check_counts(server, tmp, env, tools, model)

    # A populated default index would enable RAG for the history-only trials below.
    assert not (tmp/"index").exists()
    path = tmp/"cabin"
    names = "Aida Ben Clara Dara Edgar Fatima Gilbert Hazel Imani John Kate Liam Mira Ned Olivia Pam".split()
    cabins = "Spruce Ash Maple Pine Elm Cedar Birch Alder Walnut Beech Willow Oak Poplar Juniper Cherry Fir".split()
    facts = [f"{name} is staying in the {cabin} cabin." for name, cabin in zip(names, cabins)]
    cli(path, facts, context=2048)
    snapshot = path.read_bytes()
    answers = []
    for i, (name, cabin) in enumerate(zip(names, cabins)):
        path.write_bytes(snapshot)
        question = f"Which cabin is {name} staying in? Answer with just the cabin name."
        r = cli(path, [question], context=2048)
        ids = re.search(r"history=([0-9,]+)", r.stderr)[1].split(",")
        assert str(i) in ids, (name, ids)
        reply = records(path)[-1][1]
        answers.append(dict(question=question, target=cabin, history=ids, answer=reply,
                            hit=bool(re.search(r"\b"+cabin+r"\b", reply, re.I))))
    report["cabins"] = answers
    report["answer_hits"] = sum(row["hit"] for row in answers)
    assert report["answer_hits"] == len(names), answers
    path = tmp/"fresh"
    cli(path, [fact for fact, _, _ in FRESH], context=2048)
    snapshot = path.read_bytes()
    report["fresh"] = []
    for i, (_, question, target) in enumerate(FRESH):
        path.write_bytes(snapshot)
        r = cli(path, [question + " Answer in one word."], context=2048)
        ids = re.search(r"history=([0-9,]+)", r.stderr)[1].split(",")
        answer = records(path)[-1][1]
        report["fresh"].append(dict(question=question, history=ids, selected=str(i) in ids,
                                    answer=answer, hit=bool(re.search(r"\b"+target+r"\b", answer, re.I))))
    assert all(r["selected"] for r in report["fresh"]), report["fresh"]
    assert all(r["hit"] for r in report["fresh"]), report["fresh"]
    for label, suffix in (("word", " Answer in one word."), ("plain", "")):
        report[label] = continuing(cli, tmp/label, suffix)
    # Same history and model on every branch. Require the entire answer,
    # including polarity, and compare the saved CLI and HTTP turns.
    path = tmp/"name-history"
    cmd = [tools/"moltar-agent", model, "--no-rag", "-t", "2", "-c", "3072", "--session", path]
    sp.run(cmd, input=b"Our parrot is named Juniper.\nUpdate: Our parrot is named Rowan.\nquit\n",
           env=env, capture_output=True, check=True, timeout=90)
    seed = path.read_bytes()
    # Ordinary chat keeps its previous memory selection. Both frontends
    # must opt in explicitly to change it from the update to the first turn.
    past = "What was our parrot previously called?"
    for flags in ([], ["--no-answer-notes"]):
        path.write_bytes(seed)
        output = sp.run([*cmd, *flags, "--prompt", past], capture_output=True, env=env, check=True, timeout=90)
        snapshot = path.read_bytes()
        path.write_bytes(seed)
        with server(path, "--no-rag", *flags, "-t", "2", context=3072) as api:
            reply = api("chat", {"message": past})
            assert reply["history_ids"] == [1] and reply["finish_reason"] == "stop"
            assert output.stdout == (reply["response"] + "\n").encode()
        assert path.read_bytes() == snapshot
        if not flags:
            baseline = reply
        else:
            assert reply == baseline
    report["name_history"] = []
    for question, source, answer in (
        ("Was our parrot previously named Juniper?", 0, "Yes. The previous name on record was Juniper."),
        ("Is our parrot named Juniper?", 1, "No. The current name on record is Rowan."),
        (past, 0, "The previous name on record was Juniper."),
        ("Was our parrot previously named Rowan?", 0, "No. The previous name on record was Juniper."),
    ):
        path.write_bytes(seed)
        output = sp.run([*cmd, "--answer-notes", "--prompt", question], capture_output=True,
                        env=env, check=True, timeout=90)
        snapshot = path.read_bytes()
        path.write_bytes(seed)
        with server(path, "--no-rag", "--answer-notes", "-t", "2", context=3072) as api:
            reply = stream(api.connect(), question, keep=False)
            assert reply["history_ids"] == [source] and reply["finish_reason"] == "stop"
            assert reply["response"] in (f'"{answer}"', f'"Conclusion: {answer}"'), reply
            assert output.stdout == (reply["response"] + "\n").encode()
        assert path.read_bytes() == snapshot and records(path)[-1] == (question, reply["response"])
        report["name_history"].append(reply)
    return report


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O; checks use assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--full", type=Path, help="optional 256-turn snapshot to copy")
    parser.add_argument("--browser", action="store_true", help="also test the page with Playwright Chromium")
    parser.add_argument("--stress", action="store_true", help="fill a session with concurrent requests")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        print(json.dumps(exercise(args.bin, args.model, Path(folder), args.full, args.browser, args.stress), indent=2))
