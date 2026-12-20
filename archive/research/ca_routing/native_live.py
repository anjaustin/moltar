"""Explicit live run on one authorized Devonn. No retries. Use a fresh directory.

The native binary is unchanged. A private tracefs instance brackets only its
execution. Trace export discards process names, addresses and unrelated tasks.
"""

import argparse
import json
import lzma
import os
import re
import uuid
from pathlib import Path
from unittest.mock import patch

import native
from native import CLIENT, SOURCE, devonn, require, sha, validate


def redact(data):
    text = data.decode()
    match = re.search(r"entries-in-buffer/entries-written: (\d+)/(\d+)", text)
    require(match is not None, "bad trace header")
    n, written = map(int, match.groups())
    rows = re.findall(r"-(\d+)\s+\[(\d+)\]\s+\S+\s+(\d+\.\d{6}): ([a-z_]+): (.+)", text)
    require(n and n == written == len(rows) == sum(bool(s and not s.startswith("#"))
                                                   for s in text.splitlines()), "lost trace events")
    pid = rows[0][0]
    events = []
    for actor, cpu, time, event, detail in rows:
        if event == "tracing_mark_write":
            require(actor == pid and detail == "client "+pid, "missing client marker")
            msg = "marker"
        elif event == "sched_switch":
            prev, state, nxt = re.search(r"prev_pid=(\d+).*prev_state=(\S+) .*next_pid=(\d+)", detail).groups()
            require((prev == pid) != (nxt == pid), "unexpected scheduler event")
            actor = pid
            msg = "out "+state if prev == pid else "in"
        elif event == "sys_enter":
            fd, code = re.match(r"NR 29 \(([a-f0-9]+), ([a-f0-9]+),", detail).groups()
            msg = f"sys_enter 29 {fd} {code}"
        elif event == "sys_exit":
            msg = "sys_exit 29 "+re.fullmatch(r"NR 29 = (-?\d+)", detail)[1]
        else:
            require(event in ("irq_handler_entry", "irq_handler_exit")
                    and detail in ("irq=120 name=aie", "irq=120 ret=handled"), "unexpected IRQ")
            actor = "-"
            msg = event+" "+detail
        events.append([int(time.replace(".", "")), int(cpu), actor, msg])
    return {"trace": sha(data), "written": written, "events": events}


class Capture:
    def __init__(self):
        self.root = devonn.root
        self.raw = None

    def call(self, command, payload=b"", timeout=8):
        if not command.startswith("exec "):
            return self.root(command, payload, timeout)
        require(self.raw is None and re.fullmatch(
            r"exec /data/local/tests/vendor/moltar\.[a-zA-Z0-9]{8}/client (network|setup)", command),
            "unexpected client invocation")
        path = "/sys/kernel/tracing/instances/moltar_"+uuid.uuid4().hex[:12]
        self.root("mkdir "+path)
        try:
            return self.root(f"""set -e
cd {path}
echo 0 > tracing_on
echo 64 > buffer_size_kb
echo mono > trace_clock
grep -q '\\[mono\\]' trace_clock
for event in irq/irq_handler_entry irq/irq_handler_exit; do
 echo 'irq == 120' > events/$event/filter
 echo 1 > events/$event/enable
done
for event in raw_syscalls/sys_enter raw_syscalls/sys_exit; do
 echo "common_pid == $$ && id == 29" > events/$event/filter
 echo 1 > events/$event/enable
done
echo "prev_pid == $$ || next_pid == $$" > events/sched/sched_switch/filter
echo 1 > events/sched/sched_switch/enable
echo 1 > tracing_on
echo "client $$" > trace_marker
{command}""", payload, timeout)
        finally:
            try:
                self.raw = self.root(f"set -e\ncd {path}\necho 0 > tracing_on\necho 0 > events/enable\ncat trace")
            finally:
                self.root("rmdir "+path)


def acquire(binary, folder, names, chain, plan, previous, digest):
    for name in names:
        require(sha(binary.read_bytes()) == CLIENT, "client changed")
        require(not (folder / (name+".xz")).exists(), "capture already exists")
        row = plan["frames"].get(name)
        action, message, ident = "setup", b"", None
        if row:
            x = chain.inputs(name)
            logical, yuyv, packed = chain.encode(name, x)
            require(sha(x+logical) == row["wire"] and sha(yuyv) == row["frame"]
                    and sha(packed) == row["patch"], "input differs before submission")
            ident = uuid.uuid4().hex
            action, message = "network", ident.encode()+x+logical
        before = devonn.irq_count()
        require(previous is None or previous == before, "another job intervened")
        trace = Capture()
        with patch.object(devonn, "root", trace.call):
            response = devonn.run(binary, action, message, timeout=20)
        previous = devonn.irq_count()
        meta = {"name": name, "plan": digest, "capture": sha(response), "request": ident,
                "irq": [before, previous], **redact(trace.raw)}
        archive = lzma.compress(json.dumps(meta, separators=(",", ":")).encode()+b"\n"+response)
        with (folder / (name+".xz")).open("xb") as out:
            out.write(archive)
        validate(meta, response, name, row, chain)
        devonn.verify_target()
        print(name, before, previous, meta["written"], sha(response)[:16], "validated and released", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--phase", choices=("setup", "first", "finish"), required=True)
    parser.add_argument("--paired", action="store_true", help="use the separate two-tick plan")
    args = parser.parse_args()
    suite = native
    if args.paired:
        import paired
        suite = paired
    os.environ["ANDROID_SERIAL"] = args.serial
    require(sha(args.binary.read_bytes()) == CLIENT and sha((devonn.HERE / "devonn.c").read_bytes()) == SOURCE,
            "wrong binary or source")
    data = (suite.DATA / "predictions.json").read_bytes()
    require(sha(data) == suite.PLAN, "unrecognized plan")
    plan = json.loads(data)
    folder = args.directory
    if args.phase == "setup":
        folder.mkdir(mode=0o700)
        with (folder / "predictions.json").open("xb") as out:
            out.write(data)
    require((folder / "predictions.json").read_bytes() == data, "plan changed")
    chain = suite.Chain()
    previous = None
    past, todo = {
        "setup": ((), ("before",)),
        "first": (("before",), suite.CASES[:1]),
        "finish": (("before", suite.CASES[0]), (*suite.CASES[1:], "after")),
    }[args.phase]
    for name in past:
        header, response = lzma.decompress((folder / (name+".xz")).read_bytes()).split(b"\n", 1)
        meta = json.loads(header)
        require(meta["plan"] == suite.PLAN and (previous is None or previous == meta["irq"][0]), "wrong series")
        validate(meta, response, name, plan["frames"].get(name), chain)
        previous = meta["irq"][1]
    # A failed or interrupted phase must never retry automatically.
    with (folder / (args.phase+".started")).open("x") as marker:
        marker.write(suite.PLAN+"\n")
    devonn.verify_target()
    acquire(args.binary, folder, todo, chain, plan, previous, suite.PLAN)
    if args.phase == "finish":
        require(chain.score() == plan["score"], "score differs")
        print(chain.score())


if __name__ == "__main__":
    main()
