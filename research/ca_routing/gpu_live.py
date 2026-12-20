"""One OpenCL run as Android shell. Optional evidence comes from a private trace.

The root process only enables, reads and removes a filtered tracefs instance.
The client gets the serialized programs, never the predicted traces.
"""

import argparse
import json
import lzma
import os
import re
import subprocess
import uuid
from pathlib import Path

from gpu import LIB, PARITY_PLAN, PLAN, batch, check_trace, verify
from native import devonn, require, serialized, sha


def shell(cmd, data=b""):
    return subprocess.run([devonn.ADB, "shell", "-T", cmd], input=data, capture_output=True,
                          timeout=10, check=True).stdout


def identify():
    lines = shell("""set -e
id -u
getenforce
getprop ro.build.fingerprint
sha256sum /vendor/lib64/libOpenCL.so
cat /sys/class/power_supply/battery/temp
getprop sys.boot_completed""").decode().splitlines()
    require(lines[:3] == ["2000", "Enforcing", devonn.BUILD] and lines[3].split()[0] == LIB
            and int(lines[4]) < 400 and lines[5] == "1", "wrong device or unsafe state")
    return int(lines[4])


def sanitize(raw, pid, report):
    text = raw.decode()
    n, written = map(int, re.search(r"entries-in-buffer/entries-written: (\d+)/(\d+)", text).groups())
    rows = re.findall(r"-(\d+)\s+\[(\d+)\]\s+\S+\s+(\d+\.\d{6}): ([a-z_0-9]+): (.*)", text)
    lines = sum(bool(s and not s.startswith("#")) for s in text.splitlines())
    require(len(rows) == n == written == lines,
            f"GPU trace: {len(rows)} parsed, {lines} lines, {n} in buffer, {written} written")
    start, _, end = report["host_ns"]
    events = []
    for actor, cpu, time, event, detail in rows:
        t = int(time.replace(".", ""))
        if not start//1000 <= t <= end//1000:
            continue
        if event == "sched_switch":
            prev, state, nxt = re.search(r"prev_pid=(\d+).*prev_state=(\S+) .*next_pid=(\d+)", detail).groups()
            require((prev == pid) != (nxt == pid), "unexpected GPU task")
            msg = "out "+state if prev == pid else "in"
        elif event in ("irq_handler_entry", "irq_handler_exit"):
            require(detail in ("irq=94 name=pvrsrvkm", "irq=94 ret=handled"), "unexpected GPU IRQ")
            msg = event+" "+detail
        else:
            require(actor == pid, "wrong GPU submitting process")
            if event == "sys_enter":
                fd, code = re.match(r"NR 29 \(([a-f0-9]+), ([a-f0-9]+),", detail).groups()
                msg = f"ioctl {fd} {code}"
            elif event == "sys_exit":
                msg = "result "+re.fullmatch(r"NR 29 = (-?\d+)", detail)[1]
            else:
                require(event.startswith("pvr_fence_"), "unexpected GPU tracepoint")
                msg = event
        events.append([t, int(cpu), msg])
    return {"raw_sha256": sha(raw), "written": written, "pid": int(pid), "events": events}


def run(client, inputs, folder):
    path = "/sys/kernel/tracing/instances/moltar_"+uuid.uuid4().hex[:12]
    devonn.root("mkdir "+path)
    try:
        # The shell announces its PID, then waits for a one-line acknowledgement
        # before exec. The address of the trace instance never reaches the client.
        cmd = f'echo $$\nread ack\ntest "$ack" = start || exit 1\nexec {client} < {client}.in > {client}.out'
        with subprocess.Popen([devonn.ADB, "shell", "-T", cmd], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as proc:
            pid = proc.stdout.readline().decode().strip()
            try:
                require(pid.isdigit(), "bad process ID")
                devonn.root(f"""set -e
cd {path}
echo 0 > tracing_on
echo 512 > buffer_size_kb
echo mono > trace_clock
grep -q '\\[mono\\]' trace_clock
for event in irq/irq_handler_entry irq/irq_handler_exit; do
 echo 'irq == 94' > events/$event/filter
 echo 1 > events/$event/enable
done
for event in raw_syscalls/sys_enter raw_syscalls/sys_exit; do
 echo 'common_pid == {pid} && id == 29' > events/$event/filter
 echo 1 > events/$event/enable
done
for event in pvr_fence/pvr_fence_create pvr_fence/pvr_fence_context_create pvr_fence/pvr_fence_signal_fence; do
 echo 'common_pid == {pid}' > events/$event/filter
 echo 1 > events/$event/enable
done
echo 'prev_pid == {pid} || next_pid == {pid}' > events/sched/sched_switch/filter
echo 1 > events/sched/sched_switch/enable
echo 1 > tracing_on""")
            except Exception:
                proc.stdin.close()
                raise
            with (folder / "gpu.started").open("x") as flag:
                flag.write(sha(inputs)+"\n")
            stdout, _ = proc.communicate(b"start\n", timeout=60)
            require(proc.returncode == 0 and not stdout, "GPU client failed")
        raw = devonn.root(f"set -e\ncd {path}\necho 0 > tracing_on\necho 0 > events/enable\ncat trace")
    finally:
        devonn.root("rmdir "+path)
    response = shell("cat "+client+".out")
    with (folder / "gpu.xz").open("xb") as out:
        out.write(lzma.compress(response))
    report = json.loads(response.split(b"\n", 1)[0])
    return response, sanitize(raw, pid, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--serial", required=True)
    args = parser.parse_args()
    os.environ["ANDROID_SERIAL"] = args.serial
    folder = args.directory
    require(not any((folder / name).exists() for name in ("gpu.xz", "gpu.started", "gpu-trace.json")),
            "already attempted")
    data = (folder / "gpu.json").read_bytes()
    digest_plan = sha(data)
    require(digest_plan in (PLAN, PARITY_PLAN), "unrecognized predictions")
    parity = digest_plan == PARITY_PLAN
    plan = json.loads(data)
    blob = (folder / "feedback").read_bytes()
    inputs, _, _ = batch(parity)
    require(sha(blob) == plan["client"] and sha(inputs) == plan["input"], "changed client or input")
    before = identify()
    directory = shell("mktemp -d /data/local/tmp/moltar.XXXXXXXX").decode().strip()
    require(re.fullmatch(r"/data/local/tmp/moltar\.[a-zA-Z0-9]{8}", directory), "bad temporary path")
    client = directory+"/feedback"
    try:
        digest = shell(f"set -e\ncat > {client}\nchmod 700 {client}\nsha256sum {client}", blob)
        require(digest.decode().split() == [plan["client"], client], "upload checksum mismatch")
        digest = shell(f"set -e\ncat > {client}.in\nsha256sum {client}.in", inputs)
        require(digest.decode().split() == [plan["input"], client+".in"], "input checksum mismatch")
        response, trace = run(client, inputs, folder)
    finally:
        shell(f"set -e\nrm -f {client} {client}.in {client}.out\nrmdir {directory}")
    trace.update(plan=digest_plan, capture=sha(response), temp_tenths_c=[before, identify()], build=devonn.BUILD)
    with (folder / "gpu-trace.json").open("xb") as out:
        out.write(serialized(trace))
    verify(response, plan, parity)
    check_trace(trace, response, digest_plan)
    print("Filtered kernel trace", trace["written"], "events, retained", len(trace["events"]))


if __name__ == "__main__":
    main()
