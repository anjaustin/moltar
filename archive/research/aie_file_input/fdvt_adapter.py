"""Transport and completion checks shared by the FDVT experiments."""

import json
import subprocess
import time

import devonn

VERSION = 1
MAX_RESULT_BYTES = 65_536


def run_adapter(adapter, request, pixels):
    header = json.dumps(request).encode("utf-8") + b"\n"
    # A different executable can print a perfectly consistent old report.
    # Read counters outside the adapter as well as inside the supplied launcher.
    observe = request["target_build"] == devonn.BUILD
    if observe:
        devonn.verify_target()
        before = devonn.irq_count()
        start = time.monotonic_ns()
    response = subprocess.run(
        [str(adapter)], input=header + pixels, stdout=subprocess.PIPE,
        timeout=request["timeout_ms"] / 1000 + 2, check=True,
    )
    if len(response.stdout) > MAX_RESULT_BYTES:
        raise ValueError("adapter response exceeds 64 KiB")
    result = json.loads(response.stdout)
    if observe:
        elapsed = time.monotonic_ns() - start
        if not isinstance(result, dict):
            raise ValueError("expected an adapter report")
        devonn.check_observation(result.get("native"), before, devonn.irq_count(), elapsed)
    return result


def check_completion(result, request, completion_source, *, pixels=None):
    fields = ("version", "request_id", "input_sha256", "target_build")
    if not isinstance(result, dict) or any(
        type(result.get(key)) is not type(request[key]) or result[key] != request[key]
        for key in fields
    ):
        raise ValueError("response does not match the request and target build")

    if result.get("backend") != "fdvt" or result.get("status") != "ok":
        raise ValueError("adapter did not report successful FDVT execution")
    job_id = result.get("job_id")
    completion = result.get("completion")
    if (
        not isinstance(job_id, str)
        or not job_id.strip()
        or not isinstance(completion, dict)
        or completion.get("job_id") != job_id
        or completion.get("source") != completion_source
        or completion.get("status") != "ok"
        or not isinstance(completion.get("evidence"), str)
        or not completion["evidence"].strip()
        or result.get("result_job_id") != job_id
    ):
        raise ValueError("missing matching FDVT completion and result for the submitted job")
    if completion_source == devonn.SOURCE or request["target_build"] == devonn.BUILD:
        from devonn_adapter import check_report
        if completion_source != devonn.SOURCE or request["target_build"] != devonn.BUILD:
            raise ValueError("mismatched Devonn build and completion source")
        check_report(result, request, pixels)
    return job_id
