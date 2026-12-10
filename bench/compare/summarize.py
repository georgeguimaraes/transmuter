"""Collects the results of run_cuda.sh into one JSON file and a Markdown table.

Usage: python3 summarize.py <out_dir> <engines.json> <results.json>

engines.json maps each run label to its engine metadata (engine, version, commit, flags).
For each label and rate, the record has the metrics of `vllm bench serve`, the failed requests
with their causes, and a check that each completed request has 256 output tokens. A label
whose job failed before a rate gets a record with the cause from its job log.
"""

import collections
import json
import os
import re
import sys

out, engines_path, results_path = sys.argv[1:4]
engines = json.load(open(engines_path))
metrics = ["ttft", "tpot", "itl", "e2el"]
records = []


def job_failure(label):
    path = os.path.join(out, label, "job.log")
    text = open(path).read() if os.path.exists(path) else ""
    lines = [l.strip() for l in text.splitlines() if re.search(r"SERVER_FAILED|SERVER_DIED|^\s*\*\* \(|^Error|JOB_EXIT", l)]
    return " | ".join(lines[-6:])[:2000]


for label, meta in engines.items():
    for rate in meta["rates"]:
        record = {"label": label, **{k: v for k, v in meta.items() if k != "rates"}, "request_rate": rate}
        path = os.path.join(out, label, f"{rate}.json")
        if not os.path.exists(path):
            record.update(status="failed", cause=job_failure(label))
            records.append(record)
            continue
        r = json.load(open(path))
        output_lens = r.get("output_lens", [])
        errors = [e for e in r.get("errors", []) if e]
        causes = collections.Counter(e.strip().splitlines()[-1][:300] for e in errors)
        completed = r["completed"]
        record.update(
            status="ok" if completed == r["num_prompts"] else "partial" if completed else "failed",
            num_prompts=r["num_prompts"],
            completed=completed,
            failed=r.get("failed", r["num_prompts"] - completed),
            failure_causes=dict(causes),
            max_concurrency=r.get("max_concurrency"),
            duration_s=round(r["duration"], 2),
            total_input_tokens=r["total_input_tokens"],
            total_output_tokens=r["total_output_tokens"],
            output_lens_all_256=all(n == 256 for n in output_lens if n),
            output_throughput=round(r["output_throughput"], 1),
            request_throughput=round(r["request_throughput"], 3),
        )
        for m in metrics:
            for p in ["median", "p50", "p99", "mean"]:
                key = f"{p}_{m}_ms"
                if key in r:
                    record[key] = round(r[key], 2)
        records.append(record)

json.dump({"gpu": "NVIDIA GeForce RTX 3060 12 GB (cudabox VM)", "records": records}, open(results_path, "w"), indent=2)

print("| Engine | Rate (req/s) | Served / failed | Output tok/s | Req/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p50 / p99 (ms) |")
print("|---|---|---|---|---|---|---|---|")
for r in records:
    if r["status"] == "failed":
        served = f"{r['completed']} / {r['failed']}" if "completed" in r else "job failed"
        print(f"| {r['label']} | {r['request_rate']} | {served} | | | | | |")
        continue
    g = lambda m, p: r.get(f"{p}_{m}_ms", r.get(f"median_{m}_ms") if p == "p50" else None)
    print(
        f"| {r['label']} | {r['request_rate']} | {r['completed']} / {r['failed']} | {r['output_throughput']:.0f} | "
        f"{r['request_throughput']:.2f} | {g('ttft', 'p50'):.0f} / {g('ttft', 'p99'):.0f} | "
        f"{g('tpot', 'p50'):.1f} / {g('tpot', 'p99'):.1f} | {g('itl', 'p50'):.1f} / {g('itl', 'p99'):.1f} |"
    )
