# /// script
# requires-python = ">=3.11"
# dependencies = ["aiohttp>=3.9"]
# ///
"""One stream against the OpenAI-compatible server of mistral.rs.

Sends the rendered prompt to /v1/completions (no chat template on the server side), greedy,
256 new tokens with ignore_eos, streaming. 1 warm-up request, then <runs> measured requests,
one at a time. mistral.rs 0.9.5 sends one stream event for each token.

Time to first token = send to the first chunk with text.
Decode tokens/s = (tokens - 1) / (last chunk - first chunk).
Total = send to the end of the stream.

Usage: URL=http://127.0.0.1:8031 MODEL=<id> uv run --script mistralrs_client.py <prompt_file> <runs>
"""

import asyncio
import json
import os
import sys
import time

import aiohttp

URL = os.environ.get("URL", "http://127.0.0.1:8031")
MODEL = os.environ.get("MODEL", "default")


async def request(session, prompt, max_tokens):
    body = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "ignore_eos": True,
    }
    chunks, texts, events = [], [], 0
    sent = time.monotonic()
    async with session.post(URL + "/v1/completions", json=body) as resp:
        if resp.status != 200:
            raise RuntimeError(f"status {resp.status}: {await resp.text()}")
        buffer = b""
        async for data in resp.content.iter_any():
            buffer += data
            *lines, buffer = buffer.split(b"\n")
            for raw in lines:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if event.get("error") or event.get("object") == "error":
                    raise RuntimeError(str(event)[:300])
                for choice in event.get("choices") or []:
                    events += 1
                    if choice.get("text"):
                        chunks.append(time.monotonic())
                        texts.append(choice["text"])
    end = time.monotonic()
    return sent, chunks, texts, events, end


async def prompt_tokens(session, prompt):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": 1, "temperature": 0}
    async with session.post(URL + "/v1/completions", json=body) as resp:
        return (await resp.json())["usage"]["prompt_tokens"]


async def main():
    prompt = open(sys.argv[1]).read()
    runs = int(sys.argv[2])
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        n_prompt = await prompt_tokens(session, prompt)
        for i in range(runs + 1):
            sent, chunks, texts, events, end = await request(session, prompt, 256)
            first = chunks[0] - sent
            decode = (events - 1) / (chunks[-1] - chunks[0])
            label = "WARMUP" if i == 0 else f"RUN {i}"
            print(
                f"{label}: prompt_tokens={n_prompt} new_tokens={events} chunks={len(chunks)} "
                f"ttft_ms={first * 1000:.1f} decode_tok_s={decode:.1f} total_ms={(end - sent) * 1000:.1f}",
                flush=True,
            )
            if i == 0:
                print(f"FIRST20_TEXT: {''.join(texts[:20])!r}", flush=True)
                print(f"TEXT: {''.join(texts)[:300]!r}", flush=True)


asyncio.run(main())
