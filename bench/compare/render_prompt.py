# Renders prompt_text.txt with the Qwen3 chat template (enable_thinking false) and counts its tokens.
# Usage: uv run --with tokenizers --with huggingface_hub python -I render_prompt.py <dir>
import sys

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

d = sys.argv[1]
t = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-0.6B", "tokenizer.json"))
text = open(f"{d}/prompt_text.txt").read().strip()
r = "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
open(f"{d}/prompt_rendered.txt", "w").write(r)
e = t.encode(r, add_special_tokens=True)
print(len(e.ids), e.ids[:6], e.ids[-8:])
