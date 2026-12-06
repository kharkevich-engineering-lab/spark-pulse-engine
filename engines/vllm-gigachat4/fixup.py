#!/usr/bin/env python3
"""Put in the five registry lines of vllm-pr-69762 that `git apply` rejects.

Four registry lists moved between the vLLM the pull request was written
against and the one in the base image, so five one-line insertions no longer
find their context. Each is placed after the neighbour it follows in the pull
request. A missing neighbour is an error, not a skip: it means the base image
moved again and the patch needs another look.

Usage: fixup.py <site-packages>
"""
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1])


def insert(rel: str, after: str, line: str) -> None:
    path = ROOT / rel
    lines = path.read_text().split("\n")
    if any(line.strip() == x.strip() for x in lines):
        print("already there:", rel, line.strip())
        return
    hits = [i for i, x in enumerate(lines) if x.strip() == after.strip()]
    assert hits, f"{rel}: anchor not found: {after!r}"
    i = hits[0]
    indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    lines.insert(i + 1, indent + line.strip())
    path.write_text("\n".join(lines))
    print("inserted:", rel, line.strip())


insert("vllm/transformers_utils/configs/__init__.py",
       '"FunAudioChatAudioEncoderConfig": "vllm.transformers_utils.configs.funaudiochat",',
       '"GigaChat4Config": "vllm.transformers_utils.configs.gigachat4",')
insert("vllm/transformers_utils/configs/__init__.py",
       '"FunAudioChatAudioEncoderConfig",',
       '"GigaChat4Config",')
insert("vllm/transformers_utils/config.py",
       'funaudiochat="FunAudioChatConfig",',
       'gigachat4="GigaChat4Config",')
insert("vllm/parser/engine/registered_adapters.py",
       "from vllm.parser.gemma4 import Gemma4Parser",
       "from vllm.parser.gigachat4 import GigaChat4Parser")
insert("vllm/renderers/registry.py",
       '"deepseek_v41": ("deepseek_v4", "DeepseekV41Renderer"),',
       '"gigachat4": ("gigachat4", "GigaChat4Renderer"),')
