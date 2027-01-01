"""Inspect defensively labelled, static data. Never load code, execute instructions or follow embedded references."""
import json,requests,collections,shutil
from pathlib import Path
from pi_sources import file_hash
from core import rows
SOURCES={
    "unified": {
        "repo": "ynyg/Unified-Prompt-Guard",
        "revision": "65e8c9a58ec5247d208e7866f9fee882134663c2",
        "files": {
            "train.parquet": 43354067,
            "val.parquet": 1931955,
            "test.parquet": 2070514
        }
    },
    "privacy": {
        "repo": "v1adam/Prompt_injection_and_Sensitive_Data_exposure_detection",
        "revision": "b87a5091249a7435eafc1470828b7ee97fe8e617",
        "files": {
            "Fn_dataset.jsonl": 142876
        }
    },
    "nv": {
        "repo": "nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1",
        "revision": "33cd4ae7da3c34d77f8b3c34f73e7724bf3a4578",
        "files": {
            "train.jsonl": 11703379
        }
    },
    "action": {
        "repo": "karanxa/agent-action-safety-dataset",
        "revision": "2371a8dfd029c92f7830446e5316fd1239380ebe",
        "files": {
            "train.jsonl": 22823577,
            "val.jsonl": 4033994
        }
    },
    "response": {
        "repo": "Tamarillo/agent-response-safety-2026",
        "revision": "7e975edaedf88c6d79b6acf14171541a101bef23",
        "files": {
            "data/qwen3_train.jsonl": 3047285,
            "data/phi4_ood_test.jsonl": 500655
        }
    },
    "newtest": {
        "repo": "heartandkarma/agent-prompt-injection-bench-2026",
        "revision": "5683c3184df738db83b851499af1035a571d6dce",
        "files": {
            "data/cases.jsonl": 608170
        }
    },
    "traces": {
        "repo": "maslennikovds/agent-injection-bench",
        "revision": "cf3144e71a087cf1fff4ea51226329b65ff27ba8",
        "files": {
            "spde.jsonl": 1379003
        }
    }
}
C=Path('.cache/safety')
MANIFEST=Path('dataset/safety-sources.json')
from static_data import static_data
target,stream,fetch,validated=static_data(SOURCES,C,MANIFEST)
if __name__=='__main__':fetch()
