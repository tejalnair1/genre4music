# genre4music

uses python 3.12.3


## True ICL (Qwen2-Audio)
Smoke test (needs a GPU; add `--load-4bit` for <16 GB):

    python src/run_icl.py --data-path benjamin-paine/free-music-archive-small --shots 0 4 --seeds 0 --max-eval 40 --clip-seconds 10 --out results/smoke.jsonl
