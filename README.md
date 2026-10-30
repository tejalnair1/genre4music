# genre4music

uses python 3.12.3


## True ICL (Qwen2-Audio)
Smoke test (needs a GPU; add `--load-4bit` for <16 GB):

    python src/run_icl.py --data-path benjamin-paine/free-music-archive-small --shots 0 4 --seeds 0 --max-eval 40 --clip-seconds 10 --out results/smoke.jsonl

    python src/run_icl.py --data-path data/fma_subset --model-id Sergei6000/Qwen2-Audio-7B-Instruct-Int4 --processor-id Qwen/Qwen2-Audio-7B-Instruct --shots 0 4 --seeds 0 --max-eval 40 --clip-seconds 10 --out results/smoke.jsonl


k= 0 seed=0 acc=0.250 macroF1=0.207 tokens=337  (chance=0.125)
k= 4 seed=0 acc=0.400 macroF1=0.302 tokens=1447  (chance=0.125)