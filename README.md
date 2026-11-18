# genre4music

uses python 3.12.3


## True ICL (Qwen2-Audio)
Smoke test (needs a GPU; add `--load-4bit` for <16 GB):

    python src/run_icl.py --data-path benjamin-paine/free-music-archive-small --shots 0 4 --seeds 0 --max-eval 40 --clip-seconds 10 --out results/smoke.jsonl

    python src/run_icl.py --data-path data/fma_subset --model-id Sergei6000/Qwen2-Audio-7B-Instruct-Int4 --processor-id Qwen/Qwen2-Audio-7B-Instruct --shots 16 32 --seeds 0 --max-eval 40 --clip-seconds 10 --out results/smoke.jsonl

```
k= 0 seed=0 acc=0.250 macroF1=0.207 tokens=337  (chance=0.125)
k= 1 seed=0 acc=0.275 macroF1=0.221 tokens=615  (chance=0.125)
k= 2 seed=0 acc=0.375 macroF1=0.291 tokens=892  (chance=0.125)
k= 4 seed=0 acc=0.400 macroF1=0.302 tokens=1447  (chance=0.125)
k= 8 seed=0 acc=0.250 macroF1=0.174 tokens=2557  (chance=0.125)
```
## Final experiments (rpmon dataset, sweep, analysis)
1. Build the final demonstration pool and eval set (40 / 25 clips per genre, 10 s crops; needs `librosa`):

       python src/make_subset.py --out data/fma_final

2. Run the sweep (resumable: re-run the same command after a crash). Add 16 and 32 to `--shots` only if the prompt fits in memory.
   Use `--model-id Sergei6000/Qwen2-Audio-7B-Instruct-Int4 --processor-id Qwen/Qwen2-Audio-7B-Instruct` for the community 4-bit model.

       python src/sweep_icl.py --data-path data/fma_final --shots 0 1 2 4 8 --seeds 0 1 2 \
           --strategies balanced random --clip-seconds 5 --out-dir results/sweep_main

3. Tables, bias calibration, confidence intervals, shots-needed, plots:

       python src/analyze_sweep.py --in results/sweep_main

Tests (no GPU or model needed): `python -m unittest discover -s tests`
