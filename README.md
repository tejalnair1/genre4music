# genre4music

uses python 3.12.3


## True ICL (Qwen2-Audio)
Smoke test (needs a GPU; add `--load-4bit` for <16 GB):

    python src/run_icl.py --data-path benjamin-paine/free-music-archive-small --shots 0 4 --seeds 0 --max-eval 40 --clip-seconds 10 --out results/smoke.jsonl

    python src/run_icl.py --data-path data/fma_subset --model-id Sergei6000/Qwen2-Audio-7B-Instruct-Int4 --processor-id Qwen/Qwen2-Audio-7B-Instruct --shots 0 1 2 4 8 --seeds 0 --max-eval 40 --clip-seconds 10 --out results/smoke.jsonl

```
strategy  cal   k  acc (mean±std)   95% CI         macroF1 
balanced  no    0  0.260 ± 0.000   [0.205,0.325]  0.213
balanced  no    1  0.272 ± 0.010   [0.217,0.328]  0.244
balanced  no    2  0.275 ± 0.008   [0.225,0.327]  0.242
balanced  no    4  0.270 ± 0.043   [0.222,0.320]  0.230
balanced  no    8  0.305 ± 0.018   [0.250,0.365]  0.279
balanced  yes   0  0.425 ± 0.000   [0.355,0.495]  0.409
balanced  yes   1  0.400 ± 0.008   [0.335,0.465]  0.377
balanced  yes   2  0.433 ± 0.002   [0.372,0.498]  0.395
balanced  yes   4  0.430 ± 0.014   [0.368,0.495]  0.397
balanced  yes   8  0.432 ± 0.006   [0.368,0.497]  0.399
random    no    0  0.260 ± 0.000   [0.205,0.325]  0.213
random    no    1  0.265 ± 0.004   [0.210,0.322]  0.239
random    no    2  0.260 ± 0.020   [0.215,0.308]  0.228
random    no    4  0.287 ± 0.027   [0.237,0.340]  0.272
random    no    8  0.260 ± 0.015   [0.212,0.313]  0.231
random    yes   0  0.425 ± 0.000   [0.355,0.495]  0.409
random    yes   1  0.402 ± 0.005   [0.335,0.468]  0.381
random    yes   2  0.422 ± 0.006   [0.360,0.487]  0.388
random    yes   4  0.450 ± 0.007   [0.388,0.517]  0.427
random    yes   8  0.430 ± 0.008   [0.367,0.495]  0.397
```
```
Genre	Balanced	Random
Electronic	0.48 → 0.65 (+0.17)	0.48 → 0.63 (+0.15)
International	0.36 → 0.51 (+0.15)	0.36 → 0.57 (+0.21)
Hip-Hop	0.72 → 0.77 (+0.05)	0.72 → 0.79 (+0.07)
Rock	0.76 → 0.79 (+0.03)	0.76 → 0.76 (0)
Experimental	0.16 → 0.13	0.16 → 0.13
Pop	0.32 → 0.31	0.32 → 0.25
Instrumental	0.28 → 0.16 (−0.12)	0.28 → 0.21 (−0.07)
Folk	0.32 → 0.13 (−0.19)	0.32 → 0.09 (−0.23)
```

## Final experiments (rpmon dataset, sweep, analysis)
1. Build the final demonstration pool and eval set (40 / 25 clips per genre, 10 s crops; needs `librosa`):

       python src/make_subset.py --out data/fma_final

2. Run the sweep.
   Use `--model-id Sergei6000/Qwen2-Audio-7B-Instruct-Int4 --processor-id Qwen/Qwen2-Audio-7B-Instruct` for the community 4-bit model.

       python src/sweep_icl.py --data-path data/fma_final --shots 0 1 2 4 8 --seeds 0 1 2 \
           --strategies balanced random --clip-seconds 5 --out-dir results/sweep_main

   Balanced sampling is round-robin over genres, so k = 8, 16, 32 means 1, 2, 4 demos per genre. To add the
   16 and 32 shot runs to the same folder (same flags as the first sweep, or the settings guard aborts; finished runs are skipped):

       python src/sweep_icl.py --data-path data/fma_final \
           --model-id Sergei6000/Qwen2-Audio-7B-Instruct-Int4 --processor-id Qwen/Qwen2-Audio-7B-Instruct \
           --shots 16 32 --seeds 0 1 2 --strategies balanced --clip-seconds 5 --out-dir results/sweep_main

3. Tables, bias calibration, confidence intervals, shots-needed, plots, and paired per-genre changes
   (`paired_deltas.csv`: recall at k minus recall at `--base-k`, default 0, with bootstrap CI and Holm-corrected p):

       python src/analyze_sweep.py --in results/sweep_main


## Robustness runs
Same demonstration pool (same seed), larger eval set. The 100-per-genre eval set contains the original 25 per genre.
Check free disk (`df -h`) before starting; the Qwen2-Audio full-precision weights are about 17 GB.

A. Official full-precision weights (is the flat curve an artifact of the 4-bit model?):

       python src/sweep_icl.py --data-path data/fma_final --model-id Qwen/Qwen2-Audio-7B-Instruct \
           --shots 0 8 32 --seeds 0 1 2 --strategies balanced --clip-seconds 5 --out-dir results/sweep_fp16
       python src/analyze_sweep.py --in results/sweep_fp16

B. Larger eval set, 4-bit model (are the per-genre effects real?):

       python src/make_subset.py --out data/fma_big --per-genre-eval 100
       python src/sweep_icl.py --data-path data/fma_big \
           --model-id Sergei6000/Qwen2-Audio-7B-Instruct-Int4 --processor-id Qwen/Qwen2-Audio-7B-Instruct \
           --shots 0 8 32 --seeds 0 1 --strategies balanced --clip-seconds 5 --out-dir results/sweep_big
       python src/analyze_sweep.py --in results/sweep_big


## Label controls (do the demo labels matter?)
Same eval clips, demos and seeds as run B (`results/sweep_big`), but the demo labels are changed (the audio never is).
`--label-modes`: `flip0.5` (half of the demos get a random wrong genre), `wrong` (all demos wrong, random), `shift`
(all demos wrong, consistently: every Rock demo is called, say, Folk), `abstract` (genre names replaced by letters A-H).
k=0 is skipped for the mislabel modes (it equals the true-label k=0 run); abstract keeps it as the "no mapping known" floor.
Use the same model flags as run B or the settings guard aborts. Stage 1, 2 demos per genre (about 8,000 queries):

       python src/sweep_icl.py --data-path data/fma_big \
           --model-id Sergei6000/Qwen2-Audio-7B-Instruct-Int4 --processor-id Qwen/Qwen2-Audio-7B-Instruct \
           --shots 0 16 --seeds 0 1 --strategies balanced --label-modes flip0.5 wrong shift abstract \
           --clip-seconds 5 --out-dir results/sweep_labels
       python src/analyze_labels.py --in results/sweep_big results/sweep_labels --out results/sweep_labels/analysis

Re-running with `--shots 0 8 16 32` later only adds the missing cells. In the table, "vs true" is the paired accuracy
change against the true-label run at the same k, and "follows" (shift mode) is how often the model answers the
genre the wrong demos teach.


## Crop positions (does it matter which part of the track is used?)
The stored subsets keep only a 10 s center crop of each 30 s track, so start/end of the track needs a rebuild with the
full clips (about 2 GB for the 799-clip eval set and the pool, vs about 0.7 GB; check `df -h`). Same seed, so the same clips are drawn:

       python src/make_subset.py --out data/fma_big30 --per-genre-eval 100 --seconds 30

`--crops DEMO:QUERY` sets where the 5 s crop sits (start, center, end, or a number 0-1) for the demos and for the query.
`center:center` on this data is the run-B setup (its k=0 log-probs should nearly match `results/sweep_big`, up to a sample of rounding).
Stage 1: the query alone, and matched crops (about 8,000 queries). Stage 2 adds the mismatches.

       python src/sweep_icl.py --data-path data/fma_big30 \
           --model-id Sergei6000/Qwen2-Audio-7B-Instruct-Int4 --processor-id Qwen/Qwen2-Audio-7B-Instruct \
           --shots 0 16 --seeds 0 1 --strategies balanced --crops center:center center:start center:end start:start end:end \
           --clip-seconds 5 --out-dir results/sweep_crops
       python src/analyze_labels.py --in results/sweep_crops --out results/sweep_crops/analysis
       # stage 2: --crops start:end end:start

The baseline is `center:center` run on the 30 s data (it is in the same folder), so every comparison uses identical clips.
