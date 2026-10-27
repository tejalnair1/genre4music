from datasets import load_dataset, IterableDataset, IterableDatasetDict

import argparse

def load_fma() -> IterableDataset:
    ds = load_dataset("benjamin-paine/free-music-archive-small", split="train", streaming=True)
    return ds

def main(eval: int, train: int, out: str, seed=42, buffer=1000):
    fma = load_fma()
    fma = fma.shuffle(buffer_size=buffer, seed=seed)
    
    eval_ds: IterableDataset = fma.take(eval)
    train_ds: IterableDataset = fma.skip(eval).take(train)
    
    ds = IterableDatasetDict({"eval": eval_ds, "train": train_ds})
    
    ds.push_to_hub(out)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", type=int, required=True, help="Number of entries in the evaluation set.")
    parser.add_argument("--train", type=int, required=True, help="Number of total entries in the training set.")
    
    parser.add_argument("--out", type=str, required=True, help="Output path of dataset. Use repo id for pushing to hub")
    
    parser.add_argument("--seed", type=int, required=False, default=42, help="Seed for random operations.")
    parser.add_argument("--buffer", type=int, required=False, default=1000, help="Buffer size for shuffling.")
    args = parser.parse_args()
    
    eval, train, out, seed, bf = args.eval, args.train, args.out, args.seed, args.buffer
    
    main(eval, train, out, seed=seed, buffer=bf)