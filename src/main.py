from datasets import load_dataset, load_from_disk, Dataset

from peft_wav2vec_bert import get_base_classifier_model, setup_lora_peft, Target
from preprocess import preprocess_fma
from dataset import FMADataset

import torch
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassF1Score, MulticlassPrecision, MulticlassRecall, Accuracy
import wandb
from tqdm import tqdm
from time import time

import argparse
from pathlib import Path

def get_dataset(path: str, split: str | dict[str, str] = "train"):
    if Path(path).resolve().exists():
        return load_from_disk(path)
    else:
        return load_dataset(path, split=split)

def train_n_shot(
    model: torch.nn.Module, 
    shots: Dataset,
    eval:  Dataset,
    /,*,
    learning_rate: float = 3e-5,
    classes: int    = 8,
    batch_size: int = 10
) -> torch.nn.Module:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    dl = DataLoader(shots, 1)
    
    eval_dl = DataLoader(eval, batch_size)
    
    model.to(device)
    
    f1_metric = MulticlassF1Score(classes)
    precision_metric = MulticlassPrecision(classes)
    recall_metric = MulticlassRecall(classes)
    accuracy_metric = Accuracy(task="multiclass", num_classes=8)
    
    loss_fn = torch.nn.CrossEntropyLoss()
    optim = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    for step, (input, label) in enumerate(tqdm(dl)):
        model.train()
        output = model(input)
        
        loss = loss_fn(output, label)
        
        loss.backward()
        optim.step()
        optim.zero_grad()
        
        wandb.log({
            "step": step,
            "f1": f1_metric(output, label),
            "precision": precision_metric(output, label),
            "recall": recall_metric(output, label),
            "accuracy": accuracy_metric(output, label)
        })
        
        model.eval()
        with torch.no_grad():
            labels = []
            preds = []
            for input, label in tqdm(eval_dl):
                output = model(input)
                labels.extend(label)
                preds.extend(output)
            wandb.log({
                "eval/f1": f1_metric(preds, labels),
                "eval/precision": precision_metric(preds, labels),
                "eval/recall": recall_metric(preds, labels),
                "eval/accuracy": accuracy_metric(preds, labels)
            })
    return model

def main(
    model_id : str,
    data_path: str,
    out_path : str,
    /,*,
    # dataset parameters
    train_split: str = "train",
    eval_split : str = "eval",
    seed       : int = 42,
    # lora parameters
    rank   : int   = 16, 
    alpha  : int   = 32, 
    dropout: float = 0.05,
    targets: list[Target] = ["q_proj", "v_proj"],
    # training parameters
    classes  : int = 8,
    num_shots: int = 1,
    # wandb parameters
    wandb_name: str = "default_wandb"
):
    model, feature_extractor = get_base_classifier_model(classes, model_id)
    
    peft_model = setup_lora_peft(
        model, 
        rank,
        alpha, 
        dropout,
        targets=targets
    )
    
    #TODO: Preprocess labels
    
    dataset = get_dataset(data_path, split=[train_split, eval_split])
    eval  = dataset[eval_split]
    eval_inputs = preprocess_fma(eval, feature_extractor)
    eval_ds = FMADataset(eval_inputs, eval["genre"])
    
    
    train = dataset[train_split]
    train = train.shuffle(seed=seed)[:num_shots]
    train_inputs = preprocess_fma(train, feature_extractor)
    train_ds = FMADataset(train_inputs, train["genre"])
    
    with wandb.init(project="Genre4Music", name=wandb_name):
        start = time()
        train_n_shot(peft_model, train_ds, eval_ds)
        elapsed = time() - start
        print(f"Overall Time Elapsed: {elapsed/60:.6} minutes")

    peft_model.push_to_hub(out_path)
    feature_extractor.push_to_hub(out_path)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, required=True, help="Base Hugging Face model ID.")
    parser.add_argument("--data-path", type=str, required=True, help="Dataset path or Hugging Face dataset ID.")
    parser.add_argument("--out", type=str, required=True, help="Hugging Face repo ID for the trained model.")
    parser.add_argument("--train-split", type=str, default="train", help="Dataset split used for training.")
    parser.add_argument("--eval-split", type=str, default="eval", help="Dataset split used for evaluation.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for shuffling the training data.")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA alpha.")
    parser.add_argument("--dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument("--classes", type=int, default=8, help="Number of genre classes.")
    parser.add_argument("--num-shots", type=int, default=1, help="Number of training examples.")
    parser.add_argument("--targets", nargs="+", choices=["q_proj", "v_proj", "k_proj", "out_proj"],
                        default=["q_proj", "v_proj"], help="Attention modules to target with LoRA.")
    parser.add_argument("--wandb-name", type=str, default="default_wandb", help="Weights & Biases run name.")
    args = parser.parse_args()

    main(
        args.model_id,
        args.data_path,
        args.out,
        train_split=args.train_split,
        eval_split=args.eval_split,
        seed=args.seed,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        classes=args.classes,
        num_shots=args.num_shots,
        targets=args.targets,
        wandb_name=args.wandb_name,
    )