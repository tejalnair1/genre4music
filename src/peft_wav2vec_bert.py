from transformers import SequenceFeatureExtractor, SeamlessM4TFeatureExtractor, Wav2Vec2BertForSequenceClassification
from peft import LoraConfig, get_peft_model, PeftModel

from typing import Literal

BASE_ID = "facebook/w2v-bert-2.0"

type Target = Literal["q_proj", "v_proj", "k_proj", "out_proj"]
type Bias   = Literal["none", "all", "lora_only"]

def get_base_classifier_model(num_labels: int, model_id = None) -> tuple[Wav2Vec2BertForSequenceClassification, SequenceFeatureExtractor]:
    if model_id is None: model_id = BASE_ID
    
    feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(model_id)
    model = Wav2Vec2BertForSequenceClassification.from_pretrained(
        model_id, 
        num_labels=num_labels,
        classifier_dropout=0.1
    )
    
    return model, feature_extractor
    
def setup_lora_peft(
    model, 
    rank:    int   = 16, 
    alpha:   int   = 32, 
    dropout: float = 0.05,
    bias:    Bias  = "none",
    targets: list[Target] = ["q_proj", "v_proj"],
    saved:   list[str]    = ["classifier"]
) -> PeftModel:
    conf = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias = bias,
        target_modules=targets,
        modules_to_save=saved
    )
    
    peft_model = get_peft_model(model, conf)
    
    return peft_model
