"""Qwen2-Audio wrapper that scores genre labels given an ICL conversation.

Instead of free-form generation we read the next-token distribution at the
start of the assistant turn and compare the first token of each label. 

*** will need gpu i believe ***
"""
import torch

MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"


class QwenAudioICL:
    def __init__(self, labels: list[str], model_id: str = MODEL_ID, load_4bit: bool = False,
                 processor_id: str | None = None):
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        self.labels = labels
        self.processor = AutoProcessor.from_pretrained(processor_id or model_id)
        kwargs = dict(device_map="auto")
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
            )
        else:
            kwargs["torch_dtype"] = torch.bfloat16
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(model_id, **kwargs).eval()
        self.sr = self.processor.feature_extractor.sampling_rate  # 16 kHz

        self.set_labels(labels)

    def set_labels(self, labels: list[str]):
        """Choose which label strings score() reads (e.g. letters instead of genre names)."""
        tok = self.processor.tokenizer
        self.labels = labels
        self.first_ids = [tok.encode(l, add_special_tokens=False)[0] for l in labels]
        if len(set(self.first_ids)) != len(labels):
            clash = {l: tok.convert_ids_to_tokens(i) for l, i in zip(labels, self.first_ids)}
            raise ValueError(f"Genre labels share a first token, rename them: {clash}")

    @torch.inference_mode()
    def score(self, conversation: list[dict], audios: list) -> tuple[list[float], int]:
        """Return (log-prob of each label's first token, prompt length in tokens)."""
        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        # forward pass
        try:  # newer transformers use `audio=`, older use `audios=`
            inputs = self.processor(text=text, audio=audios, sampling_rate=self.sr,
                                    return_tensors="pt", padding=True)
        except (TypeError, ValueError):
            inputs = self.processor(text=text, audios=audios, sampling_rate=self.sr,
                                    return_tensors="pt", padding=True)
        inputs = inputs.to(self.model.device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(self.model.dtype)
        logits = self.model(**inputs).logits[0, -1].float()

        logp = torch.log_softmax(logits, dim=-1)[self.first_ids]
        return logp.tolist(), int(inputs["input_ids"].shape[1])
