"""Train our own transformer models on the transit feedback data (CS554 final project).

    python train_llm.py roberta    # full RoBERTa-base, all weights fine-tuned        (~2 hours on a CPU)
    python train_llm.py qwen       # Qwen2.5-0.5B LLM, fine-tuned with LoRA adapters  (~3 hours on a CPU)
    python train_llm.py all        # both, one after the other (leave it running overnight)

Same experiments, data splits and metrics as train_roberta.py (DistilRoBERTa), so all models compare directly:
  A  relevance filter (trained on GPT labels, tested on our 60 hand-coded comments)
  C  category classifier: Pittsburgh only vs Pittsburgh + Reddit (domain shift)
  D  novelty detection: confidence threshold vs distance detectors, Pittsburgh vs Reddit-calibrated thresholds
Results: results_roberta-base.json / results_qwen2.5-0.5b.json, saved after every step.
If it stops, run the same command again: finished steps are skipped.
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

import train_roberta as R   # shared data loading, training loop and experiments

SETTINGS = {
    "roberta": dict(MODEL_NAME="roberta-base", MAX_LEN=128, EPOCHS_REL=2, EPOCHS_CAT=2, BATCH=16, LR=2e-5),
    "qwen": dict(MODEL_NAME="Qwen/Qwen2.5-0.5B", MAX_LEN=128, EPOCHS_REL=1, EPOCHS_CAT=1, BATCH=8, LR=2e-4),
}
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


# ---------------- LoRA (low-rank adapters) for the Qwen LLM ----------------
class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen and only A, B trained."""
    def __init__(self, base, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        dt = base.weight.dtype
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=dt))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=dt))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale


def add_lora(model):
    for p in model.parameters():
        p.requires_grad = False
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in LORA_TARGETS and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child))
    for p in model.score.parameters():          # the new classification head is trained fully
        p.requires_grad = True
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"  LoRA: training {n_train / 1e6:.2f}M of {n_all / 1e6:.0f}M parameters ({100 * n_train / n_all:.2f}%)")
    return model


# ---------------- model loading and pooling ----------------
from transformers import AutoTokenizer, AutoModelForSequenceClassification  # noqa: E402


def make_loaders(kind):
    def load_tokenizer():
        tok = AutoTokenizer.from_pretrained(R.MODEL_NAME)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        return tok

    def load_model(n_labels, multi):
        tok = load_tokenizer()
        model = AutoModelForSequenceClassification.from_pretrained(
            R.MODEL_NAME, num_labels=n_labels, use_kernels=False, dtype=torch.float32,
            problem_type="multi_label_classification" if multi else "single_label_classification")
        model.config.pad_token_id = tok.pad_token_id
        return add_lora(model) if kind == "qwen" else model
    return load_tokenizer, load_model


@torch.no_grad()
def predict(tok, model, texts, multi):
    """probabilities + sentence embedding: [CLS] for RoBERTa, last real token for the Qwen decoder"""
    probs, embs = [], []
    for b in R.batches(tok, texts):
        b = {k: v.to(R.DEVICE) for k, v in b.items()}
        out = model(**b, output_hidden_states=True)
        logits = out.logits.float()
        probs.append((torch.sigmoid(logits) if multi else torch.softmax(logits, -1)).cpu().numpy())
        h = out.hidden_states[-1].float()
        if R.MODEL_NAME.lower().startswith("qwen"):
            last = b["attention_mask"].sum(1) - 1
            h = h[torch.arange(h.size(0)), last]
        else:
            h = h[:, 0, :]
        embs.append(torch.nn.functional.normalize(h, dim=-1).cpu().numpy())
    return np.vstack(probs), np.vstack(embs)


def run(kind):
    for k, v in SETTINGS[kind].items():
        setattr(R, k, v)
    R.load_tokenizer, R.load_model = make_loaders(kind)
    R.predict = predict
    out = os.path.join(R.HERE, f"results_{R.MODEL_NAME.split('/')[-1].lower()}.json")
    R.RESULTS.clear()
    if os.path.exists(out):
        R.RESULTS.update(json.load(open(out)))

    def save():
        json.dump(R.RESULTS, open(out, "w"), indent=2, default=float)
        rnd = lambda o: {k: rnd(v) for k, v in o.items()} if isinstance(o, dict) else round(float(o), 2)
        print(f"\n================ SUMMARY {R.MODEL_NAME} (screenshot this) ================")
        print(json.dumps(rnd(R.RESULTS), indent=1))
    R.save = save

    print(f"\n######## {R.MODEL_NAME} on {R.DEVICE} ########")
    if "A_relevance_roberta" not in R.RESULTS:
        R.run_relevance(); save()
    else:
        print("A already done, skipping")
    if "D_novelty_roberta" not in R.RESULTS or len(R.RESULTS.get("C_domain_shift_roberta", {})) < 2:
        R.run_categories(); save()
    else:
        print("C and D already done, skipping")


if __name__ == "__main__":
    which = (sys.argv[1] if len(sys.argv) > 1 else "all").lower()
    for kind in (["roberta", "qwen"] if which == "all" else [which]):
        run(kind)
