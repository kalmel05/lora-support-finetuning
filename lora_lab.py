"""Validate training data, train a LoRA adapter and compare held-out responses."""
import argparse
import json
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = {"instruction", "input", "output"}
MODEL_NAME = "distilgpt2"

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows), encoding="utf-8")

def clean_records(rows):
    clean, rejected, seen = [], [], set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != FIELDS or any(
            not isinstance(row[k], str) or not row[k].strip() for k in FIELDS
        ):
            rejected.append({"row": i+1, "reason": "invalid_schema"})
            continue
        row = {k: row[k].strip() for k in ("instruction", "input", "output")}
        if any(row[k] in {"...", "…"} for k in FIELDS):
            rejected.append({"row": i+1, "reason": "placeholder"})
            continue
        key = tuple(row[k] for k in ("instruction", "input"))
        if key in seen:
            rejected.append({"row": i+1, "reason": "duplicate_prompt"})
            continue
        seen.add(key)
        clean.append(row)
    return clean, rejected

def format_prompt(row):
    return f"### Instruction:\n{row['instruction']}\n\n### Input:\n{row['input']}\n\n### Response:\n"

def encode_example(row, tokenizer, max_length):
    prompt = tokenizer.encode(format_prompt(row), add_special_tokens=False)
    answer = tokenizer.encode(row["output"], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prompt)+len(answer) > max_length:
        raise ValueError("Example exceeds max_length; increase it rather than truncate labels.")
    return {"input_ids": prompt + answer, "attention_mask": [1]*(len(prompt)+len(answer)),
            "labels": [-100]*len(prompt) + answer}

def pad_batch(features, pad_id, torch):
    width = max(len(f["input_ids"]) for f in features)
    return {key: torch.tensor([f[key]+[fill]*(width-len(f[key])) for f in features], dtype=torch.long)
            for key, fill in (("input_ids",pad_id),("attention_mask",0),("labels",-100))}

def response_stats(text):
    words = re.findall(r"\b[\w']+\b", text.lower())
    trigrams = list(zip(words, words[1:], words[2:]))
    return {"words":len(words), "repeated_trigram_fraction":(
        1 - len(set(trigrams))/len(trigrams) if trigrams else None),
        "template_marker_repeated":bool(re.search(r"###\s*(Instruction|Input|Response)",text,re.I)),
        "empty":not bool(text.strip())}

def check_disjoint(train, heldout):
    norm = lambda x: " ".join(x.casefold().split())
    overlap = {norm(r["input"]) for r in train} & {norm(r["input"]) for r in heldout}
    if overlap:
        raise ValueError("Exact train/held-out input overlap: "+str(overlap))

def train_and_compare(train, heldout, out, epochs=3, seed=42, max_length=384):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model
    set_seed(seed)
    random.seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    check_disjoint(train, heldout)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for the training run. In Colab select Runtime > Change runtime type > GPU.")
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, use_safetensors=True).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    train_encoded = [encode_example(r, tokenizer, max_length) for r in train]
    test_encoded = [encode_example(r, tokenizer, max_length) for r in heldout]

    def evaluate_model(m):
        m.eval()
        total_loss, total_tokens = 0., 0
        responses = []
        with torch.inference_mode():
            for row, encoded in zip(heldout, test_encoded):
                batch = {k:v.to(device) for k,v in pad_batch([encoded],tokenizer.pad_token_id,torch).items()}
                n = int((batch["labels"][:,1:] != -100).sum().item())
                loss = float(m(**batch).loss.item())
                total_loss += loss*n
                total_tokens += n
                inputs = tokenizer(format_prompt(row),return_tensors="pt").to(device)
                generated = m.generate(**inputs,max_new_tokens=100,do_sample=False,
                                       pad_token_id=tokenizer.pad_token_id)
                continuation = generated[0][inputs["input_ids"].shape[-1]:]
                answer = tokenizer.decode(continuation, skip_special_tokens=True)
                responses.append({"input":row["input"],"reference":row["output"],"response":answer,
                                  "diagnostics":response_stats(answer)})
        mean = total_loss/total_tokens
        repeat = [r["diagnostics"]["repeated_trigram_fraction"] for r in responses if r["diagnostics"]["repeated_trigram_fraction"] is not None]
        return {"response_token_nll":mean,"response_token_perplexity":math.exp(mean) if mean<700 else None,
                "mean_repeated_trigram_fraction":sum(repeat)/len(repeat) if repeat else None,
                "repetition_scored":len(repeat),"template_marker_count":sum(r["diagnostics"]["template_marker_repeated"] for r in responses),
                "empty_count":sum(r["diagnostics"]["empty"] for r in responses),"cases":responses}

    base_results = evaluate_model(model)
    config = LoraConfig(r=8,lora_alpha=16,lora_dropout=0.1,bias="none",task_type="CAUSAL_LM",
                        target_modules=["c_attn"],fan_in_fan_out=True)
    tuned = get_peft_model(model, config)
    trainable = sum(p.numel() for p in tuned.parameters() if p.requires_grad)
    total = sum(p.numel() for p in tuned.parameters())
    args = TrainingArguments(output_dir=str(out/"checkpoints"),num_train_epochs=epochs,
        per_device_train_batch_size=2,gradient_accumulation_steps=2,learning_rate=2e-4,
        logging_steps=1,save_strategy="no",fp16=True,report_to="none",seed=seed,
        remove_unused_columns=False)
    trainer = Trainer(model=tuned,args=args,train_dataset=train_encoded,
                      data_collator=lambda f: pad_batch(f,tokenizer.pad_token_id,torch))
    result = trainer.train()
    tuned.save_pretrained(out/"adapter",safe_serialization=True)
    tokenizer.save_pretrained(out/"adapter")
    adapter_results = evaluate_model(tuned)
    report = {"base_model":MODEL_NAME,"training_rows":len(train),"heldout_rows":len(heldout),
              "seed":seed,"epochs":epochs,"max_length":max_length,"gpu":torch.cuda.get_device_name(0),
              "lora":{"r":8,"alpha":16,"dropout":0.1,"target_modules":["c_attn"]},
              "trainable_parameters":trainable,"total_parameters":total,
              "trainable_percent":100*trainable/total,"training_metrics":result.metrics,
              "loss_history":[x for x in trainer.state.log_history if "loss" in x],
              "base":base_results,"adapter":adapter_results,
              "limitations":"Small synthetic dataset; held-out prompts have no exact input overlap but share the domain. Perplexity and repetition are proxies, not factual accuracy."}
    (out/"comparison.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in {"base","adapter","loss_history"}},indent=2))
    for name in ("base","adapter"):
        print(name,json.dumps({k:v for k,v in report[name].items() if k!="cases"},indent=2))
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--out",type=Path,default=ROOT/"outputs")
    args=parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    raw=read_jsonl(ROOT/"data/support_original.jsonl")
    cleaned,rejected=clean_records(raw)
    heldout=read_jsonl(ROOT/"data/heldout.jsonl")
    check_disjoint(cleaned,heldout)
    args.out.mkdir(parents=True,exist_ok=True)
    write_jsonl(args.out/"support_clean.jsonl",cleaned)
    report={"original_rows":len(raw),"accepted_rows":len(cleaned),"rejected":rejected,"heldout_rows":len(heldout)}
    (args.out/"data_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    if args.train:
        train_and_compare(cleaned,heldout,args.out,args.epochs)

if __name__ == "__main__":
    main()
