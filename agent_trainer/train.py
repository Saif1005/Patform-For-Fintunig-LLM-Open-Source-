import os, math, torch
from datasets import load_from_disk
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          DataCollatorForLanguageModeling, Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model

def use_cuda():
    return torch.cuda.is_available()

def maybe_lora(model):
    use_lora = os.getenv("USE_LORA", "false").lower() == "true"
    if not use_lora: 
        return model
    r = int(os.getenv("LORA_R", "8"))
    alpha = int(os.getenv("LORA_ALPHA", "16"))
    targets = os.getenv("LORA_TARGET", "q_proj,v_proj").split(",")
    config = LoraConfig(r=r, lora_alpha=alpha, target_modules=targets, bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, config)

def train():
    model_name = os.getenv("MODEL_NAME", "gpt2")
    ds_dir = "/data/ds"
    out_dir = "/artifacts/gpt2-finetuned"

    ds = load_from_disk(ds_dir)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

    model = AutoModelForCausalLM.from_pretrained(model_name)
    model = maybe_lora(model)

    lr = float(os.getenv("LEARNING_RATE", "5e-5"))
    per_device = int(os.getenv("PER_DEVICE_TRAIN_BATCH_SIZE", "2"))

    max_steps = int(os.getenv("MAX_STEPS", "0"))
    num_epochs = int(os.getenv("NUM_EPOCHS", "1"))

    args = TrainingArguments(
        output_dir=out_dir,
        learning_rate=lr,
        per_device_train_batch_size=per_device,
        per_device_eval_batch_size=per_device,
        evaluation_strategy="steps",
        eval_steps=100,
        save_steps=100,
        logging_steps=50,
        num_train_epochs=num_epochs if max_steps == 0 else 1,
        max_steps=max_steps if max_steps > 0 else -1,
        bf16=False,
        fp16=use_cuda(),
        save_total_limit=2,
        report_to="none",
        
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation", None),
        data_collator=collator,
        tokenizer=tok
    )

    trainer.train()
    metrics = trainer.evaluate()
    ppl = math.exp(metrics["eval_loss"]) if "eval_loss" in metrics else None

    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)

    return {"status": "trained", "output_dir": out_dir, "eval_perplexity": ppl}
