import math, torch, os
from fastapi import FastAPI
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments

app = FastAPI()

@app.post("/evaluate")
def evaluate():
    model_dir = "/artifacts/gpt2-finetuned"
    ds_dir = "/data/ds"

    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_dir)
    ds = load_from_disk(ds_dir)

    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)
    args = TrainingArguments(output_dir="/artifacts/eval", per_device_eval_batch_size=2, report_to="none")
    trainer = Trainer(model=model, args=args, eval_dataset=ds.get("validation", None),
                      data_collator=collator, tokenizer=tok)
    metrics = trainer.evaluate()
    ppl = math.exp(metrics["eval_loss"]) if "eval_loss" in metrics else None

    # génération d'un échantillon
    prompt = "Once upon a time"
    inputs = tok(prompt, return_tensors="pt")
    if torch.cuda.is_available(): model = model.cuda(); inputs = {k: v.cuda() for k,v in inputs.items()}
    gen_ids = model.generate(**inputs, max_length=60, do_sample=True, top_p=0.95, top_k=50)
    sample = tok.decode(gen_ids[0], skip_special_tokens=True)

    return {"perplexity": ppl, "sample": sample}
