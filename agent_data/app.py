import os
from fastapi import FastAPI
from datasets import load_dataset
from transformers import AutoTokenizer

app = FastAPI()

@app.post("/prepare_data")
def prepare_data():
    model_name = os.getenv("MODEL_NAME", "gpt2")
    dataset_name = os.getenv("DATASET_NAME", "wikitext")
    dataset_config = os.getenv("DATASET_CONFIG", "wikitext-2-raw-v1")
    out_dir = "/data/ds"  # datasets.save_to_disk

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = load_dataset(dataset_name, dataset_config)
    # tokenization pour causal LM
    def tok_fn(examples):
        return tok(examples["text"], truncation=True, max_length=512 ,clean_up_tokenization_spaces=True)

    ds_tok = ds.map(tok_fn, batched=True, remove_columns=["text"])
    ds_tok.save_to_disk(out_dir)

    return {"status": "ok", "dataset_dir": out_dir}
