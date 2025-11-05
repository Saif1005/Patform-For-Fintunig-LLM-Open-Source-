from fastapi import FastAPI
from train import train

app = FastAPI()

@app.post("/train")
def run_train():
    result = train()
    return result
