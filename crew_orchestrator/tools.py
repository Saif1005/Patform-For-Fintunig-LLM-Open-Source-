import requests

def call_prepare_data():
    r = requests.post("http://agent_data:8000/prepare_data", timeout=600)
    r.raise_for_status()
    return r.json()

def call_train():
    r = requests.post("http://agent_trainer:8000/train", timeout=36000)
    r.raise_for_status()
    return r.json()

def call_evaluate():
    r = requests.post("http://agent_eval:8000/evaluate", timeout=600)
    r.raise_for_status()
    return r.json()
