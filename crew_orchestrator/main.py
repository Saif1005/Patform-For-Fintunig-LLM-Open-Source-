from fastapi import FastAPI
from crewai import Agent, Task, Crew , LLM 
import ollama 
from tools import call_prepare_data, call_train, call_evaluate

app = FastAPI()

# Définition des "agents" CrewAI (orchestrés dans ce service)
LLM = ollama() 
data_agent = Agent(
    name="Data Curator",
    role="Préparation du dataset GPT-2",
    goal="Fournir un dataset tokenisé prêt pour le causal LM",
    backstory="Spécialiste du nettoyage et tokenisation.",
    verbose=True
)

trainer_agent = Agent(
    name="Trainer",
    role="Fine-tuning GPT-2",
    goal="Entraîner GPT-2 sur le dataset et sauvegarder le modèle.",
    backstory="Ingénieur GPU adepte de PEFT.",
    verbose=True
)

eval_agent = Agent(
    name="Evaluator",
    role="Évaluer le modèle",
    goal="Calculer la perplexité et produire un échantillon de génération.",
    backstory="Chercheur NLPer.",
    verbose=True
)

@app.post("/run_pipeline")
def run_pipeline():
    t1 = Task(description="Préparer le dataset", expected_output="Dataset prêt", agent=data_agent)
    t2 = Task(description="Entraîner GPT-2", expected_output="Modèle finetuné", agent=trainer_agent)
    t3 = Task(description="Évaluer GPT-2", expected_output="Perplexité + sample", agent=eval_agent)

    crew = Crew(agents=[data_agent, trainer_agent, eval_agent], tasks=[t1, t2, t3], verbose=True)

    # Ici, on appelle nos services HTTP via des "tools" Python
    prep = call_prepare_data()
    train = call_train()
    eval_ = call_evaluate()

    return {"prepare": prep, "train": train, "eval": eval_}
