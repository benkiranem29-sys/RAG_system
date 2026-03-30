# HERMES ViDoRe Agentic Multimodal RAG

## Architecture
![Architecture](docs/hermes_architecture.svg)

---

## Description
Pipeline RAG multimodal combinant :
- Retrieval texte (markdown ViDoRe)
- Retrieval visuel (VDR avec ColPali)
- Fusion hybride (alpha)
- Agent LangGraph

---

## Installation
pip install -r requirements/cpu.txt
pip install -e .

---

## Lancer Qdrant
docker compose -f docker/docker-compose.qdrant.yml up -d

---

## Pipeline

### 1. Télécharger ViDoRe
python scripts/00_download_vidore.py

### 2. Index texte
python scripts/01_build_text_index.py --config configs/default.yaml

### 3. Index VDR
python scripts/02_build_vdr_index.py --config configs/default.yaml

### 4. Tune alpha
python scripts/03_tune_alpha.py --config configs/default.yaml --limit 200

### 5. Eval
python scripts/04_eval_ndcg5.py --mode text
python scripts/04_eval_ndcg5.py --mode vdr
python scripts/04_eval_ndcg5.py --mode hybrid

### 6. Agent
python scripts/06_run_agent_cli.py --config configs/default.yaml --query "Quel est le temps moyen au diagnostic ?"
python scripts/06_run_agent_cli.py --config configs/default.yaml --query "Y a-t-il un signal hépatique émergent associé au médicament ?"

---

## Résultats attendus
text < vdr < hybrid

---

## Outputs
outputs/
- alpha_tuning.*
- eval_text/
- eval_vdr/
- eval_hybrid/

---

## Tests
pytest tests/

---

## Notes
- ViDoRe déjà prétraité
- VDR dépend GPU + HuggingFace
