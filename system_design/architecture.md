
Includes:

- Data ingestion  
- Training pipeline  
- Inference flow  
- Monitoring  
- Drift detection  
- Retraining strategy  
- Architecture diagram  

---

## Reproducibility

- Dataset, models & pipeline tracked with DVC  
- Parameters stored in `params.yaml`  
- Experiments tracked with MLflow  
- Deterministic training using random seeds  

---

## How to Run

### Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
