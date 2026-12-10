# Explainable AI for Medical Diagnosis (prototype)
Backend: `cd backend && python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && uvicorn main:app --reload --port 8000`
Frontend: `cd frontend && npm install && npm run dev`  -> http://localhost:5173
API docs: http://localhost:8000/docs
Real data/weights: backend/data/diabetes.csv (Pima columns + Outcome), backend/weights/pneumonia_resnet18.pt
