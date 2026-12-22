install:  ; pip install -r requirements.txt
pipeline: ; python pipeline.py
dashboard:; streamlit run app/dashboard.py
api:      ; uvicorn api.main:app --reload --port 8000
test:     ; pytest -q
kaggle:   ; python pipeline.py --data data/raw/water_potability.csv --out outputs/kaggle
