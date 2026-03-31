# MindShift (GameCalm AI)

MindShift is a Flask-based ML app that analyzes gaming behavior and returns:
- an anxiety-band prediction,
- a gamer profile cluster,
- personalized gaming and wellness recommendations,
- and a lightweight dashboard with dataset and model insights.

The project uses the GamingStudy dataset and ships with trained model artifacts in `models/`.

## Features

- End-to-end analysis via one API call: `/complete-analysis`
- Separate prediction endpoints for anxiety (`/predict`) and profile clustering (`/profile`)
- Recommendation engine based on predicted anxiety band + cluster
- Dashboard page (`/dashboard`) for dataset statistics and model metadata
- Training scripts to retrain anxiety and clustering models

## Tech Stack

- Python, Flask
- pandas, NumPy
- scikit-learn, XGBoost
- Joblib (model artifact persistence)

## Project Structure

```text
mindshift-main/
  app/                    # Flask app (routes, inference, recommendations, templates)
  core/                   # Shared pipeline/schema helpers
  scripts/                # Model training scripts
  research/               # Research/training utilities
  src/                    # Data loading/preprocessing modules
  data/raw/               # Source dataset
  models/                 # Trained artifacts (.pkl, metadata, feature lists)
  notebooks/              # EDA and experimentation notebooks
  reports/figures/        # Generated analysis visuals
  run.py                  # Flask entry point
  requirements.txt        # Python dependencies
```

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies.
3. Run the Flask app.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python run.py
```

App will run locally at `http://127.0.0.1:5000/`.

## Train / Retrain Models

Run from the project root:

```bash
python scripts/train_all.py
```

Or run individually:

```bash
python scripts/train_anxiety.py
python scripts/train_clustering.py
```

Artifacts are saved in `models/`.

## API Endpoints

- `GET /` - Web form UI
- `GET /dashboard` - Dashboard view
- `GET /health` - Health check
- `POST /predict` - Anxiety prediction
- `POST /profile` - Gamer profile prediction
- `POST /recommendations` - Recommendations from `cluster_id` + `anxiety_band`
- `POST /complete-analysis` - Anxiety + profile + recommendations in one response

### Example Request (`/complete-analysis`)

```json
{
  "Hours": 10,
  "Age": 25,
  "Gender": "Male",
  "Playstyle": "Singleplayer",
  "earnings": "I play for fun",
  "whyplay": "having fun",
  "Work": "Employed",
  "Degree": "Bachelor",
  "streams": 0,
  "Narcissism": 15,
  "SPIN_T": 10,
  "SWL_T": 20
}
```

## Test Scripts

Basic local inference checks:

```bash
python test_inference.py
python test_inference_diverse.py
```

## Notes

- Outputs are informational only and are **not** medical diagnoses.
- If model files are missing or outdated, run the training scripts before using inference endpoints.
