# Pitch Prediction | UVA MSDS

The dashboard serves the group's fitted multinomial logistic regression pipeline over FastAPI. Select a pitcher and game situation to see the predicted distribution across 11 pitch types.

## Run locally

Use Python 3.12. From the directory containing `app.py`:

```bash
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open http://127.0.0.1:8000. The included `model.joblib` was created using scikit-learn 1.6.1.

## Pitcher profiles

Selecting a pitcher supplies the throwing hand and repertoire automatically. The app matches names against the fitted pitcher encoder and sets each repertoire flag using the notebook's strictly greater than 5% historical pitch usage cutoff. Historical usage excludes rare pitches from the displayed reference, so the reference percentages can add to less than 100%. The predictions are the original fitted model probabilities across all pitch classes.

The included tables were rebuilt from 490,925 qualified Baseball Savant regular-season pitch records, matching the notebook’s row count. Names were matched by Statcast pitcher ID using the Baseball Savant pitch arsenal leaderboard, then checked against all 266 names in the saved pipeline.

The app can read either the group's `data/situational_data.csv` or `data/raw_savant_data.csv`. It can also read the smaller lookup tables `data/pitcher_proportions.csv` and `data/pitcher_sides.csv`. To regenerate those tables from the original export:

```bash
python build_pitcher_profiles.py data/raw_savant_data.csv
```

To reproduce the input CSV with the same download dates as the team, install `pybaseball` and run the following from the app directory. The build script then applies the notebook's 1,000-pitch minimum by Statcast pitcher ID and saves the two lookup tables.

```python
from pathlib import Path
from pybaseball import statcast

Path("data").mkdir(exist_ok=True)
pitch_data = statcast(start_dt="2026-03-25", end_dt="2026-09-27", verbose=False)
pitch_data.to_csv("data/raw_savant_data.csv", index=False)
```

Restart the app after replacing data files.

The model combines the three bases into one runner flag and treats inning seven and later as late innings. Run differential is from the pitching team's perspective. A missing previous pitch uses the encoder's trained missing-value category.

## Public deployment

The rubric requires a public URL. In a Python web service such as Render, use this directory as the service root, choose Python 3.12, set the build command to `pip install -r requirements.txt`, and set the start command to `uvicorn app:app --host 0.0.0.0 --port $PORT`. Open the service URL and submit a prediction before adding the link to the project repository.

**Live dashboard:** Not deployed yet (https://ds6021-pitch-prediction-project.onrender.com serves `dashboard_v2`). Deploy this directory as its own Render service and put that URL here.

## Generative AI disclosure

ChatGPT generated `app.py`, `index.html`, `requirements.txt`, `build_pitcher_profiles.py`, and this README. It used the supplied notebook text and fitted pipeline to map form inputs to the original features and pitch labels, then used the approved preview and Tabler's dashboard layout as design references. It did not retrain the model or change its probabilities.

Verification used the supplied model with scikit-learn 1.6.1. The checks covered the rendered page response, the 266-pitcher roster, explicit and missing previous pitches, differences across two game situations, 11 probabilities totaling 1, and validation of invalid outs and unknown pitchers. I also verified a prediction for every pitcher and ran two scenarios through the dashboard in a mobile-width Chromium session.
