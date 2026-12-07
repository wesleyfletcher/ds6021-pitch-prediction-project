"""Serve the DS 6021 pitch prediction dashboard and the trained pipeline."""
from pathlib import Path
import math

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
data = ROOT / "data"
model = joblib.load(ROOT / "model.joblib")
app = FastAPI(title="Pitch Prediction")
pitch_names = {
    "CH": "Changeup", "CU": "Curveball", "FC": "Cutter",
    "FF": "Four-seam fastball", "FO": "Forkball", "FS": "Splitter",
    "KC": "Knuckle curve", "SI": "Sinker", "SL": "Slider",
    "ST": "Sweeper", "SV": "Slurve",
}
pitch_groups = {
    **dict.fromkeys(["FF", "SI", "FC"], "Fastball"),
    **dict.fromkeys(["CH", "FS", "FO"], "Offspeed"),
    **dict.fromkeys(["CU", "KC", "SL", "ST", "SV"], "Breaking"),
}
pitchers, previous_pitches = [
    {str(value) for value in encoder.categories_[0] if pd.notna(value)}
    for _, encoder, columns in model[0].transformers_
    if list(columns) in (["pitcher"], ["prev_pitch"])
]
arsenal_codes = [name.removeprefix("arsenal_") for name in model.feature_names_in_
                 if name.startswith("arsenal_")]
pitch_proportions = {}
pitcher_sides = {}
situational = data / "situational_data.csv"
raw = data / "raw_savant_data.csv"
if situational.is_file() or raw.is_file():
    if situational.is_file():
        df = pd.read_csv(situational, usecols=["pitcher", "pitcher_side", "pitch_type"])
    else:
        df = pd.read_csv(raw, usecols=["player_name", "p_throws", "pitch_type"]).rename(
            columns={"player_name": "pitcher", "p_throws": "pitcher_side"}
        )
    pitch_rates = df.groupby("pitcher")["pitch_type"].value_counts(normalize=True)
    pitch_proportions = pitch_rates[pitch_rates > .05].unstack(fill_value=0).to_dict("index")
    side_rows = df[["pitcher", "pitcher_side"]]
else:
    proportions_path = data / "pitcher_proportions.csv"
    if proportions_path.is_file():
        pitch_proportions = pd.read_csv(proportions_path, index_col="pitcher").fillna(0).to_dict("index")
    side_path = data / "pitcher_sides.csv"
    side_rows = pd.read_csv(side_path) if side_path.is_file() else None

if side_rows is not None:
    sides = side_rows[side_rows["pitcher_side"].isin(["L", "R"])]
    for pitcher, group in sides.groupby("pitcher"):
        unique = group["pitcher_side"].unique()
        if len(unique) == 1:
            pitcher_sides[pitcher] = unique[0]

# 2026 team(s) for each pitcher, in the order they pitched for them
teams_path = data / "pitcher_teams.csv"
pitcher_teams = (pd.read_csv(teams_path).set_index("pitcher")["teams"].str.split("|").to_dict()
                 if teams_path.is_file() else {})


class Situation(BaseModel):
    pitcher: str
    batter_side: str
    balls: int = Field(ge=0, le=3)
    strikes: int = Field(ge=0, le=2)
    outs: int = Field(ge=0, le=2)
    late_inning: int = bool
    runners_on: bool
    run_diff: int
    n_thruorder_pitcher: int = Field(ge=1)
    prev_pitch: str | None = None


@app.get("/")
def dashboard():
    return FileResponse(ROOT / "index.html")


def pitcher_arsenal(pitcher):
    proportions = pitch_proportions.get(pitcher, {})
    return {code for code in arsenal_codes if proportions.get(code, 0) > .05}


@app.get("/roster")
def roster():
    return {
        "pitchers": [
            {"id": pitcher, "available": pitcher in pitcher_sides and bool(pitcher_arsenal(pitcher)),
             "arsenal": sorted(pitcher_arsenal(pitcher)),
             "side": pitcher_sides.get(pitcher), "teams": pitcher_teams.get(pitcher, [])}
            for pitcher in sorted(pitchers)
        ],
        "previous": {code: pitch_names.get(code, code) for code in sorted(previous_pitches)},
    }


@app.post("/predict")
def predict(situation: Situation):
    pitcher = situation.pitcher
    if pitcher not in pitchers:
        raise HTTPException(422, "Select a pitcher from the model roster.")
    pitcher_side = pitcher_sides.get(pitcher)
    arsenal = pitcher_arsenal(pitcher)
    if not pitcher_side or not arsenal:
        raise HTTPException(503, "This pitcher’s training profile is missing.")
    if situation.batter_side not in ("L", "R"):
        raise HTTPException(422, "Select the hitter’s batting side.")
    prev_pitch = situation.prev_pitch
    if prev_pitch is not None and prev_pitch not in previous_pitches:
        raise HTTPException(422, "Select a recognized previous pitch or leave it blank.")
    baseline = pitch_proportions.get(pitcher)
    features = {
        "pitcher": pitcher, "balls": situation.balls, "strikes": situation.strikes,
        "outs": situation.outs, "runners_on": situation.runners_on,
        "late_inning": situation.late_inning,
        "same_side": pitcher_side == situation.batter_side,
        "run_diff": situation.run_diff,
        "n_thruorder_pitcher": situation.n_thruorder_pitcher,
        "prev_pitch": prev_pitch if prev_pitch is not None else np.nan,
    }
    features.update({f"arsenal_{code}": code in arsenal for code in arsenal_codes})
    X = pd.DataFrame([features], columns=model.feature_names_in_)
    X["prev_pitch"] = X["prev_pitch"].astype(object)
    proba = model.predict_proba(X)[0]
    if not np.isfinite(proba).all() or not math.isclose(float(proba.sum()), 1):
        raise HTTPException(500, "The model returned invalid probabilities.")
    rows = [{"code": code, "label": pitch_names.get(code, code),
             "group": pitch_groups.get(code, "Other"), "probability": probability,
             "baseline": baseline.get(code, 0) if baseline is not None else None}
            for code, probability in zip(model.classes_, proba, strict=True)]
    rows = [row for row in rows if row["code"] in arsenal]
    return sorted(rows, key=lambda row: row["probability"], reverse=True)
