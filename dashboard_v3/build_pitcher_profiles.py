"""Build the dashboard's lookup tables from the team's Statcast export."""
import argparse
from pathlib import Path

import pandas as pd


def build_profiles(source: Path, output: Path) -> None:
    columns = ["pitcher", "player_name", "p_throws", "pitch_type",
               "game_date", "home_team", "away_team", "inning_topbot"]
    df = pd.read_csv(source, usecols=columns)
    qualifying = df.groupby("pitcher")["pitch_type"].transform("count") >= 1000
    df = df.loc[qualifying].rename(
        columns={"pitcher": "pitcher_id", "player_name": "pitcher", "p_throws": "pitcher_side"}
    )
    pitch_rates = df.groupby("pitcher")["pitch_type"].value_counts(normalize=True)
    proportions = pitch_rates[pitch_rates > .05].unstack(fill_value=0)
    sides = df.loc[df["pitcher_side"].isin(["L", "R"]), ["pitcher", "pitcher_side"]].drop_duplicates()
    sides = sides.loc[~sides["pitcher"].duplicated(keep=False)].sort_values("pitcher")
    # Pitcher's team is the home team in the top of an inning, the away team in the bottom
    df["team"] = df["home_team"].where(df["inning_topbot"] == "Top", df["away_team"])
    first_game = df.groupby(["pitcher", "team"])["game_date"].min().reset_index()
    teams = (first_game.sort_values(["pitcher", "game_date"])
             .groupby("pitcher")["team"].agg("|".join).rename("teams"))
    output.mkdir(parents=True, exist_ok=True)
    teams.to_csv(output / "pitcher_teams.csv")
    proportions.to_csv(output / "pitcher_proportions.csv")
    sides.to_csv(output / "pitcher_sides.csv", index=False)
    print(f"{len(df):,} qualified pitch rows across {len(proportions)} pitcher profiles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    build_profiles(args.source, args.output)
