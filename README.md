# ds6021-pitch-prediction-project
DS6021 Final Project - Predicting next pitch from MLB data - **Wesley Fletcher, Henry Jones, Austin Alvarado, Ryan Jamison**

**Dashboard:** https://ds6021-pitch-prediction-project.onrender.com/

**Raw dataset:**
- downloaded from [MLB Baseball Savant](https://baseballsavant.mlb.com/statcast_search?hfGT=R%7C&hfSea=2026%7C&player_type=pitcher&group_by=name&min_pitches=1000&sort_col=pitches&sort_order=desc#results) using `pybaseball` : All pitches from 2026 for any pitcher with at least 1000 pitches thrown.
- also saved in S3 Bucket: [raw_savant_data.csv](https://pitch-prediction-msds-s3-bucket-162655823215-us-east-2-an.s3.us-east-2.amazonaws.com/raw_savant_data.csv)

**Generative AI disclosure:**

ChatGpt and Claude were used to generate and edit `app.py`, `index.html`, `requirements.txt`, and `build_pitcher_profiles.py` for each of the dashboard versions. ChatGpt was used to create the initial framework using the `model_development.ipynb`, cleaned data, and Tabler's dashboard layout as a reference. Claude was then used to make edits such as adding a search bar, changing the feature tabs, and making the dashboard more presentable in v2 and v3. 
