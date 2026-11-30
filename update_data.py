# Automated NBA ratings, adapted from the Colab notebook.
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)

import pandas as pd
url = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_team_boxscores/team_boxscores_2027.csv'
games = pd.read_csv(url, dtype={'game_id': str})
games = games[games['game_id'].str.startswith('002')].copy()
games = games.rename(columns={'game_id': 'GAME_ID', 'team_id': 'TEAM_ID', 'team_name': 'TEAM_NAME', 'points': 'PTS', 'field_goals_attempted': 'FGA', 'rebounds_offensive': 'OREB', 'turnovers': 'TOV', 'free_throws_attempted': 'FTA', 'plus_minus_points': 'PLUS_MINUS'})
print('Teams:', games['TEAM_ID'].nunique())
print('Games:', games['GAME_ID'].nunique())

games['POSSESSIONS'] = games['FGA'] - games['OREB'] + games['TOV'] + 0.44 * games['FTA']
games['OPP_PTS'] = games['PTS'] - games['PLUS_MINUS']
games['GAME_POSS'] = games.groupby('GAME_ID')['POSSESSIONS'].transform('mean')
games['ORtg'] = 100 * games['PTS'] / games['GAME_POSS']
games['DRtg'] = 100 * games['OPP_PTS'] / games['GAME_POSS']
games['NetRtg'] = games['ORtg'] - games['DRtg']

rankings = games.groupby('TEAM_NAME').agg(GP=('GAME_ID', 'nunique'), PTS=('PTS', 'sum'), OPP_PTS=('OPP_PTS', 'sum'), POSS=('GAME_POSS', 'sum'))
rankings['ORtg'] = 100 * rankings['PTS'] / rankings['POSS']
rankings['DRtg'] = 100 * rankings['OPP_PTS'] / rankings['POSS']
rankings['NetRtg'] = rankings['ORtg'] - rankings['DRtg']
rankings = rankings.sort_values('NetRtg', ascending=False)
rankings = rankings.reset_index()
rankings.index = rankings.index + 1
rankings.index.name = 'Rank'

import numpy as np
assert games.groupby('GAME_ID').size().eq(2).all()
assert not games.duplicated(['GAME_ID', 'TEAM_ID']).any()
opponents = games[['GAME_ID', 'TEAM_ID', 'TEAM_NAME']].rename(columns={'TEAM_ID': 'OPP_ID', 'TEAM_NAME': 'OPPONENT'})
model = games.merge(opponents, on='GAME_ID')
model = model[model['TEAM_ID'] != model['OPP_ID']].copy()

league_avg = 100 * model['PTS'].sum() / model['GAME_POSS'].sum()
ratings = rankings.set_index('TEAM_NAME')[['ORtg', 'DRtg']].copy()
ratings.columns = ['AdjO', 'AdjD']
for iteration in range(100):
    model['OppAdjO'] = model['OPPONENT'].map(ratings['AdjO'])
    model['OppAdjD'] = model['OPPONENT'].map(ratings['AdjD'])
    model['AdjO_Game'] = model['ORtg'] - model['OppAdjD'] + league_avg
    model['AdjD_Game'] = model['DRtg'] - model['OppAdjO'] + league_avg
    model['WeightedO'] = model['AdjO_Game'] * model['GAME_POSS']
    model['WeightedD'] = model['AdjD_Game'] * model['GAME_POSS']
    totals = model.groupby('TEAM_NAME').agg(Offense=('WeightedO', 'sum'), Defense=('WeightedD', 'sum'), Possessions=('GAME_POSS', 'sum'))
    new_ratings = pd.DataFrame({'AdjO': totals['Offense'] / totals['Possessions'], 'AdjD': totals['Defense'] / totals['Possessions']})
    for column in ['AdjO', 'AdjD']:
        new_ratings[column] += league_avg - np.average(new_ratings[column], weights=totals['Possessions'])
    ratings = 0.5 * ratings + 0.5 * new_ratings
ratings['AdjNet'] = ratings['AdjO'] - ratings['AdjD']
ratings = ratings.sort_values('AdjNet', ascending=False)

final_rankings = rankings.merge(ratings.reset_index(), on='TEAM_NAME')
final_rankings = final_rankings.sort_values('AdjNet', ascending=False).reset_index(drop=True)
final_rankings.index += 1
final_rankings.index.name = 'Rank'

model['OppAdjNet'] = model['OPPONENT'].map(ratings['AdjNet'])
sos = model.groupby('TEAM_NAME').agg(SOS=('OppAdjNet', 'mean'))
sos['SOS_Rank'] = sos['SOS'].rank(ascending=False, method='min').astype(int)

minute_parts = games["minutes"].astype(str).str.split(":", expand=True)

games["GameMinutes"] = (
    pd.to_numeric(minute_parts[0], errors="coerce")
    + pd.to_numeric(minute_parts[1], errors="coerce") / 60
) / 5

valid = games["GameMinutes"].isin([48, 53, 58, 63, 68, 73])

games["GameMinutes"] = games["GameMinutes"].where(valid)

games["GameMinutes"] = games.groupby(
    "GAME_ID"
)["GameMinutes"].transform("max")

missing = games["GameMinutes"].isna().sum()

print("Missing team-game durations:", missing)

if missing:
    print("Warning: Unverified game durations:")
    print(games.loc[
        games["GameMinutes"].isna(),
        ["GAME_ID", "TEAM_NAME", "minutes"]
    ].to_string(index=False))

    games["GameMinutes"] = games["GameMinutes"].fillna(48)

    print("Missing durations estimated at 48 minutes.")


tempo = games.groupby('TEAM_NAME').agg(TotalPossessions=('GAME_POSS', 'sum'), TotalMinutes=('GameMinutes', 'sum'))
tempo['Pace'] = 48 * tempo['TotalPossessions'] / tempo['TotalMinutes']
tempo['Pace_Rank'] = tempo['Pace'].rank(ascending=False, method='min').astype(int)

games['WIN'] = (games['PTS'] > games['OPP_PTS']).astype(int)
games['LOSS'] = (games['PTS'] < games['OPP_PTS']).astype(int)
records = games.groupby('TEAM_NAME').agg(W=('WIN', 'sum'), L=('LOSS', 'sum'))
records['Record'] = records['W'].astype(str) + '-' + records['L'].astype(str)
records['WinPct'] = records['W'] / (records['W'] + records['L'])

master = final_rankings.merge(sos.reset_index(), on="TEAM_NAME", validate="one_to_one").merge(tempo[["Pace", "Pace_Rank"]].reset_index(), on="TEAM_NAME", validate="one_to_one").merge(records.reset_index(), on="TEAM_NAME", validate="one_to_one")
assert games["TEAM_NAME"].nunique() == 30
assert (games["GameMinutes"] > 0).all()
assert (games["GAME_POSS"] > 0).all()

import pandas as pd
url = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_team_game_logs/team_game_logs_2027.csv'
game_logs = pd.read_csv(url, dtype=str)
game_logs.columns = game_logs.columns.str.upper()
print('Rows retrieved:', len(game_logs))
print('Available columns:', game_logs.columns.tolist())

schedule = game_logs[['GAME_ID', 'GAME_DATE']].copy()
schedule['GAME_ID'] = schedule['GAME_ID'].str.zfill(10)
schedule['GAME_DATE'] = pd.to_datetime(schedule['GAME_DATE'], errors='raise')
schedule = schedule.drop_duplicates()
games['GAME_ID'] = games['GAME_ID'].astype(str).str.zfill(10)
games = games.drop(columns=['GAME_DATE'], errors='ignore').merge(schedule, on='GAME_ID', how='left', validate='many_to_one')
print('Total games:', games['GAME_ID'].nunique())
print('Games missing dates:', games.loc[games['GAME_DATE'].isna(), 'GAME_ID'].nunique())
print('Earliest game:', games['GAME_DATE'].min())
