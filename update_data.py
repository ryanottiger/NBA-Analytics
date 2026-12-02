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

minute_parts = games['minutes'].astype(str).str.split(':', expand=True)
games['GameMinutes'] = (pd.to_numeric(minute_parts[0], errors='coerce') + pd.to_numeric(minute_parts[1], errors='coerce') / 60) / 5
valid = games['GameMinutes'].isin([48, 53, 58, 63, 68, 73])
games['GameMinutes'] = games['GameMinutes'].where(valid)
games['GameMinutes'] = games.groupby('GAME_ID')['GameMinutes'].transform('max')
missing = games['GameMinutes'].isna()
if missing.any():
    print('Warning: estimating missing game durations at 48 minutes:')
    print(games.loc[missing, ['GAME_ID', 'TEAM_NAME', 'minutes']].to_string(index=False))
    games['GameMinutes'] = games['GameMinutes'].fillna(48)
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
print('Latest game:', games['GAME_DATE'].max())

def calculate_ratings(data):
    data = data.copy()
    avg = 100 * data['PTS'].sum() / data['GAME_POSS'].sum()
    totals = data.groupby('TEAM_NAME').agg(PTS=('PTS', 'sum'), OPP_PTS=('OPP_PTS', 'sum'), POSS=('GAME_POSS', 'sum'), Minutes=('GameMinutes', 'sum'), GP=('GAME_ID', 'nunique'), Wins=('WIN', 'sum'))
    r = pd.DataFrame(index=totals.index)
    r['ORtg'] = 100 * totals['PTS'] / totals['POSS']
    r['DRtg'] = 100 * totals['OPP_PTS'] / totals['POSS']
    r['NetRtg'] = r['ORtg'] - r['DRtg']
    r['AdjO'] = r['ORtg']
    r['AdjD'] = r['DRtg']
    r['Pace'] = 48 * totals['POSS'] / totals['Minutes']
    r['WinPct'] = totals['Wins'] / totals['GP']
    r['GP'] = totals['GP']
    for i in range(100):
        data['WeightedO'] = (data['ORtg'] - data['OPPONENT'].map(r['AdjD']) + avg) * data['GAME_POSS']
        data['WeightedD'] = (data['DRtg'] - data['OPPONENT'].map(r['AdjO']) + avg) * data['GAME_POSS']
        new_o = data.groupby('TEAM_NAME')['WeightedO'].sum() / totals['POSS']
        new_d = data.groupby('TEAM_NAME')['WeightedD'].sum() / totals['POSS']
        new_o += avg - np.average(new_o, weights=totals['POSS'])
        new_d += avg - np.average(new_d, weights=totals['POSS'])
        r['AdjO'] = 0.5 * r['AdjO'] + 0.5 * new_o
        r['AdjD'] = 0.5 * r['AdjD'] + 0.5 * new_d
    r['AdjNet'] = r['AdjO'] - r['AdjD']
    return r
print('Ratings function created successfully.')

backtest_data = games.copy()
opponents = games[['GAME_ID', 'TEAM_ID', 'TEAM_NAME']].rename(columns={'TEAM_ID': 'OPP_ID', 'TEAM_NAME': 'OPPONENT'})
backtest_data = backtest_data.merge(opponents, on='GAME_ID')
backtest_data = backtest_data[backtest_data['TEAM_ID'] != backtest_data['OPP_ID']].copy()
backtest_data = backtest_data.sort_values('GAME_DATE')
print('Games:', backtest_data['GAME_ID'].nunique())
print('Game days:', backtest_data['GAME_DATE'].nunique())

results = []
dates = sorted(backtest_data['GAME_DATE'].unique())
for date in dates:
    training = backtest_data[backtest_data['GAME_DATE'] < date].copy()
    testing = backtest_data[(backtest_data['GAME_DATE'] == date) & (backtest_data['side'] == 'home')]
    if training['TEAM_NAME'].nunique() < 30:
        continue
    r = calculate_ratings(training)
    previous_home = training[training['side'] == 'home'].copy()
    expected = (previous_home['TEAM_NAME'].map(r['AdjNet']) - previous_home['OPPONENT'].map(r['AdjNet'])) * previous_home['GAME_POSS'] / 100
    hca = (previous_home['PTS'] - previous_home['OPP_PTS'] - expected).mean()
    for _, game in testing.iterrows():
        home = game['TEAM_NAME']
        away = game['OPPONENT']
        if r.loc[home, 'GP'] < 5 or r.loc[away, 'GP'] < 5:
            continue
        pace = (r.loc[home, 'Pace'] + r.loc[away, 'Pace']) / 2
        predicted = (r.loc[home, 'AdjNet'] - r.loc[away, 'AdjNet']) * pace / 100 + hca
        raw_prediction = (r.loc[home, 'NetRtg'] - r.loc[away, 'NetRtg']) * pace / 100 + hca
        record_prediction = r.loc[home, 'WinPct'] >= r.loc[away, 'WinPct']
        actual = game['PTS'] - game['OPP_PTS']
        results.append({'Date': date, 'Home': home, 'Away': away, 'PredictedMargin': predicted, 'ActualMargin': actual, 'RawMargin': raw_prediction, 'ModelCorrect': (predicted >= 0) == (actual > 0), 'RawCorrect': (raw_prediction >= 0) == (actual > 0), 'RecordCorrect': record_prediction == (actual > 0), 'HomeCorrect': actual > 0})
backtest = pd.DataFrame(results)
print('Backtested games:', len(backtest))

errors = backtest['ActualMargin'] - backtest['PredictedMargin']
raw_errors = backtest['ActualMargin'] - backtest['RawMargin']
print('TRUE BACKTEST RESULTS')
print('--------------------------')
print('Games evaluated:', len(backtest))
print('Winner accuracy:', f"{backtest['ModelCorrect'].mean():.2%}")
print('Adjusted model MAE:', round(errors.abs().mean(), 2))
print('Raw model MAE:', round(raw_errors.abs().mean(), 2))
print('Adjusted model RMSE:', round(np.sqrt((errors ** 2).mean()), 2))
print('Raw model RMSE:', round(np.sqrt((raw_errors ** 2).mean()), 2))
print('Out-of-sample margin standard deviation:', round(errors.std(), 2))

factor_columns = ['GAME_ID', 'TEAM_ID', 'FGA', 'field_goals_made', 'three_pointers_made', 'FTA', 'free_throws_made', 'TOV', 'OREB', 'rebounds_defensive']
opponent_stats = games[factor_columns].copy()
opponent_stats = opponent_stats.rename(columns={col: 'Opp_' + col for col in factor_columns if col != 'GAME_ID'})
factors = games.merge(opponent_stats, on='GAME_ID')
factors = factors[factors['TEAM_ID'] != factors['Opp_TEAM_ID']].copy()
columns = [col for col in factor_columns if col not in ['GAME_ID', 'TEAM_ID']]
totals = factors.groupby('TEAM_NAME')[columns + ['Opp_' + col for col in columns]].sum()
four_factors = pd.DataFrame(index=totals.index)
for prefix, label in [('', 'Off'), ('Opp_', 'Def')]:
    t = totals
    other = 'Opp_' if prefix == '' else ''
    four_factors[label + '_eFG'] = (t[prefix + 'field_goals_made'] + 0.5 * t[prefix + 'three_pointers_made']) / t[prefix + 'FGA']
    four_factors[label + '_TOV'] = t[prefix + 'TOV'] / (t[prefix + 'FGA'] + 0.44 * t[prefix + 'FTA'] + t[prefix + 'TOV'])
    four_factors[label + '_ORB'] = t[prefix + 'OREB'] / (t[prefix + 'OREB'] + t[other + 'rebounds_defensive'])
    four_factors[label + '_FTR'] = t[prefix + 'free_throws_made'] / t[prefix + 'FGA']

higher_is_better = ['Off_eFG', 'Off_ORB', 'Off_FTR', 'Def_TOV']
for column in list(four_factors.columns):
    four_factors[column + '_Rank'] = four_factors[column].rank(ascending=column not in higher_is_better, method='min').astype(int)

def stabilize_ratings(r, prior_games=10):
    r = r.copy()
    weight = r['GP'] / (r['GP'] + prior_games)
    r['StabilizedNet'] = r['AdjNet'] * weight
    return r
stabilized = stabilize_ratings(calculate_ratings(backtest_data))

stabilized_results = []
for date in sorted(backtest_data['GAME_DATE'].unique()):
    training = backtest_data[backtest_data['GAME_DATE'] < date].copy()
    testing = backtest_data[(backtest_data['GAME_DATE'] == date) & (backtest_data['side'] == 'home')]
    if training['TEAM_NAME'].nunique() < 30:
        continue
    r = stabilize_ratings(calculate_ratings(training))
    previous_home = training[training['side'] == 'home']
    expected = (previous_home['TEAM_NAME'].map(r['AdjNet']) - previous_home['OPPONENT'].map(r['AdjNet'])) * previous_home['GAME_POSS'] / 100
    hca = (previous_home['PTS'] - previous_home['OPP_PTS'] - expected).mean()
    for _, game in testing.iterrows():
        home = game['TEAM_NAME']
        away = game['OPPONENT']
        if r.loc[home, 'GP'] < 5 or r.loc[away, 'GP'] < 5:
            continue
        pace = (r.loc[home, 'Pace'] + r.loc[away, 'Pace']) / 2
        predicted = (r.loc[home, 'StabilizedNet'] - r.loc[away, 'StabilizedNet']) * pace / 100 + hca
        actual = game['PTS'] - game['OPP_PTS']
        stabilized_results.append({'Date': date, 'Home': home, 'Away': away, 'PredictedMargin': predicted, 'ActualMargin': actual, 'Correct': (predicted >= 0) == (actual > 0)})
stabilized_backtest = pd.DataFrame(stabilized_results)
print('Games tested:', len(stabilized_backtest))

v2_errors = stabilized_backtest['ActualMargin'] - stabilized_backtest['PredictedMargin']
model_comparison = pd.DataFrame({'Model': ['Raw Net Rating', 'V1 - Opponent Adjusted', 'V2 - Stabilized'], 'Accuracy': [backtest['RawCorrect'].mean(), backtest['ModelCorrect'].mean(), stabilized_backtest['Correct'].mean()], 'MAE': [raw_errors.abs().mean(), errors.abs().mean(), v2_errors.abs().mean()], 'RMSE': [np.sqrt((raw_errors ** 2).mean()), np.sqrt((errors ** 2).mean()), np.sqrt((v2_errors ** 2).mean())]})

luck = master.set_index('TEAM_NAME')[['W', 'L', 'WinPct', 'ORtg', 'DRtg']].copy()
exponent = 14
luck['ExpectedWinPct'] = luck['ORtg'] ** exponent / (luck['ORtg'] ** exponent + luck['DRtg'] ** exponent)
luck['Luck'] = luck['WinPct'] - luck['ExpectedWinPct']
luck['ExpectedWins'] = luck['ExpectedWinPct'] * (luck['W'] + luck['L'])
luck['WinsAboveExpected'] = luck['W'] - luck['ExpectedWins']
luck['Luck_Rank'] = luck['Luck'].rank(ascending=False, method='min').astype(int)

master_extended = master.merge(four_factors.reset_index(), on="TEAM_NAME", validate="one_to_one").merge(luck[["Luck", "Luck_Rank"]].reset_index(), on="TEAM_NAME", validate="one_to_one").sort_values("AdjNet", ascending=False).reset_index(drop=True)
master_extended.index += 1
master_extended.index.name = "Rank"
assert len(master_extended) == 30
assert games["GAME_DATE"].notna().all()
assert len(backtest) == len(stabilized_backtest) and len(backtest) > 0
assert np.isfinite(master_extended.select_dtypes(include="number").to_numpy(dtype=float)).all()
assert np.isfinite(model_comparison[["Accuracy", "MAE", "RMSE"]].to_numpy()).all()
if Path("nba_rankings.csv").exists():
    old = pd.read_csv("nba_rankings.csv")
    assert master_extended["GP"].sum() >= old["GP"].sum(), "Source has fewer games than published data"
master_extended.to_csv("nba_rankings.csv", index=True)
model_comparison.to_csv("nba_model_performance.csv", index=False)
print("Updated through", games["GAME_DATE"].max())

print("Published CSV game count:", int(master_extended["GP"].sum() / 2))
