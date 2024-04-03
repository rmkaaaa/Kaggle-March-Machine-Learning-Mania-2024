from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

out = Path('output')
out.mkdir(exist_ok=True)
def read(event, name):
    return pd.read_csv(f'data/{event}{name}.csv')

# %% Regular season from both sides | Регулярный сезон с позиции каждой команды
def regular(event, last):
    g = read(event, 'RegularSeasonCompactResults').query('Season <= @last')
    margin = g.WScore - g.LScore
    return pd.concat([pd.DataFrame(dict(year=g.Season, team=g.WTeamID, opp=g.LTeamID,
                                        win=1, margin=margin)),
                      pd.DataFrame(dict(year=g.Season, team=g.LTeamID, opp=g.WTeamID,
                                        win=0, margin=-margin))], ignore_index=True)

print(regular('M', 2022).shape, regular('W', 2022).shape)
# %% Team form and opponents | Форма команд и соперники
def ratings(event, last):
    games = regular(event, last)
    means = games.groupby(['year', 'team'])[['win', 'margin']].mean()
    games = games.join(means.win.rename('strength'), on=['year', 'opp'])
    means['schedule'] = games.groupby(['year', 'team']).strength.mean()
    seeds = read(event, 'NCAATourneySeeds').query('Season <= @last').copy()
    seeds['seed'] = seeds.Seed.str[1:3].astype(int)
    return means.join(seeds.set_index(['Season','TeamID']).seed.rename_axis(['year','team']), how='inner')

print(ratings('W', 2022).describe().round(3))
# %% Matchups after play-ins | Матчи после предварительного раунда
def history(event, last):
    g = read(event, 'NCAATourneyCompactResults').query('Season <= @last')
    seeds = read(event, 'NCAATourneySeeds').set_index(['Season', 'TeamID']).Seed
    def slot(col):
        return seeds.loc[pd.MultiIndex.from_arrays([g.Season, g[col]])].str[:3].to_numpy()
    g = g[slot('WTeamID') != slot('LTeamID')]
    stats = ratings(event, last)
    def side(col):
        idx = pd.MultiIndex.from_arrays([g.Season, g[col]])
        return stats.loc[idx].reset_index(drop=True)
    delta = side('WTeamID') - side('LTeamID')
    y = (g.WTeamID < g.LTeamID).astype(int).to_numpy()
    return delta.mul(2*y-1, axis=0).assign(target=y, year=g.Season.to_numpy(), event=event)

games = pd.concat([history(e, 2022) for e in 'MW'], ignore_index=True)
assert not games.isna().any().any()
print(games.groupby('event').size())
# %% Walk forward | Проверка по сезонам
years = [2017, 2018, 2019, 2021, 2022]
trials, features = {}, {}
def fit(rows, cols):
    x, y = rows[cols], rows.target
    model = make_pipeline(StandardScaler(), LogisticRegression(fit_intercept=False))
    return model.fit(pd.concat([x, -x]), pd.concat([y, 1-y]))

def compare(name, cols):
    scores = {}
    for year in years:
        past, current = games[games.year < year], games[games.year == year]
        p = fit(past, cols).predict_proba(current[cols])[:, 1] if cols else .5
        scores[str(year)] = float(((p-current.target)**2).mean())
    features[name] = cols
    trials[name] = dict(brier=float(np.mean(list(scores.values()))), **scores)
    print(name, round(trials[name]['brier'], 6))

compare('coin', [])
# %% Seed difference | Разница посева
compare('seeds', ['seed'])
# %% Winning record | Доля побед
compare('record', ['seed', 'win'])
# %% Score margin | Разница очков
compare('margin', ['seed', 'win', 'margin'])
# %% Strength of schedule | Сила соперников
compare('opponents', ['seed', 'win', 'margin', 'schedule'])
best = min(trials, key=lambda k: trials[k]['brier'])
cols = features[best]
print(best, cols)
# %% Test on 2023 | Тест на сезоне 2023
test = pd.concat([history(e, 2023).query('year == 2023') for e in 'MW'], ignore_index=True)
prob = fit(games, cols).predict_proba(test[cols])[:, 1]
errors = (test.target - prob)**2
trials['holdout'] = dict(model=best, brier=float(errors.mean()), **errors.groupby(test.event).mean().to_dict())
print(len(test), trials['holdout'])
# %% Final field | Итоговый состав
field = read('', '2024_tourney_seeds')
sample = read('', 'sample_submission')
model = fit(pd.concat([games, test]), cols)
assert field.groupby('Tournament').Seed.nunique().tolist() == [64, 64]
print(sample.groupby(['Tournament', 'Bracket']).size())
# %% Propagate winners | Продвижение победителей по сетке
def bracket(event):
    ids = field.query('Tournament == @event').set_index('Seed').TeamID
    r = ratings(event, 2024).loc[2024].loc[ids.tolist(), cols]
    r.index = ids.index
    slots = read(event, 'NCAATourneySlots').query('Season == 2024 and Slot.str.startswith("R")', engine='python')
    winners = {s:s for s in ids.index}
    for row in slots.sort_values('Slot').itertuples():
        a, b = winners[row.StrongSeed], winners[row.WeakSeed]
        p = model.predict_proba((r.loc[a]-r.loc[b]).to_frame().T)[0, 1]
        winners[row.Slot] = a if p >= .5 else b
    return winners

submission = sample.copy()
for event in 'MW':
    picks = bracket(event)
    mask = submission.Tournament == event
    submission.loc[mask, 'Team'] = submission.loc[mask, 'Slot'].map(picks)
    print(event, picks['R6CH'])
# %% Export one bracket per tournament | По одной сетке на турнир
assert submission.Team.notna().all()
submission.to_csv(out/'submission.csv', index=False)
(out/'trials.json').write_text(json.dumps(trials, indent=2)+'\n')
print(submission.shape)
