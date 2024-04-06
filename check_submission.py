import pandas as pd

s = pd.read_csv('output/submission.csv')
sample = pd.read_csv('data/sample_submission.csv')
field = pd.read_csv('data/2024_tourney_seeds.csv')
if not s.columns.equals(sample.columns) or not s.iloc[:, :-1].equals(sample.iloc[:, :-1]):
    raise ValueError('Unexpected bracket keys or order')
for event in 'MW':
    slots = pd.read_csv(f'data/{event}NCAATourneySlots.csv')
    slots = slots[(slots.Season == 2024) & slots.Slot.str.startswith('R')]
    chosen = s[s.Tournament == event].set_index('Slot').Team
    eligible = {seed: seed for seed in field[field.Tournament == event].Seed}
    if len(chosen) != 63 or set(chosen.index) != set(slots.Slot):
        raise ValueError('Incomplete bracket')
    for row in slots.sort_values('Slot').itertuples():
        if chosen[row.Slot] not in (eligible[row.StrongSeed], eligible[row.WeakSeed]):
            raise ValueError(f'Impossible winner in {event} {row.Slot}')
        eligible[row.Slot] = chosen[row.Slot]
print(len(s), 'slots OK')
