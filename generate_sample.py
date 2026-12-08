"""Create synthetic demonstration data. These are not real mess records."""
import numpy as np
import pandas as pd


def make_sample():
    rng = np.random.default_rng(42)
    rows = []
    menus = ['South Indian', 'North Indian', 'Rice and dal', 'Special meal']
    for date in pd.date_range('2026-01-01', periods=150):
        for meal in ['Breakfast', 'Lunch', 'Dinner']:
            menu = rng.choice(menus)
            holiday = int(date.weekday() == 6 or rng.random() < 0.04)
            registered = 500
            attendance = int(np.clip(355 + {'Breakfast': -30, 'Lunch': 15, 'Dinner': 0}[meal]
                + (45 if menu == 'Special meal' else 0) - holiday * 80 + rng.normal(0, 25), 0, registered))
            prepared = round(float(rng.uniform(140, 225)), 1)
            consumed = attendance * 0.38 + rng.normal(0, 7)
            leftovers = round(float(np.clip(prepared - consumed, 0, prepared)), 1)
            rows.append([date.date().isoformat(), meal, menu, holiday, registered, prepared, attendance, leftovers])
    return pd.DataFrame(rows, columns=['date', 'meal', 'menu', 'is_holiday', 'registered_students', 'prepared_kg', 'attendance', 'leftover_kg'])


if __name__ == '__main__':
    make_sample().to_csv('sample_mess_data.csv', index=False)
    print('Created sample_mess_data.csv: simulated data only.')
