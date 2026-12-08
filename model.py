"""Train and evaluate two simple models using information known before a meal."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

REQUIRED = ['date', 'meal', 'menu', 'is_holiday', 'registered_students',
            'prepared_kg', 'attendance', 'leftover_kg']
FEATURES = ['day_of_week', 'meal', 'menu', 'is_holiday', 'registered_students', 'prepared_kg']


def prepare_data(data):
    missing = set(REQUIRED) - set(data.columns)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    df = data.copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    for col in ['is_holiday', 'registered_students', 'prepared_kg', 'attendance', 'leftover_kg']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    if df[REQUIRED].isna().any().any():
        raise ValueError('Required values must be present; dates and numeric values must be valid.')
    if not df['is_holiday'].isin([0, 1]).all():
        raise ValueError('is_holiday must be 0 or 1.')
    if (df[['registered_students', 'prepared_kg', 'attendance', 'leftover_kg']] < 0).any().any():
        raise ValueError('Counts and food weights cannot be negative.')
    if (df['attendance'] > df['registered_students']).any() or (df['leftover_kg'] > df['prepared_kg']).any():
        raise ValueError('Attendance cannot exceed registered students; leftovers cannot exceed food prepared.')
    df['day_of_week'] = df['date'].dt.dayofweek
    df = df.sort_values('date').reset_index(drop=True)
    if df['date'].nunique() < 10:
        raise ValueError('Provide records from at least 10 different dates.')
    return df


def make_model():
    numeric = ['day_of_week', 'is_holiday', 'registered_students', 'prepared_kg']
    categorical = ['meal', 'menu']
    preprocess = ColumnTransformer([
        ('numbers', SimpleImputer(strategy='median'), numeric),
        ('categories', OneHotEncoder(handle_unknown='ignore'), categorical),
    ])
    return Pipeline([('prepare', preprocess), ('model', RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=42, n_jobs=-1))])


def train_and_evaluate(data):
    df = prepare_data(data)
    dates = sorted(df['date'].dt.normalize().unique())
    cutoff = dates[max(1, int(len(dates) * 0.8))]
    train = df[df['date'].dt.normalize() < cutoff]
    test = df[df['date'].dt.normalize() >= cutoff]
    models, metrics = {}, {}
    for target in ['attendance', 'leftover_kg']:
        evaluation_model = make_model().fit(train[FEATURES], train[target])
        predicted = evaluation_model.predict(test[FEATURES])
        baseline = np.full(len(test), train[target].mean())
        metrics[target] = {'model_mae': float(mean_absolute_error(test[target], predicted)),
                           'baseline_mae': float(mean_absolute_error(test[target], baseline))}
        models[target] = make_model().fit(df[FEATURES], df[target])
    return df, models, metrics, len(train), len(test)
