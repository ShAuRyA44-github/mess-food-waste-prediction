# Mess Food Waste Prediction — Beginner Starter

A small educational Streamlit app that predicts meal attendance and leftover cooked food. The included data is **synthetic**; it does not describe an actual mess. Predictions are demonstrations until evaluated with real records. Use staff judgment for planning.

## 1. What you are building

You have one row per meal. The app learns patterns from older records and evaluates forecasts on later dates. It predicts:
- Number of students who may attend.
- Kilograms of cooked food left over given a planned quantity of cooked food.

This is an MVP. It does not yet optimise portions or automatically calculate how much to cook. Prepared quantity must be known at prediction time. The two estimates are produced independently.

## 2. Install and run on Windows

1. Install Python from https://www.python.org/downloads/ and tick **Add Python to PATH** during installation.
2. Extract this ZIP. Open the folder in VS Code.
3. Open **Terminal → New Terminal**. Run each command in order:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

A browser tab should open. To stop the app, press Ctrl+C in the terminal. If `python` is not recognised, reinstall Python with PATH enabled or use `py` for the first command.

On macOS/Linux, use `python3 -m venv .venv` and `.venv/bin/python` instead of `.venv\Scripts\python`.

## 3. Explore the app

1. Select **Sample data**, choose a meal, and click **Predict**.
2. Compare the model's mean absolute error (MAE) with the baseline. MAE is the average size of prediction errors; lower is better.
3. Download the sample CSV to inspect the expected format. Values are artificial.
4. Read `generate_sample.py`, then `model.py`, then `app.py`. Change one thing at a time and rerun the app.

## 4. Collect real data

Ask mess staff whether they can help. For each meal, record these columns:

| Column | Meaning | Example |
|---|---|---|
| date | Meal date, YYYY-MM-DD | 2026-08-20 |
| meal | Breakfast, Lunch, or Dinner | Lunch |
| menu | Consistent menu category | Rice and dal |
| is_holiday | 1 for holiday/vacation, otherwise 0 | 0 |
| registered_students | Number of eligible students | 500 |
| prepared_kg | Total cooked food prepared, in kg | 180 |
| attendance | Number of students actually served | 390 |
| leftover_kg | Total cooked food left over, in kg | 25 |

Agree with staff on a consistent definition and measurement method. The sample treats leftovers as remaining **cooked** food, not total waste from plates or food preparation. Do not mix these measures. Collect several weeks or months if possible, including weekends and varying menus; more diverse data generally helps. Avoid recording names or other personal information.

Upload a CSV with these exact column names. A minimum of 10 distinct dates is required to run the demo, but 10 days are not enough to establish a reliable model. The dashboard reports MAE on later dates and compares against the training-set mean. Use more time-based evaluations on real data before making any claims. Since the app trains on all uploaded data before predicting, use dates after the last row for prospective estimates.

## 5. How the code works

- `generate_sample.py` generates artificial rows using a fixed seed.
- `model.py` validates data, encodes categories, trains random forest models, and evaluates on later dates.
- `app.py` creates the dashboard and accepts a CSV.
- `requirements.txt` lists the Python packages.

Features used by both models are the day of week, meal, menu, holiday status, registered students, and planned food quantity. Actual attendance and leftovers are targets, never input features. Actual prepared quantity must not be used to forecast if it was not known before the forecast was made.

## 6. Ways to improve it

- Replace synthetic data with measured records; document data collection and limits.
- Compare against a simple same-weekday baseline and use several chronological test periods.
- Model menu items and quantities separately, rather than just the whole meal.
- Add staff feedback, attendance trend features based only on past data, and a database.
- Decide on an uncertainty margin with staff before suggesting quantities; validate it on real data.
- Add access control and tests before deploying for other people.

## 7. CV wording — after you have actually built and measured it

“Built a mess meal forecasting dashboard using Python, scikit-learn and Streamlit; trained models to estimate attendance and leftover food and evaluated them against a baseline on later meal records.”

Add metrics only after measuring them, and explicitly say if results used simulated data.
