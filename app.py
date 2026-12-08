"""Mess Food Waste Predictor: a refreshed dashboard for the existing starter project."""
import pandas as pd
import streamlit as st

from generate_sample import make_sample
from model import FEATURES, train_and_evaluate

st.set_page_config(page_title='Mess Food Waste Predictor', page_icon='🍽️', layout='wide')

# A few simple styles make the page feel more like a dashboard.
st.markdown('''
<style>
    .block-container {max-width: 1150px; padding-top: 2rem; padding-bottom: 3rem;}
    .hero {padding: 1.8rem 2rem; border-radius: 20px;
           background: linear-gradient(120deg, #124a38, #257b58); color: white;
           margin-bottom: 1.3rem;}
    .hero .eyebrow {font-size: 0.75rem; font-weight: 700; letter-spacing: 0.16em;
                     color: #c7f5d7; text-transform: uppercase;}
    .hero h1 {color: white; font-size: 2.3rem; margin: 0.4rem 0; padding: 0;}
    .hero p {color: #e1f5e8; font-size: 1rem; margin: 0;}
    [data-testid="stMetric"] {border: 1px solid rgba(127, 127, 127, 0.25);
      border-radius: 14px; padding: 1.1rem;}
    div.stButton > button {border-radius: 10px; font-weight: 700;}
</style>
<div class="hero">
  <div class="eyebrow">A smarter way to plan meals</div>
  <h1>🍽️ Mess Food Waste Predictor</h1>
  <p>Estimate meal attendance and leftovers to help plan ahead.</p>
</div>
''', unsafe_allow_html=True)

with st.sidebar:
    st.header('⚙️ Data settings')
    source = st.radio('Choose your data', ['Sample data', 'Upload your own CSV'])
    if source == 'Upload your own CSV':
        upload = st.file_uploader('Upload a CSV matching the sample format', type='csv')
        if upload is None:
            st.info('Upload your CSV to get started.')
            st.stop()
        try:
            data = pd.read_csv(upload)
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(f'Could not read this CSV: {exc}')
            st.stop()
        st.caption('Predictions depend on the quality of your uploaded data.')
    else:
        data = make_sample()
        st.caption('The sample contains simulated meal records.')
    st.download_button('⬇️ Download sample CSV', make_sample().to_csv(index=False),
                       'sample_mess_data.csv', 'text/csv')
    st.divider()
    st.caption('Made for learning and meal planning. Use staff judgment when planning food.')

if source == 'Sample data':
    st.warning('You are using simulated data. Results are for demonstration, not real mess predictions.')

try:
    df, models, metrics, train_rows, test_rows = train_and_evaluate(data)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.subheader('📅 Plan a meal')
st.caption('Enter the meal details below to create a forecast.')
a, b, c = st.columns(3)
with a:
    date = st.date_input('Meal date')
    meal = st.selectbox('Meal', sorted(df['meal'].astype(str).unique()))
with b:
    menu = st.selectbox('Menu type', sorted(df['menu'].astype(str).unique()))
    holiday = st.checkbox('Holiday or vacation day')
with c:
    registered = st.number_input('Registered students', min_value=1, value=500, step=10)
    prepared = st.number_input('Planned cooked food (kg)', min_value=0.0, value=180.0, step=5.0)

if st.button('Generate prediction', type='primary'):
    sample = pd.DataFrame([{'day_of_week': date.weekday(), 'meal': meal, 'menu': menu,
                            'is_holiday': int(holiday), 'registered_students': registered,
                            'prepared_kg': prepared}])[FEATURES]
    attendance = min(registered, max(0, models['attendance'].predict(sample)[0]))
    leftover = min(prepared, max(0, models['leftover_kg'].predict(sample)[0]))
    st.subheader('✨ Your forecast')
    x, y = st.columns(2)
    x.metric('Estimated attendance', f'{attendance:.0f} students')
    y.metric('Estimated leftover food', f'{leftover:.1f} kg')
    st.caption('These are independent estimates, not a substitute for staff judgment.')
    if pd.Timestamp(date) <= df['date'].max():
        st.caption('This date is within or before the training period; this is not a prospective prediction.')

st.divider()
st.subheader('📈 Meal trends')
st.caption('These charts show recorded historical data, not future predictions. Each point is the average per selected meal on that date.')
meal_filter = st.selectbox('Filter charts by meal', ['All meals'] + sorted(df['meal'].astype(str).unique()))
chart_rows = df if meal_filter == 'All meals' else df[df['meal'].astype(str) == meal_filter]
trends = chart_rows.assign(date=chart_rows['date'].dt.normalize()).groupby('date')[['attendance', 'leftover_kg']].mean().sort_index()
left, right = st.columns(2)
with left:
    st.markdown('**Attendance — average students per meal**')
    st.line_chart(trends[['attendance']].rename(columns={'attendance': 'Students'}))
with right:
    st.markdown('**Leftovers — average kg per meal**')
    st.line_chart(trends[['leftover_kg']].rename(columns={'leftover_kg': 'Leftovers (kg)'}))
if source == 'Sample data':
    st.caption('The trends above are based on simulated records.')

st.divider()
st.subheader('📊 How accurate is the model?')
st.write(f'Tested on {test_rows} later records after learning from {train_rows} earlier records. Lower MAE means smaller average errors.')
st.dataframe(pd.DataFrame([
    {'Target': 'Attendance (students)', 'Model MAE': round(metrics['attendance']['model_mae'], 1),
     'Mean baseline MAE': round(metrics['attendance']['baseline_mae'], 1)},
    {'Target': 'Leftovers (kg)', 'Model MAE': round(metrics['leftover_kg']['model_mae'], 1),
     'Mean baseline MAE': round(metrics['leftover_kg']['baseline_mae'], 1)}
]), hide_index=True, use_container_width=True)
st.caption('The baseline predicts the average of earlier records. The app retrains on all rows for the forecast above.')
with st.expander('🔍 Explore the data'):
    st.dataframe(df.drop(columns=['day_of_week']), use_container_width=True)
