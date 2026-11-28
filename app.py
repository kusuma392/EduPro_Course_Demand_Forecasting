import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

st.set_page_config(page_title='EduPro Forecasting', page_icon='📚', layout='wide')
DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'EduPro_Dataset.xlsx')

@st.cache_data
def load_data(path):
    courses = pd.read_excel(path, sheet_name='Courses')
    teachers = pd.read_excel(path, sheet_name='Teachers')
    transactions = pd.read_excel(path, sheet_name='Transactions')
    transactions['TransactionDate'] = pd.to_datetime(transactions['TransactionDate'], errors='coerce')
    agg = transactions.groupby('CourseID').agg(
        Enrollments=('TransactionID', 'nunique'),
        Revenue=('Amount', 'sum'),
        FirstTransaction=('TransactionDate', 'min'),
        LastTransaction=('TransactionDate', 'max')
    ).reset_index()
    df = courses.merge(teachers, on='TeacherID', how='left').merge(agg, on='CourseID', how='left')
    df['Enrollments'] = df['Enrollments'].fillna(0)
    df['Revenue'] = df['Revenue'].fillna(0)
    df['CourseRating'] = df['CourseRating'].fillna(df['CourseRating'].median())
    df['TeacherRating'] = df['TeacherRating'].fillna(df['TeacherRating'].median())
    df['YearsOfExperience'] = df['YearsOfExperience'].fillna(df['YearsOfExperience'].median())
    df['ExpertiseMatch'] = (df['Expertise'].fillna('') == df['CourseCategory'].fillna('')).astype(int)
    return courses, teachers, transactions, df

@st.cache_resource
def train_models(df):
    features = ['CourseCategory','CourseType','CourseLevel','CoursePrice','CourseDuration','CourseRating','YearsOfExperience','TeacherRating','ExpertiseMatch']
    categorical = ['CourseCategory','CourseType','CourseLevel']
    numeric = [c for c in features if c not in categorical]
    prep = ColumnTransformer([
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), categorical),
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), numeric)
    ])
    candidates = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=250, min_samples_leaf=2, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=42)
    }
    X = df[features]
    models, metric_rows = {}, []
    for target in ['Enrollments','Revenue']:
        y = df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
        best_score, best_name = -np.inf, None
        for name, estimator in candidates.items():
            model = Pipeline([('prep', prep), ('model', estimator)])
            model.fit(X_train, y_train)
            pred = np.maximum(0, model.predict(X_test))
            mae = mean_absolute_error(y_test, pred)
            rmse = mean_squared_error(y_test, pred) ** 0.5
            r2 = r2_score(y_test, pred) if len(y_test) > 1 else 0
            metric_rows.append({'Target': target, 'Model': name, 'MAE': mae, 'RMSE': rmse, 'R2': r2})
            if r2 > best_score:
                best_score, best_name = r2, name
        final = Pipeline([('prep', prep), ('model', candidates[best_name])])
        final.fit(X, y)
        models[target] = (best_name, final)
    return models, pd.DataFrame(metric_rows), features

st.title('📚 EduPro: Course Demand & Revenue Forecasting')
st.caption('Models are trained from the official Courses, Teachers and Transactions sheets supplied for this project.')
if not os.path.exists(DATA_PATH):
    st.error('Dataset file not found. Keep EduPro_Dataset.xlsx inside the data folder.')
    st.stop()
try:
    courses, teachers, transactions, df = load_data(DATA_PATH)
    models, metrics, features = train_models(df)
except Exception as e:
    st.error(f'Could not load/train the project: {e}')
    st.stop()

c1,c2,c3,c4 = st.columns(4)
c1.metric('Courses', f'{len(courses):,}')
c2.metric('Teachers', f'{len(teachers):,}')
c3.metric('Transactions', f'{len(transactions):,}')
c4.metric('Total revenue', f'{transactions.Amount.sum():,.2f}')

tabs = st.tabs(['Overview & EDA','Demand predictor','Revenue forecast','Model evaluation','Category insights'])
with tabs[0]:
    st.subheader('Course and transaction overview')
    left,right = st.columns(2)
    with left:
        st.write('Courses by category')
        st.bar_chart(courses['CourseCategory'].value_counts())
    with right:
        st.write('Revenue by category')
        st.bar_chart(df.groupby('CourseCategory')['Revenue'].sum().sort_values(ascending=False))
    st.write('Course-level dataset (actual transaction aggregates)')
    st.dataframe(df[['CourseID','CourseName','CourseCategory','CourseLevel','CoursePrice','Enrollments','Revenue']].sort_values('Revenue',ascending=False), use_container_width=True)
with tabs[1]:
    st.subheader('Predict expected course enrollments')
    a,b = st.columns(2)
    with a:
        category = st.selectbox('Course category', sorted(courses.CourseCategory.dropna().unique()), key='dcat')
        ctype = st.selectbox('Course type', sorted(courses.CourseType.dropna().unique()), key='dtype')
        level = st.selectbox('Course level', sorted(courses.CourseLevel.dropna().unique()), key='dlevel')
        price = st.number_input('Course price', min_value=0.0, value=float(courses.CoursePrice.median()))
        duration = st.number_input('Duration', min_value=0.1, value=float(courses.CourseDuration.median()))
    with b:
        rating = st.slider('Course rating', 0.0, 5.0, float(df.CourseRating.median()))
        exp = st.number_input('Instructor experience (years)', min_value=0.0, value=float(df.YearsOfExperience.median()))
        trating = st.slider('Instructor rating', 0.0, 5.0, float(df.TeacherRating.median()))
        match = st.checkbox('Instructor expertise matches course category', value=True)
    row = pd.DataFrame([{'CourseCategory':category,'CourseType':ctype,'CourseLevel':level,'CoursePrice':price,'CourseDuration':duration,'CourseRating':rating,'YearsOfExperience':exp,'TeacherRating':trating,'ExpertiseMatch':int(match)}])
    best_name, model = models['Enrollments']
    predicted = max(0, float(model.predict(row[features])[0]))
    st.metric('Predicted enrollments', f'{predicted:,.0f}')
    st.caption(f'Best model selected on holdout R²: {best_name}')
with tabs[2]:
    st.subheader('Revenue forecast')
    best_name, model = models['Revenue']
    rev_pred = np.maximum(0, model.predict(df[features]))
    result = df[['CourseID','CourseName','CourseCategory','Revenue']].copy()
    result['PredictedRevenue'] = rev_pred
    st.metric('Predicted total course revenue', f'{result.PredictedRevenue.sum():,.2f}')
    st.dataframe(result.sort_values('PredictedRevenue',ascending=False), use_container_width=True)
    st.bar_chart(result.groupby('CourseCategory')[['Revenue','PredictedRevenue']].sum())
with tabs[3]:
    st.subheader('Model performance on held-out test data')
    st.dataframe(metrics.round(3), use_container_width=True)
    st.info('MAE and RMSE lower is better. R² closer to 1 generally indicates a better fit. Results are based on a course-level random train/test split.')
with tabs[4]:
    st.subheader('Category-level comparison')
    cat = df.groupby('CourseCategory').agg(Courses=('CourseID','count'),Enrollments=('Enrollments','sum'),Revenue=('Revenue','sum')).sort_values('Revenue',ascending=False)
    st.bar_chart(cat[['Enrollments','Revenue']])
    st.dataframe(cat, use_container_width=True)
