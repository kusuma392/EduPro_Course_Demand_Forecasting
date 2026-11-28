# EduPro Course Demand and Revenue Forecasting

This Streamlit application uses the official Excel workbook supplied for the project. It reads the `Courses`, `Teachers`, and `Transactions` sheets, aggregates transactions by course, trains regression models for enrollments and revenue, and provides an interactive dashboard.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud deployment

1. Upload this complete project folder to a GitHub repository.
2. In Streamlit Community Cloud, choose the repository and branch.
3. Set the main file path to `app.py`.
4. Deploy. Keep `data/EduPro_Dataset.xlsx` in the repository so the app can read it.

## Data notes

The app uses the workbook's `Courses`, `Teachers`, and `Transactions` sheets. Enrollment count is calculated as the number of distinct transaction IDs per course. Revenue is the sum of `Amount` per course. Predictions are estimates based on historical course-level records, not guarantees of future outcomes.
