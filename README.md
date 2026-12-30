# DermaDarah: Blood Donation Survey Analysis (CSC649 Data Science group project, UiTM Kampus Jasin)

Group: Muhammad Amirrul Mukminin bin Reduaan (Leader) · Nurina Syazwina binti Ahmad Kasiran ·
Nur Aleeya Sofia binti Mohd Tarmizi · Nur Ayuni Athirah binti Dahari

| Tab | What it shows |
|---|---|
| 📊 Data Visualisation | All 16 EDA graphs (8 numerical + 8 categorical). Sidebar filters (gender, group, state, age, donation experience), grid or one-at-a-time layout, filter by analysis level, research question + finding under each chart, filtered data download. |
| 🤖 Classification & Prediction | The 10 input questions, ONE **Classify** button, the prediction (Donor / Non-donor) with confidence, prediction history + CSV download, and model details (CV comparison, confusion matrix, feature importance). |

## Project phases
| Phase | Where |
|---|---|
| Data collection: survey at dermadarah.jomana.my (751 rows: 101 real + 650 synthetic) | `blood_survey_2026-11-18_analysis.csv` |
| Phase 1: EDA, 16 charts (Task 22.1) | `notebooks/01_EDA_16_Charts.ipynb`, `reports/EDA_16_Charts_Report.pdf` |
| Phase 2: Data modelling (lab) | `notebooks/02_Data_Modelling.ipynb` |
| Final model: Modules 2–4 + SMOTE | `train_model.py` |
| Dashboard: Modules 5–8 (Tab 1 + Tab 2) | `app.py` |
| Presentation guide (who says what, demo steps, Q&A) | `docs/DermaDarah_Presentation_Guide.pdf` |

## Files
- `app.py`: the dashboard
- `charts.py`: the 16 EDA charts, report version (same code as EDA_16_Charts.ipynb)
- `charts_plotly.py`: the same 16 charts, interactive (hover, zoom, legend click)
- `extras.py`: story mode, Malaysia map, guess-first quiz, why-this-prediction, batch classify
- `train_model.py`: trains the model (Modules 2–4 + SMOTE), saves `donor_model.joblib` + `model_info.json`
- `smote_utils.py`: SMOTE (applied to training data only)
- `eda_text.json`: research questions and findings from the EDA report
- `blood_survey_2026-11-18_analysis.csv`: the data (751 rows)

## Run on your laptop (Anaconda Prompt / Terminal)
```
cd DermaDarah_Dashboard
pip install -r requirements.txt
streamlit run app.py
```
The model is already trained. To retrain it: `python train_model.py`.
If you see a model loading error (different scikit-learn version), run `python train_model.py` once, then start the app again.

## Put it online (Streamlit Community Cloud, Module 8)
1. Make a GitHub repository and upload ALL files in this folder (including `.streamlit/`).
2. Go to share.streamlit.io → Create app → choose the repository → main file `app.py` → Deploy.
