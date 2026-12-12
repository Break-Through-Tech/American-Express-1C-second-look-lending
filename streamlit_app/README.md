# Second-Look Lending: Streamlit version

A lightweight version of the demo that can be shared online with Streamlit Community Cloud. The full app (React +
FastAPI) needs the 525 MB dataset and several GB of memory, so this version runs on a small data pack (about 6 MB)
exported from the full app instead.

| Page | What it shows |
|---|---|
| Overview | The problem and the headline results |
| Applicant | Sample applicants from the test weeks, scored **live** by our team's saved LightGBM model, with the factors behind each score |
| Business dashboard | Primary model alone vs primary + Second Look: profit, approvals, inclusion gap, weekly charts |
| Compare models | AUC, LogLoss, and predicted vs actual default for the coach's model and ours |
| Policy lab | Sliders for the cut-offs, with profit, approvals and fairness recalculated straight away |
| About our model | How our model is built and tested |

It cannot train models or show the raw data; use the full app for that. All numbers use the same formulas as the full app.

## Run it on your computer

```bash
cd streamlit_app
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run streamlit_app.py
```

Then open http://localhost:8501.

## Update the data pack

After training models or publishing a new policy in the full app, rebuild `data/` so this app shows the new results:

```bash
cd backend
.venv/bin/python scripts/export_streamlit_data.py
```

It uses whichever runs are set as **primary** and **Second Look** in the full app.

## Deploy on Streamlit Community Cloud

1. Push this folder to GitHub.
2. Sign in at https://share.streamlit.io with GitHub and choose **Create app**.
3. Pick the repository and branch, and set the main file path to `streamlit_app/streamlit_app.py`.
4. Choose **Deploy**. Streamlit installs `streamlit_app/requirements.txt` and gives the app a public URL.

The data pack holds model predictions and outcomes for the test weeks of a **synthetic** dataset, plus 240 sample
applicants' features. Check that sharing these fits your program's rules before deploying publicly.
