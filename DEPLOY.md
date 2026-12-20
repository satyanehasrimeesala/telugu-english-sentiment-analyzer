# Deploying to Hugging Face Spaces

## 1. Verify Locally in a Clean Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

Confirm the app loads in your browser at `http://localhost:8501`.

## 2. Create a Hugging Face Space

1. Sign in to [Hugging Face](https://huggingface.co/) and click **New Space**.
2. Enter a Space name (e.g., `telugu-english-sentiment-analyzer`).
3. Select **Streamlit** as the Space SDK (matching `sdk: streamlit` in `README.md`).
4. Choose **Public** (or Private) and click **Create Space**.

## 3. Push Your Repository (Including Trained Model)

If your trained model (`models/xlmr/` or `models/baseline.joblib`) is larger than 10 MB, track it with Git LFS before pushing:

```powershell
git lfs install
git lfs track "models/**"
git add .gitattributes
```

Add the Hugging Face Space remote and push:

```powershell
git remote add space https://huggingface.co/spaces/<YOUR_USERNAME>/<YOUR_SPACE_NAME>
git push space main
```

*(If your local branch is `master`, push with `git push space master:main`.)*

## 4. Verify the Live Space

Hugging Face Spaces will automatically install `requirements.txt` and launch `streamlit run app.py`. Check the **Logs** tab in your Space to confirm the build succeeds.
