# FoodPack AI — Final Green & White Website

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy using GitHub + Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, and `data/materials.csv` to a GitHub repository, preserving the `data` folder.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Create an app; choose your repository, branch `main`, and main file `app.py`.
4. Deploy and open the generated public URL.

## Important
The dataset values are illustrative ratings. The Random Forest is trained on synthetic examples generated from a heuristic formula. It demonstrates an ML pipeline but is not validated on measured packaging performance or expert-labelled data. Replace placeholders with supplier specifications and expert-reviewed outcomes before making real-world recommendations. The app does not certify food-contact safety or shelf life.
