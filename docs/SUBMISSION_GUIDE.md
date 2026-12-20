# Step-by-step: from this folder to a finished Phase 2 submission

Total time: about 1.5 hours, most of it waiting for Kaggle.

---

## Step 1: Run the notebook on Kaggle (~60 min, mostly waiting)

1. Go to https://www.kaggle.com, sign in, then **Create → New Notebook**.
2. **File → Import Notebook** and upload `notebooks/iot_botnet_unseen_devices.ipynb`.
3. Right panel, **Add Input**: search `nbaiot-dataset` (by *mkashifn*) and click **+**.
4. Right panel, **Session options**:
   - Accelerator: **GPU T4 x2**
   - Internet: **On**. This is needed for the MobileNetV2 ImageNet weights. Kaggle may ask you to verify your phone number first.
5. Rename the notebook (top left) to `iot-botnet-unseen-devices`.
6. Click **Save Version → Save & Run All (Commit)**. This runs the notebook in the background, so you can close the tab.
7. When it finishes, open the notebook's **Output** tab and download:
   - the `outputs/` folder (figures + tables)
   - the `models/` folder
8. Click **Share → Public** and copy the notebook link. This is your **Kaggle link**.

> If you are short on GPU time, set `"tl_folds": [1, 5, 9]` in the `CFG` cell so MobileNetV2 runs on only 3 folds.

## Step 2: Put the results into the repository folder

- Copy the downloaded `outputs/figures/*.png` and `outputs/tables/*` into this folder's `outputs/`.
- Copy the downloaded `models/*` into this folder's `models/`.
- Export the proposal doc as PDF and save it as `docs/Phase2_Proposal.pdf`.
- Open `outputs/tables/model_comparison.md` and paste its table into **README.md, section 6**.
- GitHub (Manoj170022) and Kaggle usernames are already filled in everywhere.

## Step 3: Create the GitHub repository (~10 min)

1. On https://github.com click **New repository**.
   - Name: `iot-botnet-unseen-device-detection`
   - **Public**
   - Do **not** add a README, licence or .gitignore (this folder already has them).
2. In VS Code, open this folder, open a terminal and run:
   ```bash
   git init
   git add .
   git commit -m "Phase 2: proposal, notebook, front end"
   git branch -M main
   git remote add origin https://github.com/Manoj170022/iot-botnet-unseen-device-detection.git
   git push -u origin main
   ```
3. Add Ankith: **Settings → Collaborators → Add people**.
4. Check the **Actions** tab. The smoke test should turn green within ~10 minutes.

## Step 4: Get the Zenodo DOI (~10 min)

1. Go to https://zenodo.org and choose **Log in → Log in with GitHub**.
2. Click your name (top right), then **GitHub**.
3. Find `iot-botnet-unseen-device-detection` in the list and switch it **On**.
4. Back on GitHub: **Releases → Create a new release**.
   - Tag: `v1.0.0`, title: `v1.0.0 – Phase 2`. Click **Publish release**.
5. After about a minute, the repository appears on Zenodo's GitHub page with a **DOI badge**. Click it and copy the DOI (`10.5281/zenodo.<number>`).
6. Replace `XXXXXXX` in `README.md` (two places) and `CITATION.cff` with the real number, then commit and push:
   ```bash
   git commit -am "Add Zenodo DOI" && git push
   ```

## Step 5: Try the front end locally (optional, ~5 min)

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```
Choose **Use the demo file**. Take a screenshot for the Phase 3 presentation.

## Step 6: Submit on Teams

**Title:** `Phase 2 - Proposal and Code Implementation - Manoj Kumar Reddy Katta`

Attach or paste:
- [ ] Proposal document (export the proposal doc as Word or PDF)
- [ ] Public GitHub repository link
- [ ] Kaggle notebook link
- [ ] Zenodo DOI link (`https://doi.org/10.5281/zenodo.<number>`)

Only **one** of you submits.
