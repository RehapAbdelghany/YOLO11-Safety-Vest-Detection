# YOLO Object Detection – Roboflow Dataset + Streamlit App

**Author:** Rehap Abdelghany Mohamed

## Overview
This project trains a YOLO11 object detection model on a dataset from [Roboflow Universe](https://universe.roboflow.com), evaluates it on a held-out test set, and serves the trained model through a Streamlit web app.

## Project Structure
```
yolo-object-detection/
├── YOLO_Object_Detection_Rehap_Abdelghany_Mohamed.ipynb   # training & evaluation
├── app.py                                                 # Streamlit app
├── requirements.txt                                       # dependencies
├── weights/
│   ├── best.pt                                            # trained model (from notebook)
│   └── classes.txt                                        # class names (from notebook)
└── README.md
```

## 1. Train and Evaluate
1. Open the notebook in Google Colab (or Jupyter with a GPU).
2. Set your `WORKSPACE`, `PROJECT` and `VERSION` values, and provide your Roboflow API key through the `ROBOFLOW_API_KEY` environment variable or the password prompt.
3. Run all cells. The final export cell creates `weights/best.pt` and `weights/classes.txt`.

## 2. Run the Streamlit App Locally
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Open the URL shown in the terminal (usually http://localhost:8501), upload an image, and adjust the confidence and IoU sliders in the sidebar.

## 3. Push to GitHub
```bash
git init
git add .
git commit -m "YOLO11 object detection with Streamlit app"
git branch -M main
git remote add origin https://github.com/<your-username>/yolo-object-detection.git
git push -u origin main
```

If `best.pt` is larger than GitHub's 100 MB limit, use Git LFS (`git lfs track "*.pt"`). For a YOLO11s model it is usually around 20 MB, so no LFS is needed.

## 4. Results
| Metric | Test set |
|---|---|
| Precision | _fill in_ |
| Recall | _fill in_ |
| mAP@0.5 | _fill in_ |
| mAP@0.5:0.95 | _fill in_ |

Fill these in from the notebook's evaluation section.

## Deployment (optional)
The app can be deployed for free on [Streamlit Community Cloud](https://share.streamlit.io): connect your GitHub repo, set `app.py` as the entry point, and deploy.
