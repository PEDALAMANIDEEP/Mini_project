[README.md](https://github.com/user-attachments/files/25961097/README.md)
# Credit Card Fraud Detection (Flask)

End-to-end fraud detection app using the `creditcard.csv` dataset. Includes model training, evaluation, and a Flask UI for single or batch predictions.

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train the model:

```bash
python train.py
```

4. Run the app:

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Input Format

The model expects 30 features in this exact order:

`Time, V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15, V16, V17, V18, V19, V20, V21, V22, V23, V24, V25, V26, V27, V28, Amount`

You can paste a single CSV row into the form or upload a CSV file with the same columns.
