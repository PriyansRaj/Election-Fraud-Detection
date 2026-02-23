from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import pandas as pd
import io
from src.anomaly_detection import predict
from src.logging import logger
app = FastAPI(title="Election Fraud Detection")
import os
from src.utils import save_df
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Homepage – upload file form"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict", response_class=HTMLResponse)
async def predict_file(request: Request, file: UploadFile = File(...)):
    """
    Endpoint for file upload and fraud prediction
    """
    try:
        # Read uploaded CSV
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        logger.info(f"Uploaded file: {file.filename}, Shape: {df.shape}")
        # Run prediction
        os.makedirs("data/processed", exist_ok=True)
        uploaded_filename = os.path.basename(file.filename or "uploaded_data.csv")
        save_path = os.path.join("data/processed", uploaded_filename)
        save_df(save_path=save_path, df=df)
        results = predict(save_path)

        # Save results
        results_path = "artifacts/predictions/fraud_predictions.csv"
        results.to_csv(results_path, index=False)
        logger.info("Predictions generated successfully")

        # Count frauds
        fraud_count = int(results["fraud_flag"].sum())
        total = len(results)
        fraud_pct = round((fraud_count / total) * 100, 2)

        return templates.TemplateResponse(
            "results.html",
            {
                "request": request,
                "fraud_count": fraud_count,
                "total": total,
                "fraud_pct": fraud_pct,
                "results_path": results_path,
            },
        )

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return HTMLResponse(
            f"<h3 style='color:red;'> Prediction failed: {e}</h3>", status_code=500
        )
