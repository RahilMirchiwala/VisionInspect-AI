import io
import torch
from fastapi import FastAPI, File, UploadFile # type: ignore
from PIL import Image
from src.preprocessing.resize_normalize import preprocess
from src.evaluation.threshold import get_score

app = FastAPI()

THRESHOLD = 3.289227

@app.get("/")
def home():
    return {"message": "App is started...!"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    image = Image.open(io.BytesIO(data)).convert("RGB")

    array = preprocess(image)
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    score = get_score(tensor)

    if score > THRESHOLD:
        result = "Defective"
    else:
        result = "OK"

    return {"filename": file.filename, "score": score, "result": result}