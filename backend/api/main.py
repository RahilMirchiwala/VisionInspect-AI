import io
import torch
import torch.nn.functional as F
import numpy as np
from matplotlib import colormaps
from fastapi import FastAPI, File, UploadFile, HTTPException # type: ignore
from PIL import Image, UnidentifiedImageError
from src.preprocessing.resize_normalize import preprocess
from src.evaluation.threshold import get_score,get_grid
from matplotlib.image import imsave
from fastapi.responses import Response, FileResponse

app = FastAPI()

THRESHOLD = 1.466165

@app.get("/")
def home():
    return {"message": "App is started...!"}

@app.get("/app")
def web_page():
    return FileResponse("frontend/index.html")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid file. Please upload an image (PNG or JPG).")

    array = preprocess(image)
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    score = get_score(tensor)

    if score > THRESHOLD:
        result = "Defective"
    else:
        result = "OK"

    return {"filename": file.filename, "score": score, "result": result, "threshold": THRESHOLD}

@app.post("/heatmap")
async def heatmap(file: UploadFile = File(...)):
    data = await file.read()
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid file. Please upload an image (PNG or JPG).")

    array = preprocess(image)
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    grid = get_grid(tensor)
    big = F.interpolate(grid[None, None], size=image.size[::-1], mode="bilinear")
    colored = colormaps["hot"](big[0, 0].numpy() / 2.5)[:, :, :3]
    photo = np.array(image) / 255
    mixed = 0.6 * photo + 0.4 * colored

    buffer = io.BytesIO()
    imsave(buffer, mixed, format="png")

    return Response(content=buffer.getvalue(), media_type="image/png")