from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import requests

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def download_image(url: str) -> np.ndarray:
    resp = requests.get(url)
    if resp.status_code != 200:
        raise HTTPException(status_code=400, detail="Erro ao baixar textura do piso.")
    arr = np.frombuffer(resp.content, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

@app.post("/simulate")
async def simulate(
    texture_url: str = Form(...),
    image: UploadFile = File(...)
):
    contents = await image.read()
    arr = np.frombuffer(contents, np.uint8)
    room_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    
    texture_img = download_image(texture_url)
    
    h, w, _ = room_img.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[int(h * 0.55):h, :] = 255 
    
    resized_texture = cv2.resize(texture_img, (w, h))
    alpha = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0
    result = (resized_texture * alpha + room_img * (1 - alpha)).astype(np.uint8)
    
    _, encoded = cv2.imencode('.jpg', result)
    return {
        "status": "success",
        "result_base64": encoded.tobytes().hex()
    }