import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import io
from torchvision import transforms
import uvicorn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torch.jit.load("cnn_traced.pt", map_location=device)
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(),     
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

app = FastAPI()

@app.get("/")
async def home():
    return {"message": "FastAPI is running!"}

@app.post("/inference")
async def inference(file: UploadFile = File(...)):
    try:

        image_data = await file.read()
        img = Image.open(io.BytesIO(image_data)).convert("L")  


        img_tensor = transform(img).unsqueeze(0).to(device)  

        with torch.no_grad():
            output = model(img_tensor)
            predicted = torch.argmax(output, 1).item()

        return JSONResponse(content={
            "result": int(predicted),
            "status": "success"
        })

    except Exception as e:
        return JSONResponse(content={
            "status": "error",
            "message": str(e)
        })

if __name__ == "__main__":
    uvicorn.run(
        "main:app",     
        host="127.0.0.1",
        port=8000,
        reload=True,     
        log_level="info"
    )
