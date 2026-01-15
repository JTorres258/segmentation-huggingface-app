import cv2
import uvicorn
import numpy as np
import time
from fastapi import FastAPI, Request, Form
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import asyncio 
from model_manager import ModelManager

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Initialize Model Manager
model_manager = ModelManager()

class MockCamera:
    """Generates a synthetic video stream for testing when no camera is available."""
    def __init__(self):
        self.height, self.width = 480, 640
        self.frame_count = 0
        
    def read(self):
        self.frame_count += 1
        # Create a blank image
        img = np.zeros((self.height, self.width, 3), np.uint8)
        # Add some moving text/shapes to verify updates
        cv2.putText(img, f"No System Camera Found", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(img, f"Simulation Mode: {self.frame_count}", (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Simulate 30 FPS
        time.sleep(0.03)
        return True, img

    def release(self):
        pass

# Initialize camera with fallback
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("WARNING: Could not open video device 0. Falling back to MockCamera.")
    camera = MockCamera()

def get_frames():
    """Generator to yield video frames."""
    while True:
        success, frame = camera.read()
        if not success:
            # If camera fails, send a blank frame or try to re-init
            # For simplicity, just break or sleep
            cv2.waitKey(100)
            continue
            
        # Run inference
        annotated_frame = model_manager.predict(frame)
        
        # Encode to JPEG
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "current_device": model_manager.device,
        "current_quant": model_manager.quantization or "none"
    })

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(get_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/set_mode")
async def set_mode(request: Request):
    data = await request.json()
    device = data.get("device")
    quantization = data.get("quantization")
    
    if quantization == "none":
        quantization = None
        
    success, message = model_manager.load_model(device, quantization)
    
    return JSONResponse(content={"success": success, "message": message})

if __name__ == "__main__":
    # Ensure camera is released on exit? 
    # In a real app we'd handle lifecycle events better.
    try:
        uvicorn.run(app, host="0.0.0.0", port=8000)
    finally:
        camera.release()
