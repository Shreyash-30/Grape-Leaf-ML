import os
import shutil
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from model_loader import ModelService

app = FastAPI()

# Enable CORS for frontend interaction
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

service = ModelService()

# Treatment Solutions Data
SOLUTIONS_DATA = {
    "Black Rot": {
        "description": "Fungal disease causing dark, circular spots on leaves and shriveled fruit (mummies).",
        "organic": "Prune and destroy infected parts. Use copper-based fungicides or 'Serenade' (Bacillus subtilis).",
        "chemical": "Apply fungicides like Myclobutanil (Rally) or Mancozeb starting at shoot growth."
    },
    "ESCA": {
        "description": "A wood-deteriorating disease complex causing tiger-stripe patterns on leaves.",
        "organic": "No direct cure. Improve vine hygiene and use Trichoderma-based biocontrol for pruning wounds.",
        "chemical": "Protect large pruning wounds with sealants containing Myclobutanil or Thiophanate-methyl."
    },
    "Leaf Blight": {
        "description": "Fungal infection creating large necrotic lesions that can lead to premature leaf drop.",
        "organic": "Improve air circulation through canopy pruning. Use sulfur or copper sprays during dormant periods.",
        "chemical": "Preventative sprays with Captan or basic copper sulfate during early leaf development."
    },
    "Healthy": {
        "description": "Leaves are vibrant with no signs of fungal or bacterial infection.",
        "organic": "Maintain current cultural practices and monitor regularly.",
        "chemical": "No chemical intervention needed."
    }
}

# Directory to save uploaded images temporarily
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        results = service.predict(file_path)
        
        # Check if still training
        if results.get("is_training"):
            return results

        # Add solution data if not denied
        if not results.get("is_denied"):
            predicted_class = results["own"]["class"]
            results["solution"] = SOLUTIONS_DATA.get(predicted_class, {})
            
        return results
    except Exception as e:
        return {"error": str(e)}

# Serve frontend (we will create index.html in the same directory)
# For local dev, we might serve it via a simple command or StaticFiles
# app.mount("/", StaticFiles(directory=".", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
