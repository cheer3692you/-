from fastapi import FastAPI, File, UploadFile, HTTPException
from paddleocr import PaddleOCR
from PIL import Image
import io
import numpy as np

app = FastAPI(title="OCR API Service", description="A simple OCR API deployed on GitHub Codespaces")

# 初始化 OCR 模型（以 PaddleOCR 为例，lang='ch' 支持中英文）
# 首次运行会自动下载模型权重
ocr = PaddleOCR(use_angle_cls=True, lang='ch', show_log=False)

@app.post("/ocr")
async def predict_ocr(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File uploaded is not an image.")
    
    try:
        # 读取上传的图片
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image_np = np.array(image)
        
        # 执行 OCR 识别
        result = ocr.ocr(image_np, cls=True)
        
        # 解析识别结果
        extracted_texts = []
        if result and result[0]:
            for line in result[0]:
                text = line[1][0]
                confidence = line[1][1]
                extracted_texts.append({"text": text, "confidence": float(confidence)})
                
        return {
            "success": True,
            "results": extracted_texts
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def root():
    return {"message": "OCR API is running. Use POST /ocr to recognize text."}
