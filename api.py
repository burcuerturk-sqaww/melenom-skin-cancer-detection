"""
Melanom Sınıflandırma - Aşama 2: Jetson Inference & FastAPI
TensorRT FP16 + FastAPI /predict endpoint
"""

import io
import base64
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# TensorRT (Jetson'da mevcut olmalı)
try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa: F401
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False
    logging.warning("TensorRT/PyCUDA bulunamadı. ONNX Runtime (CPU) kullanılacak.")
    import onnxruntime as ort

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─── Sabitler ──────────────────────────────────────────────────────────────────
ENGINE_PATH   = Path("model.engine")
ONNX_PATH     = Path("model.onnx")
IMG_SIZE      = 224
CLASS_NAMES   = ["Benign", "Melanoma"]
IMG_MEAN      = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD       = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MAX_BATCH     = 1   # Jetson bellek tasarrufu için

# ─── TensorRT Inference Engine ─────────────────────────────────────────────────
class TRTInferenceEngine:
    """
    TensorRT .engine dosyasını yükler, FP16 çıkarım yapar.
    Bellek: input/output buffer'ları bir kez tahsis edilir.
    """

    def __init__(self, engine_path: str):
        self.logger_trt = trt.Logger(trt.Logger.WARNING)
        self.engine = self._load_engine(engine_path)
        self.context = self.engine.create_execution_context()
        self._allocate_buffers()
        logger.info(f"TensorRT engine yüklendi: {engine_path}")

    def _load_engine(self, path: str) -> trt.ICudaEngine:
        with open(path, "rb") as f, trt.Runtime(self.logger_trt) as runtime:
            return runtime.deserialize_cuda_engine(f.read())

    def _allocate_buffers(self):
        """Input/output için CUDA belleği bir kez tahsis et."""
        self.inputs, self.outputs, self.bindings = [], [], []
        self.stream = cuda.Stream()

        for i in range(self.engine.num_io_tensors):
            name  = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))

            size = int(np.prod(np.abs(shape))) * np.dtype(dtype).itemsize
            device_mem = cuda.mem_alloc(size)
            host_mem   = cuda.pagelocked_empty(int(np.prod(np.abs(shape))), dtype)

            self.bindings.append(int(device_mem))

            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append({"host": host_mem, "device": device_mem, "name": name})
            else:
                self.outputs.append({"host": host_mem, "device": device_mem, "name": name})

    def infer(self, input_array: np.ndarray) -> np.ndarray:
        """Tek görüntü üzerinde çıkarım yap."""
        np.copyto(self.inputs[0]["host"], input_array.ravel())

        # Host → GPU
        cuda.memcpy_htod_async(self.inputs[0]["device"], self.inputs[0]["host"], self.stream)

        # Çalıştır
        for inp in self.inputs:
            self.context.set_tensor_address(inp["name"], inp["device"])
        for out in self.outputs:
            self.context.set_tensor_address(out["name"], out["device"])
        self.context.execute_async_v3(stream_handle=self.stream.handle)

        # GPU → Host
        cuda.memcpy_dtoh_async(self.outputs[0]["host"], self.outputs[0]["device"], self.stream)
        self.stream.synchronize()

        return np.copy(self.outputs[0]["host"])

    def __del__(self):
        try:
            del self.context
            del self.engine
        except Exception:
            pass


# ─── ONNX Runtime Fallback (TRT yoksa) ────────────────────────────────────────
class ONNXInferenceEngine:
    def __init__(self, onnx_path: str):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        logger.info(f"ONNX Runtime engine yüklendi: {onnx_path}")

    def infer(self, input_array: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: input_array})[0].ravel()


# ─── Görüntü Ön İşleme ─────────────────────────────────────────────────────────
def preprocess_image(image: Image.Image) -> np.ndarray:
    """PIL Image → model girdisi (1, 3, 224, 224) float32"""
    image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.array(image, dtype=np.float32) / 255.0
    arr = (arr - IMG_MEAN) / IMG_STD
    arr = arr.transpose(2, 0, 1)               # HWC → CHW
    arr = arr[np.newaxis, :, :, :]             # Batch boyutu ekle
    return np.ascontiguousarray(arr, dtype=np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


# ─── Lifespan: Engine'i uygulama başında yükle ────────────────────────────────
engine: Optional[TRTInferenceEngine | ONNXInferenceEngine] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    logger.info("Inference engine yükleniyor...")
    try:
        if TRT_AVAILABLE and ENGINE_PATH.exists():
            engine = TRTInferenceEngine(str(ENGINE_PATH))
            logger.info("TensorRT FP16 engine aktif ✓")
        elif ONNX_PATH.exists():
            engine = ONNXInferenceEngine(str(ONNX_PATH))
            logger.info("ONNX Runtime engine aktif (fallback) ✓")
        else:
            raise FileNotFoundError(
                f"Ne {ENGINE_PATH} ne de {ONNX_PATH} bulunamadı. "
                "Önce modeli eğitin ve convert edin."
            )
    except Exception as e:
        logger.error(f"Engine yüklenemedi: {e}")
        raise

    yield  # Uygulama çalışıyor

    logger.info("Engine kapatılıyor...")
    del engine


# ─── FastAPI Uygulaması ────────────────────────────────────────────────────────
app = FastAPI(
    title="Melanom Sınıflandırma API",
    description="TensorRT destekli deri lezyonu sınıflandırması",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Şemalar ───────────────────────────────────────────────────────────────────
class Base64Request(BaseModel):
    image_base64: str   # data:image/jpeg;base64,... veya ham base64

class PredictionResponse(BaseModel):
    class_name:    str
    class_index:   int
    confidence:    float          # 0-100 arası %
    probabilities: dict[str, float]
    inference_ms:  float


# ─── Yardımcı: PIL Image → Tahmin ─────────────────────────────────────────────
def predict_image(pil_image: Image.Image) -> PredictionResponse:
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine hazır değil.")

    input_arr = preprocess_image(pil_image)

    t0 = time.perf_counter()
    logits = engine.infer(input_arr)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    probs = softmax(logits)
    class_idx = int(np.argmax(probs))

    return PredictionResponse(
        class_name=CLASS_NAMES[class_idx],
        class_index=class_idx,
        confidence=round(float(probs[class_idx]) * 100, 2),
        probabilities={name: round(float(p) * 100, 2) for name, p in zip(CLASS_NAMES, probs)},
        inference_ms=round(elapsed_ms, 2),
    )


# ─── Endpoint: Dosya Yükleme ───────────────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse)
async def predict_file(file: UploadFile = File(...)):
    """
    Görüntü dosyası (JPEG/PNG) yükleyerek tahmin alın.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Geçersiz dosya türü. Sadece görüntü kabul edilir.")

    try:
        contents = await file.read()
        pil_image = Image.open(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Görüntü okunamadı: {e}")

    return predict_image(pil_image)


# ─── Endpoint: Base64 ──────────────────────────────────────────────────────────
@app.post("/predict/base64", response_model=PredictionResponse)
async def predict_base64(body: Base64Request):
    """
    Base64 kodlu görüntü ile tahmin alın.
    """
    try:
        # "data:image/jpeg;base64,..." formatını temizle
        b64_data = body.image_base64
        if "," in b64_data:
            b64_data = b64_data.split(",", 1)[1]

        image_bytes = base64.b64decode(b64_data)
        pil_image   = Image.open(io.BytesIO(image_bytes))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Base64 decode hatası: {e}")

    return predict_image(pil_image)


# ─── Health Check ──────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "engine": "tensorrt" if TRT_AVAILABLE and ENGINE_PATH.exists() else "onnxruntime",
        "classes": CLASS_NAMES,
    }


# ─── Çalıştır ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,          # Jetson'da tek worker (GPU belleği)
        log_level="info",
    )
