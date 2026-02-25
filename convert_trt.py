#!/usr/bin/env python3
"""
ONNX → TensorRT FP16 Dönüşüm Scripti
Jetson Orin Nano üzerinde çalıştırın.

Kullanım:
  python convert_trt.py --onnx model.onnx --engine model.engine
  
  Ya da doğrudan trtexec ile:
  trtexec --onnx=model.onnx --saveEngine=model.engine --fp16 --workspace=2048
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def convert_with_trtexec(onnx_path: str, engine_path: str, fp16: bool = True,
                          workspace_mb: int = 2048) -> bool:
    """
    trtexec CLI aracı ile dönüşüm yapar.
    trtexec, Jetson JetPack ile birlikte gelir.
    """
    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--workspace={workspace_mb}",
    ]
    if fp16:
        cmd.append("--fp16")

    logger.info(f"Komut: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"trtexec hatası:\n{result.stderr}")
        return False

    logger.info(f"Dönüşüm başarılı: {engine_path}")
    return True


def convert_with_python_api(onnx_path: str, engine_path: str, fp16: bool = True,
                              workspace_gb: float = 2.0) -> bool:
    """
    Python TensorRT API ile dönüşüm yapar.
    trtexec mevcut değilse bu yöntem kullanılır.
    """
    try:
        import tensorrt as trt
    except ImportError:
        logger.error("TensorRT Python paketi bulunamadı.")
        return False

    logger.info("Python TensorRT API ile dönüşüm başlıyor...")

    trt_logger  = trt.Logger(trt.Logger.INFO)
    builder     = trt.Builder(trt_logger)
    network     = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser      = trt.OnnxParser(network, trt_logger)
    config      = builder.create_builder_config()

    # Bellek limiti (Jetson 8GB için güvenli limit)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))

    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        logger.info("FP16 modu aktif")
    else:
        logger.warning("FP16 desteklenmiyor, FP32 kullanılacak.")

    # ONNX parse
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error(f"ONNX Parse Hatası: {parser.get_error(i)}")
            return False

    logger.info(f"Ağ: {network.num_layers} katman, {network.num_inputs} giriş, {network.num_outputs} çıkış")

    # Engine oluştur ve kaydet
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        logger.error("Engine oluşturulamadı.")
        return False

    with open(engine_path, "wb") as f:
        f.write(serialized_engine)

    logger.info(f"Engine kaydedildi: {engine_path} ({Path(engine_path).stat().st_size / 1e6:.1f} MB)")
    return True


def main():
    parser = argparse.ArgumentParser(description="ONNX → TensorRT Dönüştürücü")
    parser.add_argument("--onnx",      default="model.onnx",   help="ONNX model yolu")
    parser.add_argument("--engine",    default="model.engine", help="Çıkış engine yolu")
    parser.add_argument("--no-fp16",   action="store_true",    help="FP16'yı devre dışı bırak")
    parser.add_argument("--workspace", default=2048, type=int, help="Workspace (MB)")
    args = parser.parse_args()

    if not Path(args.onnx).exists():
        logger.error(f"ONNX dosyası bulunamadı: {args.onnx}")
        sys.exit(1)

    fp16 = not args.no_fp16

    # Önce trtexec dene, yoksa Python API kullan
    trtexec_result = subprocess.run(["which", "trtexec"], capture_output=True)
    if trtexec_result.returncode == 0:
        success = convert_with_trtexec(args.onnx, args.engine, fp16, args.workspace)
    else:
        logger.info("trtexec bulunamadı, Python API kullanılıyor.")
        success = convert_with_python_api(args.onnx, args.engine, fp16, args.workspace / 1024)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
