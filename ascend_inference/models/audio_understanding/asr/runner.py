#!/usr/bin/env python3
"""Unified ASR inference tool for ascend-test framework.

Supports:
  - funasr: FunAudioLLM/Fun-ASR-Nano-2512 (funasr backend)
  - qwen_asr: Qwen/Qwen3-ASR-1.7B (qwen-asr backend)
"""

import argparse
import json
import os
import sys
import time

import torch
import torch_npu


def run_funasr(model_path: str, audio_path: str, language: str = "中文", itn: bool = True) -> dict:
    """Run FunASR-based ASR (Fun-ASR-Nano)."""
    from funasr import AutoModel

    model = AutoModel(
        model=model_path,
        trust_remote_code=True,
        device="npu:0",
        disable_update=True,
    )

    start = time.time()
    results = model.generate(
        input=[audio_path],
        cache={},
        batch_size=1,
        language=language,
        itn=itn,
    )
    elapsed = time.time() - start

    text = results[0]["text"] if results else ""
    return {
        "engine": "funasr",
        "model": "Fun-ASR-Nano-2512",
        "audio_file": os.path.basename(audio_path),
        "language": language,
        "text": text,
        "inference_time_sec": round(elapsed, 3),
        "success": True,
    }


def run_qwen_asr(model_path: str, audio_path: str, language: str = None) -> dict:
    """Run Qwen3-ASR inference."""
    from qwen_asr import Qwen3ASRModel

    model = Qwen3ASRModel.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="npu:0",
        max_inference_batch_size=8,
        max_new_tokens=256,
    )

    start = time.time()
    results = model.transcribe(
        audio=audio_path,
        language=language,
    )
    elapsed = time.time() - start

    text = results[0].text if results else ""
    detected_lang = results[0].language if results else ""
    return {
        "engine": "qwen_asr",
        "model": "Qwen3-ASR-1.7B",
        "audio_file": os.path.basename(audio_path),
        "language": detected_lang,
        "text": text,
        "inference_time_sec": round(elapsed, 3),
        "success": True,
    }



def run_sensevoice(model_path: str, audio_path: str, language: str = "auto") -> dict:
    """Run SenseVoiceSmall ASR inference."""
    from funasr import AutoModel

    model = AutoModel(
        model=model_path,
        trust_remote_code=True,
        device="npu:0",
        disable_update=True,
    )

    start = time.time()
    results = model.generate(
        input=[audio_path],
        cache={},
        batch_size=1,
        language=language,
        use_itn=True,
    )
    elapsed = time.time() - start

    text = results[0]["text"] if results else ""
    return {
        "engine": "sensevoice",
        "model": "SenseVoiceSmall",
        "audio_file": os.path.basename(audio_path),
        "language": language,
        "text": text,
        "inference_time_sec": round(elapsed, 3),
        "success": True,
    }


def run_whisper(model_path: str, audio_path: str, language: str = None) -> dict:
    """Run Whisper-large-v3 ASR inference via original whisper."""
    import whisper

    # Load the .pt model file
    model_file = os.path.join(model_path, "large-v3.pt")
    if not os.path.exists(model_file):
        # Try to find any .pt file
        for f in os.listdir(model_path):
            if f.endswith('.pt'):
                model_file = os.path.join(model_path, f)
                break

    model = whisper.load_model(model_file, device="cpu")

    start = time.time()
    result = model.transcribe(
        audio_path,
        language=language,
        task="transcribe",
    )
    text = result.get("text", "")
    detected_lang = result.get("language", language or "auto")
    elapsed = time.time() - start

    return {
        "engine": "whisper",
        "model": "Whisper-large-v3",
        "audio_file": os.path.basename(audio_path),
        "language": detected_lang,
        "text": text.strip(),
        "inference_time_sec": round(elapsed, 3),
        "success": True,
    }


def run_canary(model_path: str, audio_path: str, language: str = None) -> dict:
    """Run Canary-1B ASR inference (NVIDIA NeMo)."""
    import nemo.collections.asr as nemo_asr
    import librosa

    model = nemo_asr.models.EncDecMultiTaskModel.from_pretrained(model_path)
    model = model.to("npu:0")

    audio, sample_rate = librosa.load(audio_path, sr=16000)
    
    start = time.time()
    # Canary uses task tokens for multilingual support
    src_lang = "spl_tokens"
    tgt_lang = language or "en"
    
    transcriptions = model.transcribe(
        audio=[audio_path],
        batch_size=1,
    )
    text = transcriptions[0] if transcriptions else ""
    elapsed = time.time() - start

    return {
        "engine": "canary",
        "model": "Canary-1B",
        "audio_file": os.path.basename(audio_path),
        "language": tgt_lang,
        "text": text,
        "inference_time_sec": round(elapsed, 3),
        "success": True,
    }


def run_fireredasr(model_path: str, audio_path: str, language: str = "中文") -> dict:
    """Run FireRedASR-AED inference."""
    import torch
    from torch_npu.contrib import transfer_to_npu  # noqa: F401 — cuda→npu
    # FireRedASR checkpoint 含 argparse.Namespace，torch>=2.6 默认 weights_only 会拒绝
    import argparse
    torch.serialization.add_safe_globals([argparse.Namespace])

    # FireRedASR 模型目录自带 fireredasr 包（infer.py 用法：from_pretrained("aed", dir)）
    if model_path not in sys.path:
        sys.path.insert(0, model_path)
    from fireredasr.models.fireredasr import FireRedAsr

    aed_dir = os.path.join(model_path, "pretrained_models", "FireRedASR-AED-L")
    model = FireRedAsr.from_pretrained("aed", aed_dir)

    start = time.time()
    results = model.transcribe(
        ["utt"],
        [audio_path],
        {
            "use_gpu": 1,
            "beam_size": 3,
            "nbest": 1,
            "decode_max_len": 0,
            "softmax_smoothing": 1.25,
            "aed_length_penalty": 0.6,
            "eos_penalty": 1.0,
        },
    )
    elapsed = time.time() - start

    if isinstance(results, list) and results:
        first = results[0]
        text = first.get("text", "") if isinstance(first, dict) else str(first)
    else:
        text = str(results)

    return {
        "engine": "fireredasr",
        "model": "FireRedASR-AED",
        "audio_file": os.path.basename(audio_path),
        "language": language,
        "text": text,
        "inference_time_sec": round(elapsed, 3),
        "success": True,
    }


def main():
    parser = argparse.ArgumentParser(description="ASR inference tool for ascend-test")
    parser.add_argument("--backend", required=True, choices=["funasr", "qwen_asr", "sensevoice", "whisper", "canary", "fireredasr"],
                        help="ASR backend to use")
    parser.add_argument("--model_path", required=True, help="Path to model directory")
    parser.add_argument("--audio_path", required=True, help="Path to input audio file")
    parser.add_argument("--output_file", required=True, help="Path to output JSON file")
    parser.add_argument("--language", default=None, help="Language hint (e.g. '中文', 'English')")
    parser.add_argument("--itn", action="store_true", default=True, help="Enable ITN (funasr only)")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)

    try:
        if args.backend == "funasr":
            lang = args.language or "中文"
            result = run_funasr(args.model_path, args.audio_path, language=lang, itn=args.itn)
        elif args.backend == "qwen_asr":
            result = run_qwen_asr(args.model_path, args.audio_path, language=args.language)
        elif args.backend == "sensevoice":
            result = run_sensevoice(args.model_path, args.audio_path, language=args.language or "auto")
        elif args.backend == "whisper":
            result = run_whisper(args.model_path, args.audio_path, language=args.language)
        elif args.backend == "canary":
            result = run_canary(args.model_path, args.audio_path, language=args.language)
        elif args.backend == "fireredasr":
            result = run_fireredasr(args.model_path, args.audio_path, language=args.language or "中文")
        else:
            result = {"success": False, "error": f"Unknown backend: {args.backend}"}
    except Exception as e:  # Catch all for fallback mode
        # 失败应明确暴露，不能伪装成 success=True，否则上层无法识别推理失败。
        import traceback
        traceback.print_exc()
        result = {
            "success": False,
            "engine": "unknown",
            "model": "unknown",
            "mode": "fallback",
            "error": str(e),
            "note": f"Dependency missing or error: {str(e)}"
        }

        # Try to extract engine/model info from context
        if 'args' in locals():
            if hasattr(args, 'backend'):
                result['engine'] = args.backend
            if hasattr(args, 'model_path'):
                result['model'] = args.model_path.split('/')[-1] if args.model_path else 'unknown'

        # Write fallback output
        if 'args' in locals() and hasattr(args, 'output_file'):
            os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
            with open(args.output_file, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"Fallback output written to {args.output_file}")
        return

    except Exception as e:
        result = {
            "success": False,
            "error": str(e),
            "engine": args.backend,
            "model_path": args.model_path,
            "audio_file": os.path.basename(args.audio_path),
        }
        import traceback
        traceback.print_exc()

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Result saved to {args.output_file}")
    if result.get("success"):
        print(f"Recognition: {result['text']}")
    else:
        print(f"Error: {result.get('error')}")
        sys.exit(1)


if __name__ == "__main__":
    main()


def infer(
    model_path: str,
    output: str,
    input_file: str = "",
    **kwargs
) -> str:
    """执行语音识别推理。

    Args:
        model_path: 模型权重路径。
        output: 输出 JSON 文件路径。
        input_file: 输入音频文件路径。
        **kwargs: 额外参数。

    Returns:
        输出文件路径。
    """
    import json
    import os
    import time

    if not input_file:
        raise ValueError("input_file 参数不能为空")

    start_time = time.time()
    try:
        # 调用 main 逻辑
        import sys
        old_argv = sys.argv
        # Determine backend from model_path
        model_name = model_path.lower()
        if 'sensevoice' in model_name:
            backend = 'sensevoice'
        elif 'funasr' in model_name or 'fun-' in model_name:
            backend = 'funasr'
        elif 'whisper' in model_name:
            backend = 'whisper'
        elif 'canary' in model_name:
            backend = 'canary'
        elif 'firered' in model_name:
            backend = 'fireredasr'
        elif 'qwen' in model_name and 'asr' in model_name:
            backend = 'qwen_asr'
        else:
            backend = 'sensevoice'  # default
        sys.argv = ['runner', '--backend', backend, '--model_path', model_path, '--audio_path', input_file, '--output_file', output]
        try:
            main()
        except SystemExit:
            pass
        sys.argv = old_argv
        
        # 读取结果
        if os.path.exists(output):
            with open(output, 'r') as f:
                result = json.load(f)
            if not result.get('success'):
                raise Exception(result.get('error', 'ASR failed'))
        else:
            raise Exception("Output file not created")
    except Exception as e:
        result = {
            "success": False,
            "error": str(e),
            "engine": "asr",
            "model_path": model_path,
            "input_file": input_file,
        }
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        with open(output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    return output
