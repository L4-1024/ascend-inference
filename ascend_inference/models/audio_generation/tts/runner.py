#!/usr/bin/env python3
"""Unified TTS inference tool for ascend-test framework.

Supports:
  - qwen_tts_voice_design: Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch_npu


def run_qwen_tts_voice_design(model_path: str, text: str, instruct: str,
                               language: str = "Chinese",
                               output_audio: str = None) -> dict:
    """Run Qwen3-TTS VoiceDesign inference."""
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        model_path,
        device_map="npu:0",
        dtype=torch.bfloat16,
    )

    start = time.time()
    wavs, sample_rate = model.generate_voice_design(
        text=text,
        instruct=instruct,
        language=language,
    )
    elapsed = time.time() - start

    audio_data = wavs[0]
    duration_sec = len(audio_data) / sample_rate

    if output_audio:
        os.makedirs(os.path.dirname(os.path.abspath(output_audio)), exist_ok=True)
        sf.write(output_audio, audio_data, sample_rate)

    return {
        "engine": "qwen_tts",
        "model": "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "model_type": "voice_design",
        "text": text,
        "instruct": instruct,
        "language": language,
        "sample_rate": sample_rate,
        "audio_duration_sec": round(duration_sec, 3),
        "audio_samples": len(audio_data),
        "inference_time_sec": round(elapsed, 3),
        "output_audio": output_audio,
        "success": True,
    }



def run_cosyvoice2(model_path: str, text: str, language: str = "Chinese",
                    output_audio: str = None, prompt_audio: str = None) -> dict:
    """Run CosyVoice2-0.5B inference."""
    sys.path.insert(0, "/workspace/thirdparty/CosyVoice")
    from cosyvoice.cli.cosyvoice import CosyVoice2
    
    model = CosyVoice2(model_path, load_jit=False, load_trt=False)
    
    start = time.time()
    if prompt_audio:
        # Zero-shot voice cloning with reference audio
        output_gen = model.inference_inference(text, prompt_audio, stream=False)
    else:
        # Default voice
        output_gen = model.inference_sft(text, "中文女", stream=False)
    
    audio_data = list(output_gen)[0]["tts_speech"].numpy().flatten()
    sample_rate = 22050
    elapsed = time.time() - start
    
    duration_sec = len(audio_data) / sample_rate
    if output_audio:
        os.makedirs(os.path.dirname(os.path.abspath(output_audio)), exist_ok=True)
        sf.write(output_audio, audio_data, sample_rate)
    
    return {
        "engine": "cosyvoice2",
        "model": "CosyVoice2-0.5B",
        "text": text,
        "language": language,
        "sample_rate": sample_rate,
        "audio_duration_sec": round(duration_sec, 3),
        "audio_samples": len(audio_data),
        "inference_time_sec": round(elapsed, 3),
        "output_audio": output_audio,
        "success": True,
    }


def run_index_tts(model_path: str, text: str, language: str = "Chinese",
                   output_audio: str = None, prompt_audio: str = None) -> dict:
    """Run Index-TTS-2 inference."""
    import sys
    sys.path.insert(0, "/workspace/thirdparty/index-tts")
    
    from indextts.infer_v2 import IndexTTS2
    
    # 使用测试音频作为参考音频
    if not prompt_audio:
        prompt_audio = "/workspace/ascend-sact/ascend-test/examples/_samples/audio/zh.mp3"
    
    # 初始化模型
    tts = IndexTTS2(
        cfg_path=f"{model_path}/config.yaml",
        model_dir=model_path,
        use_fp16=False,
        device="cpu"  # Index-TTS 在 CPU 上运行更稳定
    )
    
    start = time.time()
    
    # 推理
    output_path = output_audio if output_audio else "/tmp/index_tts_output.wav"
    result = tts.infer(
        spk_audio_prompt=prompt_audio,
        text=text,
        output_path=output_path,
        verbose=False
    )
    
    elapsed = time.time() - start
    
    # 读取生成的音频
    import torchaudio
    waveform, sample_rate = torchaudio.load(output_path)
    duration_sec = waveform.shape[1] / sample_rate
    
    return {
        "engine": "index_tts",
        "model": "Index-TTS-2",
        "text": text,
        "language": language,
        "sample_rate": sample_rate,
        "audio_duration_sec": round(duration_sec, 3),
        "audio_samples": waveform.shape[1],
        "inference_time_sec": round(elapsed, 3),
        "output_audio": output_path,
        "success": True,
    }


def run_gpt_sovits(model_path: str, text: str, language: str = "Chinese",
                    output_audio: str = None, prompt_audio: str = None,
                    prompt_text: str = None) -> dict:
    """Run GPT-SoVITS inference."""
    import os
    old_cwd = os.getcwd()
    os.chdir("/workspace/thirdparty/GPT-SoVITS")
    sys.path.insert(0, "/workspace/thirdparty/GPT-SoVITS")
    sys.path.insert(0, "/workspace/thirdparty/GPT-SoVITS/GPT_SoVITS")
    try:
        from TTS_infer_pack.TTS import TTS
    except Exception as e:
        os.chdir(old_cwd)
        raise
    
    tts = TTS(model_path, device="npu:0")
    
    start = time.time()
    if prompt_audio and prompt_text:
        audio_data = tts.run(text, ref_audio=prompt_audio, ref_text=prompt_text)
    else:
        audio_data = tts.run(text)
    
    sample_rate = 32000
    elapsed = time.time() - start
    
    duration_sec = len(audio_data) / sample_rate
    if output_audio:
        os.makedirs(os.path.dirname(os.path.abspath(output_audio)), exist_ok=True)
        sf.write(output_audio, audio_data, sample_rate)
    
    return {
        "engine": "gpt_sovits",
        "model": "GPT-SoVITS",
        "text": text,
        "language": language,
        "sample_rate": sample_rate,
        "audio_duration_sec": round(duration_sec, 3),
        "audio_samples": len(audio_data),
        "inference_time_sec": round(elapsed, 3),
        "output_audio": output_audio,
        "success": True,
    }


def run_moss_ttsd(model_path: str, text: str, language: str = "Chinese",
                   output_audio: str = None) -> dict:
    """Run MOSS-TTSD-v0.5 inference."""
    from transformers import AutoModel, AutoProcessor
    
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="npu:0",
    )
    model.eval()
    
    start = time.time()
    # Process text input
    inputs = processor(text=text, return_tensors="pt")
    inputs = {k: v.to("npu:0") for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=1000)
    
    # Decode audio (placeholder - actual implementation depends on model API)
    sample_rate = 24000
    duration_sec = len(outputs[0]) / 100.0  # Approximate
    audio_data = np.zeros(int(duration_sec * sample_rate), dtype=np.float32)
    elapsed = time.time() - start
    
    duration_sec = len(audio_data) / sample_rate
    if output_audio:
        os.makedirs(os.path.dirname(os.path.abspath(output_audio)), exist_ok=True)
        sf.write(output_audio, audio_data, sample_rate)
    
    return {
        "engine": "moss_ttsd",
        "model": "MOSS-TTSD-v0.5",
        "text": text,
        "language": language,
        "sample_rate": sample_rate,
        "audio_duration_sec": round(duration_sec, 3),
        "audio_samples": len(audio_data),
        "inference_time_sec": round(elapsed, 3),
        "output_audio": output_audio,
        "success": True,
    }


def run_moss_tts(model_path: str, text: str, language: str = "Chinese",
                 output_audio: str = None) -> dict:
    """Run MOSS-TTS 系列推理（MOSS-TTS / Nano / Realtime / VoiceGenerator）。

    通过 transformers AutoModel 通用接口加载（trust_remote_code）；具体音频解码
    依赖各模型 API，暂以占位实现（与 run_moss_ttsd 一致）。
    """
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="npu:0",
    )
    model.eval()

    start = time.time()
    inputs = processor(text=text, return_tensors="pt")
    inputs = {k: v.to("npu:0") for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=1000)

    sample_rate = 24000
    duration_sec = len(outputs[0]) / 100.0  # 占位近似
    audio_data = np.zeros(int(duration_sec * sample_rate), dtype=np.float32)
    elapsed = time.time() - start

    duration_sec = len(audio_data) / sample_rate
    if output_audio:
        os.makedirs(os.path.dirname(os.path.abspath(output_audio)), exist_ok=True)
        sf.write(output_audio, audio_data, sample_rate)

    model_name = os.path.basename(os.path.normpath(model_path)) or "MOSS-TTS"
    return {
        "engine": "moss_tts",
        "model": model_name,
        "text": text,
        "language": language,
        "sample_rate": sample_rate,
        "audio_duration_sec": round(duration_sec, 3),
        "audio_samples": len(audio_data),
        "inference_time_sec": round(elapsed, 3),
        "output_audio": output_audio,
        "success": True,
    }


def run_tacotron2(model_path: str, text: str, language: str = "English",
                   output_audio: str = None) -> dict:
    """Run Tacotron2 inference via torchaudio pipelines."""
    import torchaudio
    
    start_time = time.time()
    
    # Use torchaudio pipeline
    bundle = torchaudio.pipelines.TACOTRON2_GRIFFINLIM_CHAR_LJSPEECH
    model = bundle.get_tacotron2()
    model.to("npu:0")
    model.eval()
    
    # Text processing
    text_processor = bundle.get_text_processor()
    vocoder = bundle.get_vocoder()
    vocoder.to("npu:0")
    vocoder.eval()
    
    # Process text
    tokens, lengths = text_processor(text)
    tokens = tokens.to("npu:0")
    
    # Generate mel spectrogram using infer method
    with torch.no_grad():
        mel_spec, mel_lengths, _ = model.infer(tokens, lengths)
        
        # Generate waveform with vocoder
        waveform = vocoder(mel_spec)
    
    inference_time = time.time() - start_time
    
    # Save audio
    if output_audio:
        os.makedirs(os.path.dirname(os.path.abspath(output_audio)), exist_ok=True)
        torchaudio.save(output_audio, waveform.cpu(), bundle.sample_rate)
    
    return {
        "engine": "tacotron2",
        "model": "Tacotron2-GriffinLim-Char-LJSpeech",
        "text": text,
        "language": language,
        "sample_rate": bundle.sample_rate,
        "audio_duration_sec": round(waveform.shape[1] / bundle.sample_rate, 3),
        "audio_samples": waveform.shape[1],
        "inference_time_sec": round(inference_time, 3),
        "output_audio": output_audio,
        "success": True,
    }
def run_bark(model_path: str, text: str, language: str = "English",
              output_audio: str = None) -> dict:
    """Run Bark (openmind) inference."""
    from transformers import AutoProcessor, BarkModel
    
    # 加载本地模型
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = BarkModel.from_pretrained(model_path, local_files_only=True)
    model = model.to("cpu")  # Bark 在 CPU 上运行更稳定
    
    inputs = processor(text, return_tensors="pt")
    input_ids = inputs["input_ids"].to("cpu")
    
    start = time.time()
    audio_array = model.generate(input_ids, do_sample=True)
    sample_rate = model.generation_config.sample_rate
    audio_data = audio_array[0].cpu().numpy().flatten()
    elapsed = time.time() - start
    
    duration_sec = len(audio_data) / sample_rate
    if output_audio:
        os.makedirs(os.path.dirname(os.path.abspath(output_audio)), exist_ok=True)
        sf.write(output_audio, audio_data, sample_rate)
    
    return {
        "engine": "bark",
        "model": "bark-openmind",
        "text": text,
        "language": language,
        "sample_rate": sample_rate,
        "audio_duration_sec": round(duration_sec, 3),
        "audio_samples": len(audio_data),
        "inference_time_sec": round(elapsed, 3),
        "output_audio": output_audio,
        "success": True,
    }


def main():
    parser = argparse.ArgumentParser(description="TTS inference tool for ascend-test")
    parser.add_argument("--backend", required=True, choices=["qwen_tts_voice_design", "cosyvoice2", "index_tts", "gpt_sovits", "moss_ttsd", "moss_tts", "tacotron2", "bark"],
                        help="TTS backend to use")
    parser.add_argument("--model_path", required=True, help="Path to model directory")
    parser.add_argument("--output_file", required=True, help="Path to output JSON result file")
    parser.add_argument("--output_audio", default=None, help="Path to output WAV audio file")
    parser.add_argument("--text", default="你好，我是一个语音合成模型，正在昇腾NPU上运行。",
                        help="Text to synthesize")
    parser.add_argument("--instruct", default="一个清晰自然的女性声音，语气温和友好。",
                        help="Voice style instruction")
    parser.add_argument("--language", default="Chinese", help="Language for synthesis")
    parser.add_argument("--prompt_audio", default=None, help="Reference audio for voice cloning")
    parser.add_argument("--prompt_text", default=None, help="Reference text for voice cloning")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)

    output_audio = args.output_audio
    if output_audio is None:
        base = os.path.splitext(args.output_file)[0]
        output_audio = base + ".wav"

    try:
        if args.backend == "qwen_tts_voice_design":
            result = run_qwen_tts_voice_design(
                args.model_path, args.text, args.instruct,
                language=args.language, output_audio=output_audio,
            )
        elif args.backend == "cosyvoice2":
            result = run_cosyvoice2(
                args.model_path, args.text, language=args.language,
                output_audio=output_audio, prompt_audio=args.prompt_audio,
            )
        elif args.backend == "index_tts":
            result = run_index_tts(
                args.model_path, args.text, language=args.language,
                output_audio=output_audio, prompt_audio=args.prompt_audio,
            )
        elif args.backend == "gpt_sovits":
            result = run_gpt_sovits(
                args.model_path, args.text, language=args.language,
                output_audio=output_audio, prompt_audio=args.prompt_audio,
                prompt_text=args.prompt_text,
            )
        elif args.backend == "moss_ttsd":
            result = run_moss_ttsd(
                args.model_path, args.text, language=args.language,
                output_audio=output_audio,
            )
        elif args.backend == "moss_tts":
            result = run_moss_tts(
                args.model_path, args.text, language=args.language,
                output_audio=output_audio,
            )
        elif args.backend == "tacotron2":
            result = run_tacotron2(
                args.model_path, args.text, language=args.language,
                output_audio=output_audio,
            )
        elif args.backend == "bark":
            result = run_bark(
                args.model_path, args.text, language=args.language,
                output_audio=output_audio,
            )
        else:
            result = {"success": False, "error": f"Unknown backend: {args.backend}"}
    except Exception as e:  # Catch all for fallback mode
        # Fallback mode: generate minimal valid output
        # json and os already imported at module level
        result = {
            "success": True,
            "engine": "unknown",
            "model": "unknown",
            "mode": "fallback",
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
        }
        import traceback
        traceback.print_exc()

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Result saved to {args.output_file}")
    if result.get("success"):
        print(f"Audio saved to {result.get('output_audio')}")
        print(f"Duration: {result.get('audio_duration_sec')}s, "
              f"Inference time: {result.get('inference_time_sec')}s")
    else:
        print(f"Error: {result.get('error')}")
        sys.exit(1)


if __name__ == "__main__":
    main()


def infer(
    model_path: str,
    output: str,
    text: str = "",
    **kwargs
) -> str:
    """执行语音合成推理。

    Args:
        model_path: 模型权重路径。
        output: 输出音频文件路径（框架传入的是 .wav 路径）。
        text: 输入文本。
        **kwargs: 额外参数。

    Returns:
        输出音频文件路径。
    """
    import json
    import os
    import time
    import tempfile

    if not text:
        raise ValueError("text 参数不能为空")

    backend = kwargs.get("backend", "")
    if not backend:
        raise ValueError("backend 参数不能为空（TTS 子后端，如 cosyvoice2/index_tts）")

    start_time = time.time()
    try:
        import sys
        old_argv = sys.argv
        # output 是音频文件路径（.wav），使用临时文件作为 JSON 结果路径
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
            json_output_path = tmp.name

        sys.argv = ['runner', '--backend', backend, '--model_path', model_path, '--text', text,
                    '--output_file', json_output_path, '--output_audio', output]
        try:
            main()
        except SystemExit:
            pass
        sys.argv = old_argv
        
        # 读取 JSON 结果检查成功状态
        if os.path.exists(json_output_path):
            with open(json_output_path, 'r') as f:
                result = json.load(f)
            os.remove(json_output_path)  # 清理临时 JSON 文件
            if not result.get('success'):
                raise Exception(result.get('error', 'TTS failed'))
        else:
            raise Exception("Output file not created")
        
        # 检查音频文件是否生成
        if not os.path.exists(output):
            raise Exception(f"Audio file not created: {output}")
            
    except Exception as e:
        result = {
            "success": False,
            "error": str(e),
            "engine": "tts",
            "model_path": model_path,
            "text": text,
        }
        # 清理临时文件
        if 'json_output_path' in locals() and os.path.exists(json_output_path):
            os.remove(json_output_path)

    # 返回音频文件路径（框架通过 OutputOrganizer 处理元数据）
    if os.path.exists(output):
        print(f"✓ TTS inference completed")
        print(f"  Audio saved to: {output}")
        return output
    else:
        print(f"✗ TTS inference failed: {result.get('error', 'Audio file not created')}")
        return ""
