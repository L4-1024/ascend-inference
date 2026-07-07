#!/usr/bin/env python3
"""NLP embedding/inference tool for ascend-test framework.

Supports:
  - macbert: Chinese-MacBERT-Large (MLM-corrected BERT for Chinese NLP tasks)
"""

import argparse
import json
import os
import sys
import time

import torch
import torch_npu


def run_macbert(model_path: str, text: str,
                task: str = "embedding") -> dict:
    """Run MacBERT inference for text encoding/embedding."""
    from transformers import AutoTokenizer, AutoModel

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path)
    model = model.to("npu:0")
    model.eval()

    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    inputs = {k: v.to("npu:0") for k, v in inputs.items()}

    start = time.time()
    with torch.no_grad():
        outputs = model(**inputs)
        # CLS token embedding as sentence representation
        cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()
        # Mean pooling as alternative
        attention_mask = inputs["attention_mask"].unsqueeze(-1).cpu()
        mean_embedding = (outputs.last_hidden_state.cpu() * attention_mask).sum(1) / attention_mask.sum(1)
        mean_embedding = mean_embedding.numpy().flatten()
    elapsed = time.time() - start

    return {
        "engine": "macbert",
        "model": "Chinese-MacBERT-Large",
        "input_text": text,
        "task": task,
        "embedding_dim": len(cls_embedding),
        "cls_embedding_norm": round(float((cls_embedding ** 2).sum() ** 0.5), 4),
        "mean_embedding_norm": round(float((mean_embedding ** 2).sum() ** 0.5), 4),
        "inference_time_sec": round(elapsed, 3),
        "success": True,
    }


def main():
    parser = argparse.ArgumentParser(description="NLP embedding tool for ascend-test")
    parser.add_argument("--backend", required=True, choices=["macbert"],
                        help="NLP backend")
    parser.add_argument("--model_path", required=True, help="Path to model directory")
    parser.add_argument("--text", required=True, help="Input text")
    parser.add_argument("--output_file", required=True, help="Path to output JSON")
    parser.add_argument("--task", default="embedding", choices=["embedding", "classification"],
                        help="Task type")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)

    try:
        if args.backend == "macbert":
            result = run_macbert(args.model_path, args.text, task=args.task)
        else:
            result = {"success": False, "error": f"Unknown backend: {args.backend}"}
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
        print(f"Embedding dim: {result['embedding_dim']}")
        print(f"CLS norm: {result['cls_embedding_norm']}")
        print(f"Inference: {result['inference_time_sec']}s")
    else:
        print(f"Error: {result.get('error')}")
        sys.exit(1)


if __name__ == "__main__":
    main()


def infer(
    model_path: str,
    output: str,
    text: str = "这是一个测试文本",
    task: str = "embedding",
    **kwargs
) -> str:
    """执行 NLP 推理（embedding 提取）。

    Args:
        model_path: 模型权重路径。
        output: 输出 JSON 文件路径。
        text: 输入文本。
        task: 任务类型（embedding/classification）。

    Returns:
        输出文件路径。
    """
    import os
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    
    try:
        result = run_macbert(model_path, text, task=task)
    except Exception as e:
        result = {
            "success": False,
            "error": str(e),
            "engine": "macbert",
            "model_path": model_path,
        }
        import traceback
        traceback.print_exc()
    
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"Result saved to {output}")
    if result.get("success"):
        print(f"Embedding dim: {result['embedding_dim']}")
        print(f"CLS norm: {result['cls_embedding_norm']}")
        print(f"Inference: {result['inference_time_sec']}s")
    else:
        print(f"Error: {result.get('error')}")
    
    return output
