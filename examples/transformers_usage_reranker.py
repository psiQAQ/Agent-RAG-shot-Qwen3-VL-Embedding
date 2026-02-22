import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.qwen3_vl_reranker import Qwen3VLReranker


def main() -> None:
    model = Qwen3VLReranker(
        model_name_or_path="./models/Qwen3-VL-Reranker-2B",
        # flash_attention_2 for better acceleration and memory saving
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    inputs = {
        "instruction": "Retrieve images or text relevant to the user's query.",
        "query": {"text": "A woman playing with her dog on a beach at sunset."},
        "documents": [
            {
                "text": "A woman shares a joyful moment with her golden retriever on a sun-drenched beach at sunset, as the dog offers its paw in a heartwarming display of companionship and trust.",
            },
            {
                "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
            },
            {
                "text": "A woman shares a joyful moment with her golden retriever on a sun-drenched beach at sunset, as the dog offers its paw in a heartwarming display of companionship and trust.",
                "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
            },
        ],
        "fps": 1.0,
        "max_frames": 64,
    }

    scores = model.process(inputs)
    print(scores)


if __name__ == "__main__":
    main()
