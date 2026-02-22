import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.qwen3_vl_embedding import Qwen3VLEmbedder

def main() -> None:
    model = Qwen3VLEmbedder(
        model_name_or_path="./models/Qwen3-VL-Embedding-2B",
        # flash_attention_2 for better acceleration and memory saving
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    inputs = [
        {
            "text": "A woman playing with her dog on a beach at sunset.",
            "instruction": "Retrieve images or text relevant to the user's query.",
        },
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
    ]

    embeddings = model.process(inputs)
    print(embeddings @ embeddings.T)


if __name__ == "__main__":
    main()
