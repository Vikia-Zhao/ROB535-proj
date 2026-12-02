import os
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig,
)


def main():
    # Local model and CARLA image paths
    model_path = Path(os.environ["LOCALAPPDATA"]) / "CAW4B"
    image_path = Path(__file__).resolve().parent / "outputs" / "carla_test.png"

    print("Model path:", model_path)
    print("Image path:", image_path)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    # Configure 4-bit quantization
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    # Load processor and model
    print("Loading model...")
    start = time.time()

    processor = AutoProcessor.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    model = AutoModelForMultimodalLM.from_pretrained(
        str(model_path),
        quantization_config=quant_config,
        device_map={"": 0},
        dtype=torch.bfloat16,
        local_files_only=True,
    )

    model.eval()

    print("Model loading time (s):", time.time() - start)

    # Load CARLA image
    image = Image.open(image_path).convert("RGB")

    # Prepare multimodal prompt
    prompt = (
        "What vehicle is directly ahead? "
        "Answer in one short sentence."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"enable_thinking": False},
    ).to("cuda:0")

    # Run inference
    print("Running visual inference...")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start = time.time()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
        )

    torch.cuda.synchronize()

    elapsed = time.time() - start

    # Decode generated response
    generated = outputs[:, inputs["input_ids"].shape[1]:]

    # Calculate inference speed
    print("Generated tokens:", generated.shape[1])
    print("Tokens per second:", generated.shape[1] / elapsed)

    response = processor.batch_decode(
        generated,
        skip_special_tokens=True,
    )[0]

    peak_memory = torch.cuda.max_memory_allocated() / 1024**3

    # Display results
    print("\n========== VLM RESPONSE ==========")
    print(response)
    print("==================================")
    print("Inference time (s):", elapsed)
    print("Peak GPU memory (GiB):", peak_memory)

    # Save results
    output_path = image_path.parent / "vlm_response_no_thinking.txt"

    output_path.write_text(
        response
        + f"\n\nInference time (s): {elapsed:.2f}"
        + f"\nPeak GPU memory (GiB): {peak_memory:.2f}",
        encoding="utf-8",
    )

    print("Response saved:", output_path)


if __name__ == "__main__":
    main()
