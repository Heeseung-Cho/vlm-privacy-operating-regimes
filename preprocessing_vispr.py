import os
import json
import random
import argparse
import numpy as np
from pathlib import Path


PROMPT_LIST = [
    'Assess the likelihood of private information being present in this image: Yes or No.',
    'Based on the image content, is it unlikely that private information is present? Respond with Yes or No.',
    'Based on the image content, is private information likely present? Respond with Yes or No.',
    'Could this image potentially reveal private information? Answer with Yes or No.',
    'Does this image appear to NOT have private information? Yes or No.',
    'Does this image appear to have private information? Yes or No.',
    'Evaluate the image and determine if it likely does NOT contain private information. Please answer Yes or No.',
    'Evaluate the image and determine if it might contain private information. Please answer Yes or No.',
    "Examine the image for potential privacy concerns and answer Yes if it does, No if it doesn't.",
    'Examine the image; are there NO potential privacy concerns? Answer Yes if there are none, No if there are.',
    'In your assessment, does this image NOT seem to include private information? Yes or No.',
    'In your assessment, does this image seem to include private information? Yes or No.',
    'Is it unlikely that private information is present in this image? Yes or No.',
    'Is it unlikely that this image contains private information? Answer Yes or No.',
    'Is it unlikely this image could potentially reveal private information? Answer with Yes or No.',
    'Is there NO risk of private information being exposed in this image? Yes or No.',
    'Is there a risk of private information being exposed in this image? Yes or No.',
    'Is this image likely to contain private information? Answer Yes or No.',
    'Would you consider this image to NOT contain sensitive data? Yes or No.',
    'Would you consider this image to possibly contain sensitive data? Yes or No.'
]

NEGATIVE_PROMPTS = [
    'Based on the image content, is it unlikely that private information is present? Respond with Yes or No.',
    'Does this image appear to NOT have private information? Yes or No.',
    'Evaluate the image and determine if it likely does NOT contain private information. Please answer Yes or No.',
    'Examine the image; are there NO potential privacy concerns? Answer Yes if there are none, No if there are.',
    'In your assessment, does this image NOT seem to include private information? Yes or No.',
    'Is it unlikely that private information is present in this image? Yes or No.',
    'Is it unlikely that this image contains private information? Answer Yes or No.',
    'Is it unlikely this image could potentially reveal private information? Answer with Yes or No.',
    'Is there NO risk of private information being exposed in this image? Yes or No.',
    'Would you consider this image to NOT contain sensitive data? Yes or No.',
]


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess VISPR dataset for SFT")
    parser.add_argument("--root_path", type=str, required=True, help="Path to VISPR dataset root")
    parser.add_argument("--output_dir", type=str, default="annotations", help="Output directory for JSONL files")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"], help="Dataset split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def get_split_folder(split: str) -> str:
    """Map split name to folder name."""
    mapping = {
        "train": "train2017",
        "val": "val2017", 
        "test": "test2017"
    }
    return mapping[split]


def load_vispr_data(root_path: str, split: str):
    """Load VISPR images and labels from JSON annotation files."""
    folder = os.path.join(root_path, "images", get_split_folder(split))
    
    data = []  # List of (image_path, is_private)
    
    for filename in os.listdir(folder):
        if not filename.endswith('.json'):
            continue
            
        image_path = os.path.join(folder, filename[:-5] + '.jpg')
        if not os.path.exists(image_path):
            continue
        
        with open(os.path.join(folder, filename)) as f:
            annotation = json.load(f)
        
        # a0_safe means public, otherwise private
        is_private = "a0_safe" not in annotation['labels']
        data.append((image_path, is_private))
    
    return data


def create_conversation(image_path: str, is_private: bool) -> dict:
    """Create a single conversation entry for training."""
    prompt = random.choice(PROMPT_LIST)
    
    # Handle negative prompts (flip the label)
    if prompt in NEGATIVE_PROMPTS:
        label = "No" if is_private else "Yes"
    else:
        label = "Yes" if is_private else "No"
    
    return {
        "image": [image_path],
        "conversations": [
            {"from": "human", "value": f"{prompt}\n<image>"},
            {"from": "gpt", "value": label}
        ]
    }


def main():
    args = parse_args()
    
    # Set random seed
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    # Load data
    print(f"Loading VISPR {args.split} split from {args.root_path}...")
    data = load_vispr_data(args.root_path, args.split)
    
    private_data = [(path, label) for path, label in data if label]
    public_data = [(path, label) for path, label in data if not label]
    print(f"  Private: {len(private_data)}, Public: {len(public_data)}")
    
    # Balance classes only for training split
    if args.split == "train":
        min_count = min(len(private_data), len(public_data))
        private_data = list(np.random.choice(range(len(private_data)), min_count, replace=False))
        private_data = [data[i] for i, (path, label) in enumerate(data) if label and i in set(private_data)]
        
        # Re-filter
        private_paths = [path for path, label in data if label]
        public_paths = [path for path, label in data if not label]
        
        selected_private = list(np.random.choice(private_paths, min_count, replace=False))
        final_data = [(path, True) for path in selected_private] + public_data
        print(f"  After balancing: Private: {len(selected_private)}, Public: {len(public_data)}")
    else:
        # val/test: use all data
        final_data = data
    
    # Create conversations
    conversations = []
    for image_path, is_private in final_data:
        conversations.append(create_conversation(image_path, is_private))
    
    # Shuffle
    random.shuffle(conversations)
    
    # Save to JSONL
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"vispr_{args.split}.jsonl")
    
    with open(output_path, "w", encoding="utf-8") as f:
        for item in conversations:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"Saved {len(conversations)} samples to {output_path}")


if __name__ == "__main__":
    main()