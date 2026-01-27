from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from pathlib import Path
import json

PRIVATE_CLASSES = ["private"]


class VISPR(Dataset):
    def __init__(self, root_dir, transform=transforms.Resize(240)):
        self.root_dir = Path(root_dir)
        self.img_folder = self.root_dir / "test2017"
        image_extensions = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".png"}
        annotation_extensions = {".json"}
        self.images = sorted([
            file
            for file in self.img_folder.iterdir()
            if file.suffix.lower() in image_extensions
        ])
        annotations = sorted([
            file
            for file in self.img_folder.iterdir()
            if file.suffix.lower() in annotation_extensions
        ])
        self.img_id_to_label = {}
        self.transform = transform
        self.positives = 0
        self.negatives = 0
        for ann in annotations:
            with open (ann, "rb") as f:
                data_item = json.load(f)
                if data_item['labels'].__contains__("a0_safe"): # Public
                    label = 0
                    self.negatives += 1
                else:
                    label = 1
                    self.positives += 1
                self.img_id_to_label[Path(ann).stem] = label

        print(f"Number of positives in VISPR: {self.positives}")
        print(f"Number of negatives in VISPR: {self.negatives}")
        print(f"Number of Images in VISPR: {len(self.images)}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert("RGB")
        file_name = img_path.stem
        label_int = self.img_id_to_label[file_name]  # 2017_1123215
        label = "private" if label_int else "public"
        # Apply transformations if any
        if self.transform:
            image = self.transform(image)
        return image, label, img_path
