from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from pathlib import Path
import csv
import requests
from io import BytesIO
from urllib.parse import urlparse
 
PRIVATE_CLASSES = ["private"]
 
class PrivAlert(Dataset):
    """
    PrivAlert dataset that loads images from URLs.
 
    Expected structure:
        root_dir/
        ├── Dataset_split/
        │   └── test_with_labels_2classes.csv   (Filename, privacy)
        └── ImFiles/
            └── test_urls.csv                    (urls)
    """
 
    def __init__(self, root_dir, transform=transforms.Resize(240), timeout=10):
        self.root_dir = Path(root_dir)
        self.label_file = self.root_dir / "Dataset_split" / "test_with_labels_2classes.csv"
        self.url_file = self.root_dir / "ImFiles" / "test_urls.csv"
        self.transform = transform
        self.timeout = timeout
 
        # Load id -> label mapping
        self.img_id_to_label = {}
        self.positives = 0
        self.negatives = 0
 
        with open(self.label_file, "r") as f:
            reader = csv.reader(f)
            header = next(reader, None)  # Skip header if exists
            for row in reader:
                if len(row) >= 2:
                    img_id = row[0].strip()
                    label = row[1].strip().lower()
                    self.img_id_to_label[img_id] = label
                    if label == "public":
                        self.negatives += 1
                    elif label == "private":
                        self.positives += 1

        # Load id -> url mapping
        self.img_id_to_url = {}

        with open(self.url_file, "r") as f:
            reader = csv.reader(f)
            header = next(reader, None)  # Skip header if exists

            for row in reader:
                if len(row) >= 1:
                    url = row[0].strip()
                    img_id = self._extract_id_from_url(url)
                    if img_id:
                        self.img_id_to_url[img_id] = url

        # Build list of valid samples (id, url, label)
        self.samples = []
        for img_id, label in self.img_id_to_label.items():
            if img_id in self.img_id_to_url:
                self.samples.append({
                    "id": img_id,
                    "url": self.img_id_to_url[img_id],
                    "label": label
                })

        print(f"PrivAlert Dataset:")
        print(f"  Labels loaded: {len(self.img_id_to_label)} (positives: {self.positives}, negatives: {self.negatives})")
        print(f"  URLs loaded: {len(self.img_id_to_url)}")
        print(f"  Valid samples: {len(self.samples)}")

    def _extract_id_from_url(self, url):
        """Extract image ID from flickr URL.
        Example: https://live.staticflickr.com/65535/49910698552_8554048443_c.jpg
        Returns: 49910698552
        """
        try:
            path = urlparse(url).path
            filename = Path(path).stem  # 49910698552_8554048443_c
            img_id = filename.split("_")[0]
            return img_id
        except Exception:
            return None

    def _load_image_from_url(self, url):
        """Load image from URL. Returns None if failed."""
        try:
            response = requests.get(url, timeout=self.timeout)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content)).convert("RGB")
            return image
        except Exception:
            return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_id = sample["id"]
        url = sample["url"]
        label = sample["label"]

        # Load image from URL (same as VISPR loads from file)
        image = self._load_image_from_url(url)
        if image is None:
            # Return None to signal skip (will be filtered by collate_fn)
            return None, None, None
        # Apply transform (same as VISPR - default Resize(240))
        if self.transform:
            image = self.transform(image)
        # Create pseudo path for compatibility
        img_path = Path(f"{img_id}.jpg")
        return image, label, img_path