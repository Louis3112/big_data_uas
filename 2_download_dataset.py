import os
import requests
from tqdm import tqdm

DATASET_DIR = "dataset_open_images"

URLS = {
    "oidv6-train-annotations-bbox.csv": (
	"https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
    ),
    "class-descriptions-boxable.csv": (
        "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv"
    ),
}

def download_file(url: str, output_path: str) -> None:
    if os.path.exists(output_path):
        local_size = os.path.getsize(output_path)
        if local_size > 0:
            print(f"[SKIP] File '{os.path.basename(output_path)}' has existed ({local_size / (1024 * 1024):.2f} MB)")
            return

    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    block_size = 1024 * 1024  # 1 MB chunk

    filename = os.path.basename(output_path)
    with open(output_path, "wb") as f, tqdm(
        desc=filename,
        total=total_size,
        unit="iB",
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for chunk in response.iter_content(chunk_size=block_size):
            if chunk:
                f.write(chunk)
                progress_bar.update(len(chunk))

    print(f"[OK] '{filename}' has been downloaded")

def main():
    os.makedirs(DATASET_DIR, exist_ok=True)
    print(f"Saving files to folder: ./{DATASET_DIR}/\n" + "-" * 50)

    for filename, url in URLS.items():
        destination = os.path.join(DATASET_DIR, filename)
        download_file(url, destination)

    print("-" * 50)
    print("All required datasets has been successfuly downloaded")

if __name__ == "__main__":
    main()

