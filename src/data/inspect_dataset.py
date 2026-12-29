from pathlib import Path

# Dataset location
DATASET_PATH = Path("data/raw/metal_nut")

# Supported image formats
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

def count_images(folder):
  if not folder.exists():
    return 0

  return sum(
    1 for file in folder.rglob("*")
    if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
  )


def inspect_dataset():
  print("\nVISIONINSPECT AI - DATASET INSPECTION")
  print("=" * 45)

  sections = ["train", "test", "ground_truth"]

  for section in sections:
    section_path = DATASET_PATH / section

    print(f"\n{section.upper()}")

    if not section_path.exists():
      print("Folder not found!")
      continue

    for category_folder in sorted(section_path.iterdir()):
      if category_folder.is_dir():
        total = count_images(category_folder)
        print(f"{category_folder.name}: {total} images")


if __name__ == "__main__":
  inspect_dataset()