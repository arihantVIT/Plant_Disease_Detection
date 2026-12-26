
import cv2
import numpy as np
from pathlib import Path
import gc

def retinex_low_pass_output(img, clip_percent=1.0):

    s = img.astype(np.float32) / 255.0

    M = np.array([
        [-1, -1, -1],
        [-1,  8, -1],
        [-1, -1, -1]
    ], dtype=np.float32)

    h = cv2.filter2D(s, -1, M)

    eps = 1e-6

    s_safe = np.maximum(s, eps)
    h_safe = np.maximum(h, eps)

    d = np.log(s_safe) - np.log(h_safe)
    r = np.exp(d)

    low_val = np.percentile(r, clip_percent)
    high_val = np.percentile(r, 100 - clip_percent)

    r = np.clip(r, low_val, high_val)
    r = (r - low_val) / (high_val - low_val + eps)

    return (r * 255).astype(np.uint8)


def process_directory(input_dir, output_dir, clip_percent=1.0):

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    image_paths = [
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    ]

    total = len(image_paths)

    print(f"Total images found: {total}")

    if total == 0:
        print("No images found.")
        return

    successful = 0
    skipped = 0
    failed = 0

    for index, image_path in enumerate(image_paths, start=1):

        output_path = output_dir / image_path.name

        if output_path.exists():
            skipped += 1
            print(f"[{index}/{total}] Skipped: {image_path.name}")
            continue

        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        if img is None:
            failed += 1
            print(f"[{index}/{total}] Failed to read: {image_path.name}")
            continue

        try:
            processed = retinex_low_pass_output(
                img,
                clip_percent=clip_percent
            )

            if cv2.imwrite(str(output_path), processed):
                successful += 1
                print(f"[{index}/{total}] Processed: {image_path.name}")
            else:
                failed += 1
                print(f"[{index}/{total}] Failed to save: {image_path.name}")

        except Exception as e:
            failed += 1
            print(f"[{index}/{total}] Error: {image_path.name} | {e}")

        finally:
            del img

            if 'processed' in locals():
                del processed

            gc.collect()

    print("\n---------- Processing Summary ----------")
    print(f"Total images : {total}")
    print(f"Processed    : {successful}")
    print(f"Skipped      : {skipped}")
    print(f"Failed       : {failed}")
    print(f"Output       : {output_dir}")


if __name__ == "__main__":

    INPUT_DIR = "/home/arihant/Desktop/AI_ML/NLB_Disease_Detection/images_handheld"

    OUTPUT_DIR = "/home/arihant/Desktop/AI_ML/NLB_Disease_Detection/data/retinex"

    process_directory(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        clip_percent=1.0
    )
