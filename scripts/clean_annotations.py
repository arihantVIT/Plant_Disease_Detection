#neccessary imports
import argparse
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()

parser.add_argument("--input", required=True, help="Path to raw annotations CSV")
parser.add_argument("--output", required=True, help="Path to write cleaned CSV")
args=parser.parse_args()

#getting paths
path_to_csv = str(args.input)
output_path = str(args.output)

df = pd.read_csv(path_to_csv)

df.drop(columns=[
 'user',
 'day',
 'month',
 'year',
 'hour',
 'minute'], inplace=True)

df[["x1", "x2"]] = np.sort(df[["x1", "x2"]].to_numpy(), axis=1)
df[["y1", "y2"]] = np.sort(df[["y1", "y2"]].to_numpy(), axis=1)


# 1. Identify negative samples FIRST
negative_mask = (
    (df["x1"] == 0) &
    (df["y1"] == 0) &
    (df["x2"] == 0) &
    (df["y2"] == 0)
)

negative_samples = df[negative_mask].copy()

# 2. Extract positive annotations
positive_annotations = df[~negative_mask].copy()

# 3. Validate positive bounding boxes
valid = (
    (positive_annotations["x2"] > positive_annotations["x1"]) &
    (positive_annotations["y2"] > positive_annotations["y1"])
)

positive_annotations = positive_annotations[valid]




# 4. Report what was removed
n_invalid = (~valid).sum()
print(f"Negative samples (no lesions): {len(negative_samples)}")
print(f"Positive annotations kept:     {len(positive_annotations)}")
print(f"Invalid boxes dropped:         {n_invalid}")

# 5. Remove exact duplicate rows
positive_annotations = positive_annotations.drop_duplicates()
negative_samples = negative_samples.drop_duplicates()

# 6. Recombine and save
cleaned = pd.concat([positive_annotations, negative_samples], ignore_index=True)
cleaned.to_csv(output_path, index=False)

print(f"Images in cleaned file: {cleaned['image'].nunique()}")
print(f"Saved to {output_path}")