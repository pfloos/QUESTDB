import pandas as pd
import sys
from pathlib import Path
from quest_data import input_files, tabular_rows

def convert_json_to_parquet(directory_path):
    directory = Path(directory_path)
    if not directory.is_dir():
        print(f"Error: {directory_path} is not a valid directory.")
        return

    for json_file in input_files(directory, neutral_only=False):
        try:
            rows = tabular_rows(json_file)
            # A missing oscillator strength can be printed as "n.d." in the source.
            # Arrow keeps that column numeric by representing the missing value as null.
            for row in rows:
                for key, value in row.items():
                    if key.startswith(("f [", "%T1 [")) and isinstance(value, str) and value.strip().casefold() in {"n.d.", "n.d"}:
                        row[key] = None
            df = pd.DataFrame(rows)
            parquet_file = json_file.with_suffix(".parquet")
            df.to_parquet(parquet_file, engine="pyarrow")
            print(f"Converted: {json_file.name} -> {parquet_file.name}")
        except Exception as e:
            print(f"Failed to convert {json_file.name}: {e}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python json2parquet.py <directory_path>")
    else:
        convert_json_to_parquet(sys.argv[1])
