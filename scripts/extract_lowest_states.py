import json
import argparse
from quest_data import excitation_rows, input_files

def find_lowest_energy_state(data, target_spin, vr_filter):
    """Find the lowest TBE/AVTZ energy state matching the given spin and V/R filter."""
    vr_map = {
        "V": "V",
        "R": "R",
        "M": "M"
    }

    filtered = [
        entry for entry in data
        if entry.get("Spin") == target_spin
        and "TBE/AVTZ" in entry
        and (vr_filter is None or entry.get("V/R") == vr_map[vr_filter])
    ]

    if not filtered:
        return None

    return min(filtered, key=lambda x: x["TBE/AVTZ"])

def main():
    parser = argparse.ArgumentParser(description="Extract lowest-energy state per JSON file for a given spin and excitation type.")
    parser.add_argument("directory", help="Directory containing JSON files")
    parser.add_argument("--spin", type=int, required=True, help="Target spin (e.g., 1 for singlet, 2 for doublet, 3 for triplet, 4 for quartet)")
    parser.add_argument("--vr", choices=["V", "R", "M"], help="Filter by excitation type: valence (V), rydberg (R), or mixed (M)")
    parser.add_argument("-o", "--output", default="lowest_states.json", help="Output JSON filename")
    args = parser.parse_args()

    results = []

    for json_file in input_files(args.directory):
        data = excitation_rows(json_file)
        lowest_state = find_lowest_energy_state(data, args.spin, args.vr)
        if lowest_state:
            lowest_state["Source File"] = str(json_file)
            results.append(lowest_state)

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"✅ Extracted {len(results)} states. Saved to: {args.output}")

if __name__ == "__main__":
    main()
