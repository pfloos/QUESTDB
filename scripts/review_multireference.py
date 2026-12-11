"""Regenerate/check the source-backed multireference state crosswalk."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "website"))
from molecular_data import molecular_documents
from mr_crosswalk import make_crosswalk, RELATIVE_LEDGER

def main():
    p=argparse.ArgumentParser(description=__doc__)
    opts=p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--write",action="store_true")
    opts.add_argument("--check",action="store_true")
    args=p.parse_args()
    report=make_crosswalk(ROOT,molecular_documents(ROOT))
    text=json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    path=ROOT/RELATIVE_LEDGER
    if args.write:path.write_text(text)
    elif path.read_text()!=text:raise ValueError("Multireference crosswalk stale; review source evidence and regenerate.")
    print(report["counts"])
if __name__=="__main__":main()
