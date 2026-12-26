"""python -m typoproof "some text"   (or pipe text in)"""
import argparse
import pathlib
import sys

from .filter import Filter


def main():
    ap = argparse.ArgumentParser(prog="typoproof", description="Check text for jailbreak or prompt-injection wording.")
    ap.add_argument("text", nargs="*", help="text to check; read from standard input if left out")
    ap.add_argument("--model", default="model.json.gz", help="file written by experiments/train.py")
    a = ap.parse_args()
    if not pathlib.Path(a.model).exists():
        sys.exit(f"No model at {a.model}. Run: python experiments/train.py")
    v = Filter.load(a.model).check(" ".join(a.text) or sys.stdin.read())
    print("FLAGGED" if v.flagged else "ok", f"(score {v.score:.2f}, threshold {v.threshold:.2f})")
    print("reads as:", v.repaired)
    return int(v.flagged)


if __name__ == "__main__":
    sys.exit(main())
