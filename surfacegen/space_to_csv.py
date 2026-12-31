"""Convert a space-separated file to CSV.

Usage: python space_to_csv.py input.txt [output.csv]
"""
import argparse
import csv
import re
from pathlib import Path

# A field is either "text in double quotes" or a run of non-space characters
FIELD = re.compile(r'"([^"]*)"|(\S+)')


def split_line(line):
    return [m[1] if m[1] is not None else m[2] for m in FIELD.finditer(line)]


def convert(src, dst):
    """Write src to dst as CSV and return the number of rows written."""
    rows = 0
    expected = None
    with open(src, encoding="utf-8-sig") as fin, \
         open(dst, "w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        for number, line in enumerate(fin, 1):
            fields = split_line(line)
            if not fields:  # skip blank lines
                continue
            if expected is None:
                expected = len(fields)
            elif len(fields) != expected:
                print(f"Warning: line {number} has {len(fields)} fields, "
                      f"expected {expected}")
            writer.writerow(fields)
            rows += 1
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Convert a space-separated file to CSV.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, nargs="?",
                        help="default: input name with a .csv extension")
    args = parser.parse_args()

    output = args.output or args.input.with_suffix(".csv")
    if output.resolve() == args.input.resolve():
        parser.error("input and output are the same file")
    if not args.input.is_file():
        parser.error(f"file not found: {args.input}")

    rows = convert(args.input, output)
    print(f"Wrote {rows} rows to {output}")


if __name__ == "__main__":
    main()