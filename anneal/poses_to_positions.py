#!/usr/bin/env python3
"""Extract pieces from a surfopt --poses CSV as patchPositions.csv files

Outputs, for the included patches of each piece (sorted by patch number):
    one line per patch: patchnumber,tx,ty,theta

Either a single piece is chosen by number (--N), or the largest L pieces, by
number of patches, are written largest first (--largest). With --largest the
output name is a prefix: _0, _1, ... is inserted before the extension.

Usage:
    python3 poses_to_positions.py poses.csv --N 0              # piece 0 -> patchPositions.csv
    python3 poses_to_positions.py poses.csv --N 3 -o piece3.csv
    python3 poses_to_positions.py poses.csv --largest 3        # -> patchPositions_0.csv (largest),
                                                               #    patchPositions_1.csv, patchPositions_2.csv
"""
import argparse
import csv
import os
import sys
from collections import defaultdict


def positive_int(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def read_pieces(path):
    """Return {piece number: [(patch, x, y, angle), ...]}, sorted by patch."""
    pieces = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter=","):
            pieces[int(r["piece"])].append((int(r["patch"]), r["x"], r["y"], r["angle"]))
    for rows in pieces.values():
        rows.sort()
    return pieces


def write_piece(piece, rows, output):
    with open(output, "w") as f:
        for patch, tx, ty, theta in rows:
            f.write(f"{patch},{tx},{ty},{theta}\n")
    print(f"wrote {len(rows)} patches of piece {piece} to {output}")


def main():
    ap = argparse.ArgumentParser(description="Write patch positions of surfopt pieces.")
    ap.add_argument("poses", help="CSV written by surfopt --poses")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--N", type=int, metavar="PIECE",
                       help="output this piece number (0 = the piece containing patch 0)")
    which.add_argument("--largest", type=positive_int, metavar="L",
                       help="output the L pieces with the most patches, largest first")
    ap.add_argument("-o", "--output", default="patchPositions.csv",
                    help="positions file; with --largest, _0, _1, ... is added before "
                         "the extension (default: patchPositions.csv)")
    args = ap.parse_args()

    pieces = read_pieces(args.poses)

    if args.N is not None:
        if args.N not in pieces:
            sys.exit(f"no included patches found in piece {args.N}")
        write_piece(args.N, pieces[args.N], args.output)
        return

    # A negative piece number is not a real piece, so never rank it.
    # Equal-sized pieces are ordered by piece number.
    ranked = sorted((p for p in pieces if p >= 0), key=lambda p: (-len(pieces[p]), p))
    if not ranked:
        sys.exit("no included patches found")
    if len(ranked) < args.largest:
        print(f"warning: only {len(ranked)} pieces found, {args.largest} requested",
              file=sys.stderr)

    root, ext = os.path.splitext(args.output)
    for i, piece in enumerate(ranked[:args.largest]):
        write_piece(piece, pieces[piece], f"{root}_{i}{ext}")


if __name__ == "__main__":
    main()
