# SPDX-License-Identifier: MIT

"""
Console script ``d4d-inspect``: print the metadata and statistics of a d4d or
anemoi-datasets Zarr store.

Usage: ``d4d-inspect path/to/store.zarr [--format {auto,d4d,anemoi}] [--scan-nans]``

Author: Jorge Baño-Medina
"""

import argparse

from deep4downscaling.utils.zarr import zarr_inspect


def main() -> None:
    """
    Entry point of ``d4d-inspect``.

    Parses the command-line arguments and prints the report returned by
    ``deep4downscaling.utils.zarr.zarr_inspect``.

    Returns
    -------
    None
    """
    args = _parse_args()
    print(zarr_inspect(args.zarr_path, fmt=args.fmt, scan_nans=args.scan_nans))


def _parse_args() -> argparse.Namespace:
    """
    Parse the command-line arguments of ``d4d-inspect``.

    Returns
    -------
    argparse.Namespace
        ``zarr_path`` (path of the store), ``fmt`` (``"auto"``, ``"d4d"`` or
        ``"anemoi"``) and ``scan_nans`` (bool).
    """
    parser = argparse.ArgumentParser(
        prog="d4d-inspect",
        description="Inspect a d4d or anemoi-datasets zarr store.",
    )
    parser.add_argument("zarr_path", help="Path to the zarr store.")
    parser.add_argument(
        "--format",
        "-f",
        choices=["auto", "d4d", "anemoi"],
        default="auto",
        dest="fmt",
        help="Force zarr format (default: auto-detect).",
    )
    parser.add_argument(
        "--scan-nans",
        action="store_true",
        help=(
            "Count the NaNs by reading the whole data array, instead of using the "
            "NaN inventory of the store (which anemoi-datasets stores do not have)."
        ),
    )
    return parser.parse_args()
