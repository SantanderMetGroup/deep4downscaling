# SPDX-License-Identifier: MIT

"""
Console script ``d4d-inspect``: print the metadata and statistics of a d4d or
anemoi-datasets Zarr store.

Usage: ``d4d-inspect path/to/store.zarr [--format {auto,d4d,anemoi}]``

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
    print(zarr_inspect(args.zarr_path, fmt=args.fmt))


def _parse_args() -> argparse.Namespace:
    """
    Parse the command-line arguments of ``d4d-inspect``.

    Returns
    -------
    argparse.Namespace
        ``zarr_path`` (path of the store) and ``fmt`` (``"auto"``, ``"d4d"`` or
        ``"anemoi"``).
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
    return parser.parse_args()
