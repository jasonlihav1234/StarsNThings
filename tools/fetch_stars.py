#!/usr/bin/env python3
"""Download the Yale Bright Star Catalogue and convert it to data/stars.csv.

Source: Hoffleit & Warren, 5th revised edition, as hosted by the Harvard
Telescope Data Center (same layout as VizieR catalogue V/50).
"""
import gzip
import pathlib
import urllib.request

URL = "http://tdc-www.harvard.edu/catalogs/bsc5.dat.gz"
OUTPUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "stars.csv"


def parse(line):
    """Return (ra_deg, dec_deg, vmag, bv), or None for entries without a position.

    The file is fixed width; the slices follow the byte table in the catalogue ReadMe.
    """
    if not line[75:90].strip() or not line[102:107].strip():
        return None

    ra = (int(line[75:77]) + int(line[77:79]) / 60 + float(line[79:83]) / 3600) * 15
    dec = int(line[84:86]) + int(line[86:88]) / 60 + int(line[88:90]) / 3600
    if line[83] == "-":
        dec = -dec

    vmag = float(line[102:107])
    bv = float(line[109:114]) if line[109:114].strip() else 0.0
    return ra, dec, vmag, bv


def main():
    with urllib.request.urlopen(URL, timeout=60) as response:
        text = gzip.decompress(response.read()).decode("ascii", errors="replace")

    stars = [star for star in map(parse, text.splitlines()) if star]

    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w") as out:
        out.write("ra_deg,dec_deg,vmag,bv\n")
        for ra, dec, vmag, bv in stars:
            out.write(f"{ra:.5f},{dec:.5f},{vmag:.2f},{bv:.2f}\n")

    print(f"wrote {len(stars)} stars to {OUTPUT}")


if __name__ == "__main__":
    main()
