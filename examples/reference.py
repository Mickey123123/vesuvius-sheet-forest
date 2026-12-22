"""Independent public geometry. Only evaluation code imports these surfaces."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .fetch import commit, read_url, sha

URLS = {
    "211": {
        "lines": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz/"
    },
    "306": {
        "w074": "https://raw.githubusercontent.com/SirProdigle/pherc0306b-first-letters/7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3/submission/mesh/PHerc0306B_20250521133212_w074own_touchup_V5Rc/"
    },
    "841": {
        "w00": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz/"
    },
    "1447": {
        "w058": "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/7e4d918712a8d8642a6fdeee45b80217c1e98317/w058/tifxyz/",
        "w060": "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/7e4d918712a8d8642a6fdeee45b80217c1e98317/w060/tifxyz/",
    },
}
PINS = {
    "lines": [
        "f0e5b5ddffa853112e730f43b02693cff69f7abbef12b16068786735fd774a6d",
        "258708247c94bec01c4563e66e14f9689421e6ce1ee51f6d50c566267a188d4e",
        "f8dc5b4c3a7e54bc27945d002bc3f7a617ee6be76ff960bde1653da2550b42ca",
    ],
    "w00": [
        "e9ecdbe1481d9d50303cefe51d83e65dfa129f32e9921a4d28adc5b689326b9e",
        "ba2567e70adfa7a12b72448aa3b39f176a4156896085b429938e491507eff97f",
        "14a84cadd3a2216b0a32b3d3cc3852877f17a73c3564041779b95d5496c50762",
    ],
    "w074": [
        "e6f14ec22d3c5cf2b37836cbb9141bae08c55b5bc1f89f4e07c202d424d64c29",
        "60d0807ee8574cdc39f9710b9866f1c3a3e6f611357cd611e17f8deb39fd1c42",
        "243d236048a9bb04293bae77473740d479824cc551ed67a355b21199f9bd0596",
    ],
    "w058": [
        "a1e898eb244421841fd9488d99eb184648935d4f2cf8cd77d55213141ef8afda",
        "78ab2493045ff28009251a20c973024e07b8e46cc82992e1bf89f2dd4f25b225",
        "ee0d5f4b834e7b67ad1cb471113a47dd8ce85c1ea2a251d3ec23ce5185033766",
    ],
    "w060": [
        "eb60515c235a9e4896cf9e18a1493ecc7b1f731f6c38335449383fa4103eb5b8",
        "6040ae248e76cc51b48ad2d8168091235fcd5c68ce692670c0d833663b089f38",
        "e726cb5cd606b96a44a731fcf334732e42aad19e0b5eb365ce9573cf1042e4c9",
    ],
}


def read_mesh(dest: Path, case: str, name: str, *, offline=False):
    folder = dest / name
    folder.mkdir(exist_ok=True, parents=True)
    arrays = []
    for axis, expected in zip("xyz", PINS[name]):
        f = folder / (axis + ".tif")
        if not f.exists() and not offline:
            body = read_url(URLS[case][name] + f.name)
            if sha(body) != expected:
                raise ValueError(f"{name}/{axis} does not match the listed release")
            commit(f, body)
        if sha(f.read_bytes()) != expected:
            raise ValueError(f"Local reference changed at {f}")
        with Image.open(f) as im:
            arrays.append(np.array(im, dtype=np.float32))
    return np.stack(arrays, axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    for case, refs in URLS.items():
        for key in refs:
            mesh = read_mesh(args.cache, case, key, offline=args.offline)
            print(case, key, mesh.shape, flush=True)


if __name__ == "__main__":
    main()
