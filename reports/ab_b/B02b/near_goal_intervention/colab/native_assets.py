"""Assemble exact B inputs on a Colab VM with bounded private object reads."""
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
import time
from urllib.parse import urlsplit
from zipfile import ZipFile

import requests


def file_proof(path):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return dict(bytes=path.stat().st_size, sha256=digest)


def download(http, url, path, cap, deadline, *, params=None, headers=None):
    size, digest = 0, sha256()
    with http.get(url, params=params, headers=headers, stream=True, timeout=(12, 25), allow_redirects=False) as response:
        if response.status_code != 200:
            raise ValueError(f"Read failed HTTP {response.status_code} for {path.name}")
        declared = response.headers.get("Content-Length")
        if declared is not None and not 0 < int(declared) <= cap:
            raise ValueError("Remote length is outside the frozen bound")
        with path.open("xb") as stream:
            for data in response.iter_content(4 * 1024**2):
                size += len(data)
                if size > cap or time.time() >= deadline:
                    raise TimeoutError("Bounded source download exceeded size or time")
                digest.update(data)
                stream.write(data)
    if not size or declared is not None and size != int(declared):
        raise ValueError("Incomplete source download")
    return dict(bytes=size, sha256=digest.hexdigest())


def unpack(path, folder, max_bytes, max_members, deadline):
    with ZipFile(path) as archive:
        rows = [row for row in archive.infolist() if not row.is_dir()]
        names = {row.filename for row in rows}
        if not 0 < len(rows) == len(names) <= max_members or sum(row.file_size for row in rows) > max_bytes:
            raise ValueError("Input ZIP inventory outside its frozen bound")
        folder.mkdir()
        for row in rows:
            name = PurePosixPath(row.filename)
            if name.is_absolute() or not name.parts or ".." in name.parts or "\\" in row.filename:
                raise ValueError("Unexpected source archive path")
            dest = folder.joinpath(*name.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(row) as source, dest.open("xb") as target:
                while chunk := source.read(4 * 1024**2):
                    if time.time() >= deadline:
                        raise TimeoutError("Input ZIP extraction exceeded the deadline")
                    target.write(chunk)
    return len(rows)


def prepare_inputs(config, private, sandbox, deadline):
    dataset_dir, input_dir = sandbox / "downloads", sandbox / "input"
    dataset_dir.mkdir()
    input_dir.mkdir()
    witness = []
    with requests.Session() as http:
        for group in config["datasets"]:
            url = private["dataset_sources"][group["label"]]
            parsed = urlsplit(url)
            if ((parsed.scheme, parsed.hostname) != ("https", "storage.googleapis.com")
                    or parsed.port not in (None, 443) or parsed.username is not None or parsed.password is not None):
                raise ValueError("Unexpected scoped source URL")
            temp = dataset_dir / (group["label"] + ".zip")
            proof = download(http, url, temp, group["zip_cap"], deadline)
            folder = input_dir / group["label"]
            count = unpack(temp, folder, group["member_byte_cap"], group["member_cap"], deadline)
            if count != group["member_count"]:
                raise ValueError(f"Unexpected original member count in {group['label']}")
            witness.append(dict(label=group["label"], version=group["ref"], zip=proof, unpacked_members=count))
            temp.unlink()
        for archive in config["archives"]:
            folder = input_dir / archive["role"]
            folder.mkdir()
            path = folder / "AB_B_B02A_NATIVE.tar"
            url = f"https://www.googleapis.com/drive/v3/files/{archive['file_id']}"
            proof = download(http, url, path, archive["bytes"], deadline, params={"alt": "media"},
                             headers={"Authorization": "Bearer " + private["drive_access"]})
            if proof != {key: archive[key] for key in proof}:
                raise ValueError(f"Exact accepted archive differs: {archive['role']}")
            witness.append(dict(role=archive["role"], **proof))
    training = input_dir / "training"
    manifest = training / "manifest.json"
    if file_proof(manifest)["sha256"] != config["training_manifest_sha256"]:
        raise ValueError("Original Python environment manifest differs")
    for row in json.loads(manifest.read_bytes())["assets"]:
        name = PurePosixPath(row["relative_path"])
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("Unexpected environment manifest path")
        if time.time() >= deadline:
            raise TimeoutError("Deadline while verifying original environment bytes")
        if file_proof(training.joinpath(*name.parts)) != dict(bytes=row["size_bytes"], sha256=row["sha256"]):
            raise ValueError("Training wheel or lock differs from the original environment")
    return input_dir, witness
