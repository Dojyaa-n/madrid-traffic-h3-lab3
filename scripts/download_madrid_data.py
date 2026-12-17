"""Скачать публичные архивы и справочники датчиков за апрель-июнь 2024 года."""

import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen

from project_paths import RAW_DIR


PORTAL = "https://datos.madrid.es/dataset"
MEASUREMENTS = "208627-0-transporte-ptomedida-historico"
LOCATIONS = "202468-0-intensidad-trafico"
SOURCES = {
    "2024-04": (
        54, "edcd9ad02936b7455b0b11f2446158f8f71a04d366d99012939042f9340f916e",
        211, "65920cf1476a606863d01ab5e53b4e137044d407f36feb15f946b9700cd478fd",
    ),
    "2024-05": (
        49, "8d78d86703fdb6d626304e0e00e7f721581950a1caa48657d8ed0467f616749c",
        124, "ca62dbe9db561fd83eccf9ba2e0e7f8545f87153b174959821716884b9f4bd5e",
    ),
    "2024-06": (
        43, "42b947cd078151ec22b77d4c21e9266876dc6e713483780decf858c030efeba7",
        109, "ca62dbe9db561fd83eccf9ba2e0e7f8545f87153b174959821716884b9f4bd5e",
    ),
}


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def get_file(url, destination, expected):
    if destination.exists():
        if checksum(destination) != expected:
            raise ValueError(f"{destination.name}: контрольная сумма отличается от снимка проекта.")
        print(f"{destination.name} проверен", flush=True)
        return

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="madrid-download-") as workdir:
        temporary = Path(workdir) / destination.name
        request = Request(url, headers={"User-Agent": "Madrid H3 Laboratory Reproduction"})
        with urlopen(request, timeout=90) as response, temporary.open("wb") as file:
            shutil.copyfileobj(response, file, length=1024 * 1024)
        if checksum(temporary) != expected:
            raise ValueError(f"{destination.name}: контрольная сумма отличается от снимка проекта.")
        temporary.replace(destination)
        print(f"{destination.name} скачан и проверен", flush=True)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for month, (archive_id, archive_sha, sensors_id, sensors_sha) in SOURCES.items():
        archive = f"208627-{archive_id}-transporte-ptomedida-historico"
        sensors = f"202468-{sensors_id}-intensidad-trafico"
        get_file(
            f"{PORTAL}/{MEASUREMENTS}/resource/{archive}-zip/download/{archive}.zip",
            RAW_DIR / f"madrid_traffic_measurements_{month}.zip",
            archive_sha,
        )
        get_file(
            f"{PORTAL}/{LOCATIONS}/resource/{sensors}-csv/download/{sensors}.csv",
            RAW_DIR / f"madrid_traffic_sensor_locations_{month}.csv",
            sensors_sha,
        )


if __name__ == "__main__":
    main()
