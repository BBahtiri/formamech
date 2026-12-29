"""The real data of the end-to-end runs, fetched on demand into the gitignored cache.

No raw file is committed. Each file has a source, a licence and a SHA-256 in ``data.lock.json``,
and a download that does not match it is refused. Members of a large zip are read with range
requests, so only what a flow needs comes down.

    python -m scripts.e2e.data                 # everything
    python -m scripts.e2e.data cad_part        # what one flow needs
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import time
import urllib.request
import zipfile
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Final

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = REPO_ROOT / ".formamech-runs" / "datasets" / "e2e"
LOCK = Path(__file__).with_name("data.lock.json")
AGENT = "FormaMech-DatasetFetch/1.0"


@dataclass(frozen=True, slots=True)
class Source:
    licence: str
    cite: str


@dataclass(frozen=True, slots=True)
class File:
    path: str  # under CACHE
    source: str
    url: str
    member: str = ""  # of the zip at url


SOURCES: Final[dict[str, Source]] = {
    "so-arm100": Source(
        "Apache-2.0",
        "TheRobotStudio, SO-ARM100 (SO-101 robot arm), github.com/TheRobotStudio/SO-ARM100",
    ),
    "sage": Source(
        "Apache-2.0",
        "isaac-sim2real, SAGE, recorded SO-101 motions, github.com/isaac-sim2real/sage",
    ),
    "ur-description": Source(
        "BSD-3-Clause",
        "UR5 description of ROS-Industrial universal_robot, as shipped in example-robot-data",
    ),
    "ur5-logs": Source(
        "CC-BY-4.0",
        "Sanwal Ahmad Zafar and Wei Qin, UR5 cross-task recordings, zenodo.org/records/24983460",
    ),
    "g1-logs": Source(
        "CC-BY-4.0",
        "Qiayuan Liao, BeyondMimic dataset, Unitree G1 rosbags and model, zenodo.org/records/17529720",
    ),
    "al6061-sn": Source(
        "CC-BY-4.0",
        "Peng Liu and Jingli Zhou, fatigue tests of 6061-T6, zenodo.org/records/24818850",
    ),
    "notched": Source(
        "CC-BY-4.0",
        "M. Braun et al., notched specimens, Metals 12(4):615 (2022), zenodo.org/records/6020696",
    ),
    "lugs": Source(
        "CC-BY-4.0",
        "Goksel Saracoglu, lug and bush fatigue data, zenodo.org/records/24139404",
    ),
}

_SO = "https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/141aea7bcac2744d92998e30268c413202a56f96"
_SAGE = "https://raw.githubusercontent.com/isaac-sim2real/sage/5b31cfa35416d1300b5099557049bd8e9cb4507d"
_ZENODO = "https://zenodo.org/api/records"
_UR5_ZIP = f"{_ZENODO}/24983460/files/UR5_CrossTask_v1.zip/content"
_G1_ZIP = f"{_ZENODO}/17529720/files/Dataset_beyondmimic.zip/content"
_G1_BAG = (
    "Dataset_beyondmimic/rosbag_walk_and_run/walk_rosbag2_2025_10_23-18_21_05/"
    "rosbag2_2025_10_23-18_21_05_0.mcap"
)

SO101_MESHES: Final = (
    "base_motor_holder_so101_v1",
    "base_so101_v2",
    "motor_holder_so101_base_v1",
    "motor_holder_so101_wrist_v1",
    "moving_jaw_so101_v1",
    "rotation_pitch_so101_v1",
    "sts3215_03a_no_horn_v1",
    "sts3215_03a_v1",
    "under_arm_so101_v1",
    "upper_arm_so101_v1",
    "waveshare_mounting_plate_so101_v2",
    "wrist_roll_follower_so101_v1",
    "wrist_roll_pitch_so101_v2",
)
_UR_WHEEL = (
    "https://files.pythonhosted.org/packages/3a/24/eb3a4722a0d526c1d0a59357f7cc67dc56e55f73ddea"
    "7bfe9dca7be998f5/example_robot_data-6.0.0-0-py3-none-any.whl"
)
_UR_IN = "cmeel.prefix/share/example-robot-data/robots/ur_description"
_UR_LINKS: Final = (
    "base",
    "forearm",
    "shoulder",
    "upperarm",
    "wrist1",
    "wrist2",
    "wrist3",
)
_G1_MODEL = "Dataset_beyondmimic/ablation/robot_description/g1"
G1_MESHES: Final = (
    "head_link",
    "logo_link",
    "pelvis",
    "pelvis_contour_link",
    "torso_link_rev_1_0",
    "waist_roll_link_rev_1_0",
    "waist_support_link",
    "waist_yaw_link_rev_1_0",
    *(
        f"{side}_{part}"
        for side in ("left", "right")
        for part in (
            "ankle_pitch_link",
            "ankle_roll_link",
            "elbow_link",
            "hip_pitch_link",
            "hip_roll_link",
            "hip_yaw_link",
            "knee_link",
            "rubber_hand",
            "shoulder_pitch_link",
            "shoulder_roll_link",
            "shoulder_yaw_link",
            "wrist_pitch_link",
            "wrist_roll_link",
            "wrist_roll_rubber_hand",
            "wrist_yaw_link",
        )
    ),
)
SAGE_MOTIONS: Final = (
    "chirp_sweep",
    "circular_motion",
    "hold_under_gravity",
    "large_amplitude",
    "multisine",
    "pick_place",
    "random_waypoints",
    "reach_and_return",
)

FLOWS: Final[dict[str, tuple[File, ...]]] = {
    "cad_part": (
        File(
            "so101/WaveShare_Mounting_Plate_SO101.step",
            "so-arm100",
            f"{_SO}/STEP/SO101/WaveShare_Mounting_Plate_SO101.step",
        ),
    ),
    "stress": (
        File(
            "notched/notched_specimens.xlsx",
            "notched",
            f"{_ZENODO}/6020696/files/Data%20for%20Braun%20et%20al%20-%20Fatigue%20crack%20initiation"
            "%20and%20propagation%20relation%20at%20notched%20specimens%20with%20welded%20joints"
            "%20characteristics.xlsx/content",
        ),
    ),
    "fatigue": (
        File(
            "al6061/constant_amplitude_specimens.csv",
            "al6061-sn",
            f"{_ZENODO}/24818850/files/two-level-fatigue-exponent.zip/content",
            "two-level-fatigue-exponent/data/constant_amplitude_specimens.csv",
        ),
        File(
            "al6061/two_stage_specimens.csv",
            "al6061-sn",
            f"{_ZENODO}/24818850/files/two-level-fatigue-exponent.zip/content",
            "two-level-fatigue-exponent/data/two_stage_specimens.csv",
        ),
        File(
            "lugs/brown2012_lives.csv",
            "lugs",
            f"{_ZENODO}/24139404/files/lug-bush-fatigue-data-code-v1.0.zip/content",
            "paket/data/brown2012_lives.csv",
        ),
        File(
            "lugs/README.md",
            "lugs",
            f"{_ZENODO}/24139404/files/lug-bush-fatigue-data-code-v1.0.zip/content",
            "paket/README.md",
        ),
    ),
    "robot_arm": (
        File(
            "so101/WaveShare_Mounting_Plate_SO101.step",
            "so-arm100",
            f"{_SO}/STEP/SO101/WaveShare_Mounting_Plate_SO101.step",
        ),
        File(
            "so101/so101_new_calib.urdf",
            "so-arm100",
            f"{_SO}/Simulation/SO101/so101_new_calib.urdf",
        ),
        *(
            File(
                f"so101/assets/{m}.stl",
                "so-arm100",
                f"{_SO}/Simulation/SO101/assets/{m}.stl",
            )
            for m in SO101_MESHES
        ),
        *(
            File(
                f"sage/{motion}/{name}",
                "sage",
                f"{_SAGE}/output/real/so101/custom/{motion}/{name}",
            )
            for motion in SAGE_MOTIONS
            for name in ("state_motor.csv", "control.csv", "joint_list.txt")
        ),
        File(
            "ur5/t4_healthy.h5",
            "ur5-logs",
            _UR5_ZIP,
            "Lab_Data/T4_BinReorient/healthy/UR5_T4_healthy_session2_35cyc_125hz_20260510_181606.h5",
        ),
        File("ur5/README.md", "ur5-logs", _UR5_ZIP, "README.md"),
        File(
            "ur5/robot/urdf/ur5_robot.urdf",
            "ur-description",
            _UR_WHEEL,
            f"{_UR_IN}/urdf/ur5_robot.urdf",
        ),
        *(
            File(
                f"ur5/robot/robots/ur_description/meshes/ur5/{kind}/{link}.{end}",
                "ur-description",
                _UR_WHEEL,
                f"{_UR_IN}/meshes/ur5/{kind}/{link}.{end}",
            )
            for kind, end in (("collision", "stl"), ("visual", "dae"))
            for link in _UR_LINKS
        ),
    ),
    "walking_robot": (
        File(
            "so101/WaveShare_Mounting_Plate_SO101.step",
            "so-arm100",
            f"{_SO}/STEP/SO101/WaveShare_Mounting_Plate_SO101.step",
        ),
        File("g1/walk.mcap", "g1-logs", _G1_ZIP, _G1_BAG),
        File(
            "g1/robot/g1_29dof_rev_1_0.urdf",
            "g1-logs",
            _G1_ZIP,
            f"{_G1_MODEL}/g1_29dof_rev_1_0.urdf",
        ),
        *(
            File(
                f"g1/robot/meshes/{m}.STL",
                "g1-logs",
                _G1_ZIP,
                f"{_G1_MODEL}/meshes/{m}.STL",
            )
            for m in G1_MESHES
        ),
    ),
}


def lock() -> dict[str, str]:
    return json.loads(LOCK.read_text(encoding="utf-8")) if LOCK.is_file() else {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _open(url: str, start: int | None = None, end: int | None = None):
    headers = {"User-Agent": AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    return urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), timeout=120
    )


class _Ranged(io.RawIOBase):
    """A remote file that zipfile can seek in."""

    def __init__(self, url: str) -> None:
        self.url, self.at = url, 0
        with _open(url, 0, 0) as reply:
            self.size = int(reply.headers["Content-Range"].split("/")[1])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0 if whence == 0 else self.at if whence == 1 else self.size)
        return self.at

    def readinto(self, buffer) -> int:
        if self.at >= self.size:
            return 0
        end = min(self.at + len(buffer), self.size) - 1
        with _open(self.url, self.at, end) as reply:
            data = reply.read()
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


@cache
def _directory(url: str) -> dict[str, zipfile.ZipInfo]:
    """What a remote zip holds, read once per run however many members are taken from it."""
    with zipfile.ZipFile(io.BufferedReader(_Ranged(url), 1 << 20)) as archive:
        return {info.filename: info for info in archive.infolist()}


def _member(url: str, member: str, target: Path) -> None:
    """One member of a remote zip: its place from the directory, then one streamed request."""
    info = _directory(url)[member]
    with _open(url, info.header_offset, info.header_offset + 29) as reply:
        header = reply.read()
    name_length, extra_length = struct.unpack("<HH", header[26:30])
    start = info.header_offset + 30 + name_length + extra_length
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise RuntimeError(
            f"{member}: compression {info.compress_type} is not read here"
        )
    inflate = (
        zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    )
    crc = 0
    with (
        _open(url, start, start + info.compress_size - 1) as reply,
        target.open("wb") as out,
    ):
        while chunk := reply.read(1 << 20):
            data = inflate.decompress(chunk) if inflate else chunk
            crc = zlib.crc32(data, crc)
            out.write(data)
        if inflate:
            data = inflate.flush()
            crc = zlib.crc32(data, crc)
            out.write(data)
    if crc != info.CRC:
        raise RuntimeError(
            f"{member}: the CRC of the download does not match the archive"
        )


def fetch(
    file: File, *, pinned: dict[str, str], retries: int = 3, unpinned: bool = False
) -> Path:
    """The cached file, downloaded if need be. ``unpinned``: only to write its first pin."""
    target = CACHE / file.path
    expected = pinned.get(file.path)
    if expected is None and not unpinned:
        raise RuntimeError(f"{file.path}: not pinned in data.lock.json")
    if target.is_file():
        if expected and sha256_file(target) != expected:
            raise RuntimeError(
                f"{file.path}: the cached file does not match data.lock.json"
            )
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    for attempt in range(retries):
        try:
            if file.member:
                _member(file.url, file.member, partial)
            else:
                with _open(file.url) as reply, partial.open("wb") as out:
                    while chunk := reply.read(1 << 20):
                        out.write(chunk)
            break
        except (OSError, RuntimeError):
            partial.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))
    if expected and sha256_file(partial) != expected:
        partial.unlink()
        raise RuntimeError(f"{file.path}: the download does not match data.lock.json")
    partial.replace(target)
    return target


def paths(flow: str) -> dict[str, Path]:
    """The cached files of a flow by their path under the cache, fetched if need be."""
    pinned = lock()
    return {f.path: fetch(f, pinned=pinned) for f in FLOWS[flow]}


def present(flow: str) -> bool:
    return all((CACHE / f.path).is_file() for f in FLOWS[flow])


def pin(files: Iterable[File]) -> None:
    pinned = lock()
    for file in files:
        pinned[file.path] = sha256_file(CACHE / file.path)
    LOCK.write_text(
        json.dumps(dict(sorted(pinned.items())), indent=1) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flows", nargs="*", choices=[[], *FLOWS], default=[])
    parser.add_argument("--pin", action="store_true", help="write data.lock.json")
    args = parser.parse_args()
    pinned = lock()
    for flow in args.flows or FLOWS:
        for file in FLOWS[flow]:
            start = time.perf_counter()
            path = fetch(file, pinned=pinned, unpinned=args.pin)
            print(
                f"{flow:14s} {path.stat().st_size / 1e6:9.2f} MB {time.perf_counter() - start:6.1f} s"
                f"  {file.path}",
                flush=True,
            )
        if args.pin:
            pin(FLOWS[flow])


if __name__ == "__main__":
    main()
