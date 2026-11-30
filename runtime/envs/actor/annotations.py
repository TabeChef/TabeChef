"""Validated, simulator-independent contact annotation reader."""

import json
from pathlib import Path
import numpy as np


def load_contact(path, name, asset_id, source_sha256, side):
    document = annotation_document(path)
    legacy = document.get("version") == 1 and document.get("frame") == "lid_local"
    explicit = document.get("version") == 2 and document.get("frame") == "link_local"
    if not (legacy or explicit) or document.get("units") != "m":
        raise ValueError("Unsupported annotation schema/frame/units")
    if (
        document.get("asset_id") != asset_id
        or document.get("source_sha256") != source_sha256
    ):
        raise ValueError("Contact annotation belongs to a different asset/version")
    entries = document["contacts"]
    matches = [e for e in entries if e["name"] == name] if name else entries[:1]
    if len(matches) != 1:
        raise ValueError(f"Contact name missing or ambiguous: {name}")
    e = normalize_contact(matches[0], legacy)
    m = np.asarray(e["gel_pose_link"], dtype=float)
    if (
        m.shape != (4, 4)
        or not np.isfinite(m).all()
        or not np.allclose(m[3], [0, 0, 0, 1])
        or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(m[:3, :3]), 1, atol=1e-5)
    ):
        raise ValueError("Invalid contact rigid transform")
    if e["contact_side"] != side:
        raise ValueError("Annotation contact side differs from --contact-side")
    if not np.isclose(e["gripper_q_m"], 0.039, atol=1e-5):
        raise ValueError(
            "Current open-jaw CuRobo model requires annotated gripper q=0.039 m"
        )
    if not 0.005 <= float(e["precontact_distance_m"]) <= 0.1:
        raise ValueError("Invalid precontact clearance")
    return e, m


def normalize_contact(entry, legacy=False):
    """Return explicit link metadata without changing the caller's dictionary."""
    e = dict(entry)
    if legacy:
        e["link_name"] = "part_1"
        e["gel_pose_link"] = e["gel_pose_lid"]
    else:
        if e.get("link_name") not in ("part_0", "part_1"):
            raise ValueError("Unknown annotation link")
        path = e.get("link_path", "")
        if (
            not path
            or path.startswith("/")
            or ".." in path.split("/")
            or path.split("/")[-1] != e["link_name"]
        ):
            raise ValueError("Invalid asset-relative annotation link_path")
    return e


def require_lid_contact(task, entry):
    """The current rub/clamp controller operates on the lid, never the base."""
    expected = task.landmarks["parts"]["lid"]["path"].removeprefix("/World/")
    if entry["link_name"] != "part_1" or entry.get("link_path", expected) != expected:
        raise ValueError(
            "Lid-opening controller requires the asset's lid link (part_1)"
        )


def read_annotations(path, asset_id, source_sha256, *, asset_aliases=()):
    """Read link targets independently of robot-specific collision constraints."""
    document = annotation_document(path)
    legacy = document.get("version") == 1 and document.get("frame") == "lid_local"
    explicit = document.get("version") == 2 and document.get("frame") == "link_local"
    if not (legacy or explicit) or document.get("units") != "m":
        raise ValueError("Unsupported annotation schema/frame/units")
    if (
        document.get("asset_id") not in (asset_id, *asset_aliases)
        or document.get("source_sha256") != source_sha256
    ):
        raise ValueError("Contact annotation belongs to a different asset/version")
    entries = []
    names = set()
    for value in document["contacts"]:
        entry = normalize_contact(value, legacy)
        if entry["name"] in names:
            raise ValueError("Duplicate annotation name")
        names.add(entry["name"])
        m = np.asarray(entry["gel_pose_link"], dtype=float)
        if (
            m.shape != (4, 4)
            or not np.isfinite(m).all()
            or not np.allclose(m[3], [0, 0, 0, 1])
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(m[:3, :3]), 1, atol=1e-5)
        ):
            raise ValueError("Invalid contact rigid transform")
        entries.append(entry)
    return entries


def annotation_document(path):
    document = json.loads(Path(path).read_text())
    return document.get("annotations", document)


def write_annotation_document(path, document):
    """Preserve asset physics/geometry properties when saving embedded annotations."""
    import os
    import tempfile

    path = Path(path)
    previous = json.loads(path.read_text()) if path.exists() else {}
    if "usd_sha256" in previous:
        previous["annotations"] = document
        document = previous
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(document, stream, indent=2)
        stream.write("\n")
        temporary = stream.name
    os.replace(temporary, path)
