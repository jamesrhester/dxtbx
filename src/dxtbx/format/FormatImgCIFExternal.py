"""
dxtbx Format for imgCIF files whose image frames live in external local files.

The imgCIF describes the whole sweep: the beam, detector, goniometer and
per-frame scan metadata use the same data names as a FullCBF header, so the
models are built by the FormatCBFFull machinery. The pixels are not in the
imgCIF but in the files named by ``array_data_external_data``, which must be
CBF, HDF5 or TIFF and must be local. Remote URIs and archives are handled
beforehand by ``dials.imgcif_localise``, which rewrites the imgCIF so that
every entry points at a plain local file.

Design
------
* Inherit the geometry (_beam, _detector, _goniometer) from FormatCBFFull.
  These describe the sweep as a whole and need no per-frame handling.
* Build the scan ourselves from the frame tables: FormatCBFFull._scan makes a
  one-image scan from the first frame only.
* Read pixels through a small reader table keyed on the imgCIF ``format``
  item, rather than by sniffing with the Format Registry, so that behaviour
  does not depend on which other Formats are installed.
* Never touch the network and never open archives.
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from iotbx import cif
from scitbx.array_family import flex

from dxtbx import IncorrectFormatError
from dxtbx.format.Format import Format
from dxtbx.format.FormatCBF import FormatCBF
from dxtbx.format.FormatCBFFull import FormatCBFFull
from dxtbx.format.FormatMultiImage import FormatMultiImage

EXT_CATEGORY = "array_data_external_data"

# ASSUMPTION (verify against the imgCIF dictionary and real files): the value
# of array_data_external_data.frame that selects a frame inside a multi-frame
# external file (HDF5 dataset, multi-page TIFF) counts from this number.
EXTERNAL_FRAME_BASE = 1

_FORMAT_ALIASES = {
    "CBF": "CBF",
    "HDF5": "HDF5",
    "H5": "HDF5",
    "TIFF": "TIFF",
    "TIF": "TIFF",
}
_NULLS = {"?", "."}

# As in dxtbx.model.detector: scale applied to the overload in the trusted range.
_OVERLOAD_SCALE = float(os.getenv("DXTBX_OVERLOAD_SCALE", "1"))


# --------------------------------------------------------------------------
# Reading the imgCIF tables (pure Python + iotbx.cif, no pycbf)
# --------------------------------------------------------------------------
def _clean(value):
    if value is None:
        return None
    value = str(value).strip()
    return None if value in _NULLS or value == "" else value


def _float(value, default=None):
    value = _clean(value)
    return default if value is None else float(value)


def find_loop(block, category: str):
    """The loop holding a category, or None. block.get_loop() cannot be used:
    iotbx names a loop after the longest prefix shared by its columns, so a
    category whose columns all start alike (frame_id, frame_number) is not
    found under the category name."""
    prefix = f"_{category}.".lower()
    for loop in block.loops.values():
        if all(k.lower().startswith(prefix) for k in loop.keys()):
            return loop
    return None


def category_rows(block, category: str) -> list[dict]:
    """All rows of a category as dicts keyed by item name (lower case, without
    the category prefix). Handles looped and single-row categories; an absent
    category gives an empty list."""
    prefix = f"_{category}.".lower()
    loop = find_loop(block, category)
    if loop is not None:
        keys = list(loop.keys())
        return [
            {k.lower()[len(prefix) :]: _clean(loop[k][i]) for k in keys}
            for i in range(loop.n_rows())
        ]
    looped = {k for other in block.loops.values() for k in other.keys()}
    keys = [k for k in block.keys() if k.lower().startswith(prefix) and k not in looped]
    if keys:
        return [{k.lower()[len(prefix) :]: _clean(block[k]) for k in keys}]
    return []


def resolve_external_uri(uri: str, base_dir: Path) -> Path:
    """Local path for an external-data URI: a file: URI, or a (possibly
    percent-encoded, possibly relative) path reference resolved against the
    directory of the imgCIF."""
    parsed = urllib.parse.urlparse(uri)
    scheme = parsed.scheme.lower()
    if scheme in ("http", "https", "ftp"):
        raise ValueError(
            f"{uri} is a remote resource. Run dials.imgcif_localise on the "
            "imgCIF first and import the rewritten file."
        )
    if scheme == "file":
        if parsed.netloc not in ("", "localhost"):
            raise ValueError(f"file: URI with a remote host is not supported: {uri}")
        return Path(urllib.request.url2pathname(parsed.path))
    if len(scheme) == 1:  # Windows drive letter
        return Path(uri)
    if scheme:
        raise ValueError(f"Unsupported URI scheme {scheme!r} in {uri}")
    path = Path(urllib.parse.unquote(parsed.path))
    return path if path.is_absolute() else base_dir / path


@dataclasses.dataclass(frozen=True)
class ExternalFrame:
    path: Path
    fmt: str  # "CBF", "HDF5" or "TIFF"
    dataset: str | None  # HDF5 dataset path (external_data.path)
    frame: int | None  # index inside the external file, as written in the imgCIF


@dataclasses.dataclass(frozen=True)
class ScanParameters:
    image_range: tuple[int, int]
    oscillation: tuple[float, float]
    exposure_times: list[float]
    epochs: dict[int, float]


@dataclasses.dataclass(frozen=True)
class GoniometerAxes:
    """Goniometer axes in the order the multi-axis goniometer model wants them:
    from the axis nearest the crystal to the axis nearest the goniometer base."""

    names: list[str]
    vectors: list[tuple[float, float, float]]
    angles: list[float]  # degrees, at the start of the sweep
    scan_axis: int  # index into the lists above


@dataclasses.dataclass(frozen=True)
class DetectorGeometry:
    """Parameters of a single-panel detector model (lengths in mm)."""

    origin: tuple[float, float, float]  # position of pixel (0, 0), as in cbflib
    fast: tuple[float, float, float]  # unit vectors
    slow: tuple[float, float, float]
    pixel_size: tuple[float, float]  # (fast, slow)
    image_size: tuple[int, int]  # (fast, slow), pixels
    trusted_range: tuple[float, float]
    gain: float


def _rotation_matrix(vector, degrees: float) -> np.ndarray:
    """Right-handed rotation about a unit vector, built from a quaternion
    exactly as cbflib's cbf_calculate_position does."""
    half = degrees * (math.pi / 360.0)
    s, w = math.sin(half), math.cos(half)
    x, y, z = vector[0] * s, vector[1] * s, vector[2] * s
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _chain_position(axes: dict, leaf: str, settings: dict) -> np.ndarray:
    """Lab-frame position of the origin of the leaf axis' frame: cbflib's
    cbf_calculate_position for the point (0, 0, 0). Walk from the leaf axis back
    to the root through depends_on; each axis applies its rotation or
    translation to everything accumulated so far, and then adds its offset."""
    matrix = np.hstack([np.eye(3), np.zeros((3, 1))])
    name = leaf
    for _ in range(len(axes) + 1):
        axis = axes[name]
        if axis["type"] == "translation":
            matrix[:, 3] += settings[name] * axis["vector"]
        else:  # rotation, or a general axis (setting 0, so no rotation)
            matrix = _rotation_matrix(axis["vector"], settings[name]) @ matrix
        matrix[:, 3] += axis["offset"]
        name = axis["depends_on"]
        if name is None:
            return matrix[:, 3].copy()
    raise ValueError("Detector axes depend on each other in a loop")


def _unit(vector: np.ndarray) -> tuple[float, float, float]:
    length = float(np.linalg.norm(vector))
    if length <= 0.0:
        raise ValueError("Degenerate detector axis (zero length)")
    return tuple(float(v) for v in vector / length)


@dataclasses.dataclass(frozen=True)
class BeamParameters:
    sample_to_source: tuple[float, float, float]
    wavelength: float  # Angstrom
    polarization_fraction: float  # diffrn_radiation.polarizn_source_ratio
    polarization_angle: float  # degrees, diffrn_radiation.polarizn_source_norm


class ImgCIFTables:
    """The imgCIF categories this Format needs, read once with iotbx.cif."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path).resolve()
        model = cif.reader(file_path=str(self.path)).model()
        blocks = [b for b in model.values() if category_rows(b, EXT_CATEGORY)]
        if len(blocks) != 1:
            raise ValueError(
                f"{path}: expected exactly one data block with "
                f"{EXT_CATEGORY}, found {len(blocks)}"
            )
        self.block = blocks[0]

    def rows(self, category: str) -> list[dict]:
        return category_rows(self.block, category)

    # -- frames -------------------------------------------------------------
    def scan_frames(self) -> list[dict]:
        rows = self.rows("diffrn_scan_frame")
        if not rows:
            raise ValueError("imgCIF has no diffrn_scan_frame category")
        return sorted(rows, key=lambda r: int(r["frame_number"]))

    def external_frames(self) -> list[ExternalFrame]:
        """One ExternalFrame per scan frame, in frame_number order.

        ASSUMPTION (verify against real files): frames are linked to external
        data as diffrn_scan_frame.frame_id -> diffrn_data_frame (array_id,
        binary_id) -> array_data (external_data_id) ->
        array_data_external_data.id.
        """
        # diffrn_data_frame is keyed by "id" in the dictionary; accept the
        # frame_id spelling too.
        data_frames = {
            (r.get("id") or r.get("frame_id")): r
            for r in self.rows("diffrn_data_frame")
        }
        array_data = {
            (r["array_id"], r["binary_id"]): r for r in self.rows("array_data")
        }
        external = {r["id"]: r for r in self.rows(EXT_CATEGORY)}
        elements = set()
        frames = []
        for scan_frame in self.scan_frames():
            frame_id = scan_frame["frame_id"]
            try:
                data_frame = data_frames[frame_id]
                elements.add(data_frame.get("detector_element_id"))
                ad = array_data[(data_frame["array_id"], data_frame["binary_id"])]
                ext = external[ad["external_data_id"]]
            except KeyError as exc:
                raise ValueError(
                    f"Cannot link frame {frame_id!r} to external data "
                    f"(missing {exc}); see ImgCIFTables.external_frames"
                ) from exc
            if ext.get("archive_format") or ext.get("archive_path"):
                raise ValueError(
                    "imgCIF refers to an archive; run dials.imgcif_localise first"
                )
            fmt = _FORMAT_ALIASES.get((ext.get("format") or "").upper())
            if fmt is None:
                raise ValueError(
                    f"Unsupported external data format {ext.get('format')!r}; "
                    "supported: CBF, HDF5, TIFF"
                )
            frame = ext.get("frame")
            frames.append(
                ExternalFrame(
                    path=resolve_external_uri(ext["uri"], self.path.parent),
                    fmt=fmt,
                    dataset=ext.get("path"),
                    frame=None if frame is None else int(frame),
                )
            )
        if len(elements) > 1:
            raise ValueError("Multi-panel (several detector elements) not supported")
        return frames

    # -- goniometer ---------------------------------------------------------
    def rotating_goniometer_axes(self) -> list[dict]:
        """diffrn_scan_axis rows for goniometer axes with a non-zero
        angle_increment (normally exactly one: the scan axis)."""
        gonio = {
            r["id"] for r in self.rows("axis") if r.get("equipment") == "goniometer"
        }
        return [
            r
            for r in self.rows("diffrn_scan_axis")
            if r["axis_id"] in gonio and _float(r.get("angle_increment"), 0.0) != 0
        ]

    def goniometer_axes(self) -> GoniometerAxes:
        """The goniometer as a chain of axes, built from the axis,
        diffrn_scan_axis and diffrn_scan_frame_axis categories.

        Replaces GoniometerFactory.imgCIF_H, which needs one diffrn_scan_axis
        row per goniometer axis and axes listed root-first. Here an axis with
        no recorded setting starts at 0, and the order comes from depends_on,
        whatever order the axis rows are in.
        """
        rows = [r for r in self.rows("axis") if r.get("equipment") == "goniometer"]
        if not rows:
            raise ValueError("imgCIF defines no goniometer axes")
        by_id = {r["id"]: r for r in rows}

        def parent(row):  # depends_on a non-goniometer axis (or '.') -> a root
            return row.get("depends_on") if row.get("depends_on") in by_id else None

        roots = [r["id"] for r in rows if parent(r) is None]
        if len(roots) != 1:
            raise ValueError(f"Goniometer axes must form one chain; roots: {roots}")
        children: dict[str, list[str]] = {}
        for r in rows:
            if parent(r) is not None:
                children.setdefault(parent(r), []).append(r["id"])
        chain = [roots[0]]  # goniometer base first
        while chain[-1] in children:
            kids = children[chain[-1]]
            if len(kids) != 1:
                raise ValueError(
                    f"Goniometer axis {chain[-1]!r} has several dependents"
                )
            chain.append(kids[0])
        if len(chain) != len(rows):
            raise ValueError("Goniometer axes do not form a single chain")
        chain.reverse()  # crystal first, as the multi-axis model wants

        # Start angle: diffrn_scan_axis, else the first frame's setting, else 0.
        start = {
            r["axis_id"]: _float(r.get("angle_start"))
            for r in self.rows("diffrn_scan_axis")
            if r["axis_id"] in by_id
        }
        first = self.scan_frames()[0]["frame_id"]
        for r in self.rows("diffrn_scan_frame_axis"):
            if r["frame_id"] == first and r["axis_id"] in by_id:
                if start.get(r["axis_id"]) is None:
                    start[r["axis_id"]] = _float(r.get("angle"))

        rotating = self.rotating_goniometer_axes()
        if len(rotating) > 1:
            raise ValueError("More than one scan axis is defined: not supported")
        # With no scan (a still) the scan axis is arbitrary: take the base axis.
        scan_axis = chain.index(rotating[0]["axis_id"]) if rotating else len(chain) - 1

        return GoniometerAxes(
            names=chain,
            vectors=[
                tuple(float(by_id[a][f"vector[{i}]"]) for i in (1, 2, 3)) for a in chain
            ],
            angles=[start.get(a) or 0.0 for a in chain],
            scan_axis=scan_axis,
        )

    # -- beam ---------------------------------------------------------------
    def beam_parameters(self) -> BeamParameters:
        """The beam, read from the imgCIF tables as BeamFactory.imgCIF_H reads
        it through pycbf (cbf_get_wavelength and cbf_get_polarization).

        Differences from cbflib, which needs ``_diffrn.id`` and a
        ``_diffrn_radiation.wavelength_id`` that points into
        diffrn_radiation_wavelength: here, a single diffrn_radiation_wavelength
        row is enough, and its value may be called ``wavelength`` (imgCIF) or
        ``value`` (CIF core). As in BeamFactory.imgCIF_H, the direction
        defaults to (0, 0, 1) when there is no complete ``source`` axis, and the
        polarization to (0.999, 0.0) when either item is missing.
        """
        radiation = self._radiation_row()

        direction = (0.0, 0.0, 1.0)
        for r in self.rows("axis"):
            if r.get("equipment") == "source":  # exact match, as cbflib
                vector = [_float(r.get(f"vector[{i}]")) for i in (1, 2, 3)]
                if None not in vector:
                    direction = tuple(vector)
                break  # as cbflib: the first source axis decides

        wavelength_id = radiation.get("wavelength_id") if radiation else None
        candidates = self.rows("diffrn_radiation_wavelength")
        if wavelength_id is not None:
            candidates = [r for r in candidates if r.get("id") == wavelength_id]
        if len(candidates) != 1:
            raise ValueError(
                f"Cannot choose a wavelength: {len(candidates)} matching rows in "
                "diffrn_radiation_wavelength (one is needed; "
                "diffrn_radiation.wavelength_id can select it)"
            )
        wavelength = _float(
            candidates[0].get("wavelength") or candidates[0].get("value")
        )
        if wavelength is None or wavelength <= 0.0:
            raise ValueError("diffrn_radiation_wavelength has no usable wavelength")

        fraction = _float(radiation.get("polarizn_source_ratio")) if radiation else None
        angle = _float(radiation.get("polarizn_source_norm")) if radiation else None
        if fraction is None or angle is None:
            fraction, angle = 0.999, 0.0
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"polarizn_source_ratio {fraction} is outside 0 to 1")

        return BeamParameters(direction, wavelength, fraction, angle)

    def _radiation_row(self) -> dict | None:
        """The diffrn_radiation row for this experiment: the only row, or the
        one whose diffrn_id matches ``_diffrn.id``; None if neither applies."""
        rows = self.rows("diffrn_radiation")
        if len(rows) <= 1:
            return rows[0] if rows else None
        diffrn = self.rows("diffrn")
        diffrn_id = diffrn[0].get("id") if diffrn else None
        matches = [r for r in rows if r.get("diffrn_id") == diffrn_id]
        return matches[0] if len(matches) == 1 else None

    # -- detector -----------------------------------------------------------
    def detector_geometry(self) -> DetectorGeometry:
        """The detector model, computed from the imgCIF tables as cbflib
        (cbf_construct_detector and cbf_get_pixel_coordinates) does, which is
        what DetectorFactory.imgCIF_H relies on.

        Pixel (slow, fast) sits at the end of the chain of axes that runs from
        the two array surface axes (named in array_structure_list_axis) back
        through depends_on, each surface axis being set to displacement + index
        * displacement_increment. Unlike cbflib, no diffrn_detector_element,
        detector_element_id or diffrn_detector_axis rows are needed, and a
        detector axis with no recorded setting is at 0.
        """
        array_id = self._first_array_id()
        fast, slow = self._surface_axes(array_id)
        axes = self._detector_axes([fast["axis"], slow["axis"]])
        depended_on = {a["depends_on"] for a in axes.values() if a["depends_on"]}
        leaves = [name for name in axes if name not in depended_on]
        if len(leaves) != 1:
            raise ValueError(f"Detector axes do not form a single chain: {leaves}")
        settings = {n: self._start_setting(n, a["type"]) for n, a in axes.items()}

        def position(index_slow: float, index_fast: float) -> np.ndarray:
            current = dict(settings)
            current[fast["axis"]] = (
                index_fast * fast["increment"] + fast["displacement"]
            )
            current[slow["axis"]] = (
                index_slow * slow["increment"] + slow["displacement"]
            )
            return _chain_position(axes, leaves[0], current)

        corner = position(-0.5, -0.5)
        intensities = self.rows("array_intensities")
        matching = [r for r in intensities if r.get("array_id") == array_id]
        row = (matching or intensities or [{}])[0]
        undefined = _float(row.get("undefined_value"))
        overload = _float(row.get("overload"))
        # As DetectorFactory.imgCIF_H: both are needed, else a generic range.
        if undefined is None or overload is None:
            trusted_range = (0.0, 1.0e6)
        else:
            trusted_range = (undefined, overload * _OVERLOAD_SCALE)

        return DetectorGeometry(
            origin=tuple(float(v) for v in position(0, 0)),
            fast=_unit(position(-0.5, 0.5) - corner),
            slow=_unit(position(0.5, -0.5) - corner),
            pixel_size=(abs(fast["increment"]), abs(slow["increment"])),
            image_size=(fast["dimension"], slow["dimension"]),
            trusted_range=trusted_range,
            gain=_float(row.get("gain"), 1.0),
        )

    def _first_array_id(self) -> str:
        first = self.scan_frames()[0]["frame_id"]
        for r in self.rows("diffrn_data_frame"):
            if (r.get("id") or r.get("frame_id")) == first and r.get("array_id"):
                return r["array_id"]
        arrays = {
            r["array_id"]
            for r in self.rows("array_structure_list")
            if r.get("array_id")
        }
        if len(arrays) == 1:
            return arrays.pop()
        raise ValueError("Cannot tell which array describes the detector")

    def _surface_axes(self, array_id: str) -> list[dict]:
        """[fast, slow] surface axes of the array: axis id, displacement and
        increment (mm), and dimension (pixels). Precedence 1 is the fast axis."""
        by_precedence: dict[int, dict] = {}
        for r in self.rows("array_structure_list"):
            if array_id not in (r.get("array_id"), r.get("array_section_id")):
                continue
            precedence = int(r["precedence"])
            if precedence in by_precedence:
                raise ValueError(
                    f"Two array_structure_list rows with precedence {precedence}"
                )
            by_precedence[precedence] = r
        surface = []
        for precedence in (1, 2):
            if precedence not in by_precedence:
                raise ValueError(
                    f"array_structure_list has no precedence {precedence} row"
                )
            structure = by_precedence[precedence]
            matches = [
                r
                for r in self.rows("array_structure_list_axis")
                if r.get("axis_set_id") == structure["axis_set_id"]
            ]
            if not matches:
                raise ValueError(
                    f"No array_structure_list_axis for set {structure['axis_set_id']!r}"
                )
            increment = _float(matches[0].get("displacement_increment"))
            if increment is None:
                raise ValueError(
                    "array_structure_list_axis has no displacement_increment"
                )
            surface.append(
                {
                    "axis": matches[0]["axis_id"],
                    "displacement": _float(matches[0].get("displacement"), 0.0),
                    "increment": increment,
                    "dimension": int(structure["dimension"]),
                }
            )
        return surface

    def _detector_axes(self, roots: list[str]) -> dict[str, dict]:
        """The named axes and everything they depend on: type, unit vector,
        offset and depends_on (None for the root)."""
        table = {r["id"]: r for r in self.rows("axis")}
        axes: dict[str, dict] = {}
        todo = list(roots)
        while todo:
            name = todo.pop()
            if name in axes:
                continue
            if name not in table:
                raise ValueError(f"Axis {name!r} is not defined in the axis category")
            r = table[name]
            if r.get("rotation_axis"):
                raise ValueError(
                    f"Axis {name!r} uses rotation_axis, which is not supported"
                )
            vector = np.array([float(r[f"vector[{i}]"]) for i in (1, 2, 3)])
            length = float(np.linalg.norm(vector))
            if length <= 0.0:
                raise ValueError(f"Axis {name!r} has a zero-length vector")
            axes[name] = {
                "type": (r.get("type") or "general").lower(),
                "vector": vector / length,  # cbflib normalises every axis vector
                "offset": np.array(
                    [_float(r.get(f"offset[{i}]"), 0.0) for i in (1, 2, 3)]
                ),
                "depends_on": r.get("depends_on"),
            }
            if axes[name]["depends_on"] is not None:
                todo.append(axes[name]["depends_on"])
        return axes

    def _start_setting(self, axis_id: str, axis_type: str) -> float:
        """Setting of a detector axis at the start of the sweep: from the first
        frame in diffrn_scan_frame_axis, else diffrn_scan_axis, else 0."""
        if axis_type == "translation":
            frame_key, scan_key = "displacement", "displacement_start"
        elif axis_type == "rotation":
            frame_key, scan_key = "angle", "angle_start"
        else:
            return 0.0
        first = self.scan_frames()[0]["frame_id"]
        rows = [
            r
            for r in self.rows("diffrn_scan_frame_axis")
            if r.get("axis_id") == axis_id
        ]
        for r in sorted(rows, key=lambda r: r.get("frame_id") != first):
            if _float(r.get(frame_key)) is not None:
                return _float(r.get(frame_key))
        for r in self.rows("diffrn_scan_axis"):
            if r.get("axis_id") == axis_id and _float(r.get(scan_key)) is not None:
                return _float(r.get(scan_key))
        return 0.0

    # -- scan ---------------------------------------------------------------
    def scan_parameters(self, tol: float = 1e-3) -> ScanParameters:
        """Scan model parameters for the whole sweep. The scan axis is found by
        rotating_goniometer_axes(), as it is for goniometer_axes()."""
        candidates = self.rotating_goniometer_axes()
        if len(candidates) != 1:
            raise ValueError(
                f"Expected exactly one rotating goniometer axis, found {len(candidates)}"
            )
        axis = candidates[0]
        axis_id = axis["axis_id"]

        frames = self.scan_frames()
        n = len(frames)
        per_frame = {
            r["frame_id"]: r
            for r in self.rows("diffrn_scan_frame_axis")
            if r["axis_id"] == axis_id
        }
        if per_frame:
            try:
                starts = [float(per_frame[f["frame_id"]]["angle"]) for f in frames]
                widths = [
                    _float(
                        per_frame[f["frame_id"]].get("angle_increment"),
                        float(axis["angle_increment"]),
                    )
                    for f in frames
                ]
            except KeyError as exc:
                raise ValueError(
                    f"diffrn_scan_frame_axis has no entry for frame {exc}"
                ) from exc
        else:  # fall back to the whole-scan description
            width0 = float(axis["angle_increment"])
            start0 = float(axis["angle_start"])
            starts = [start0 + i * width0 for i in range(n)]
            widths = [width0] * n

        width = widths[0]
        for i in range(n):
            if abs(widths[i] - width) > tol * abs(width):
                raise ValueError(f"Frame {i + 1}: non-uniform oscillation width")
            if i and abs(starts[i] - (starts[i - 1] + width)) > tol * abs(width):
                raise ValueError(
                    f"Frame {i + 1}: scan is not contiguous with the previous frame"
                )
        start = starts[0]
        if width < 0:  # as ScanFactory.imgCIF_H: reverse-turning goniometers
            start, width = -start, -width

        scan_rows = self.rows("diffrn_scan")
        scan_time = (
            _float(scan_rows[0].get("integration_time"), 0.0) if scan_rows else 0.0
        )
        return ScanParameters(
            image_range=(1, n),  # dxtbx image numbers are positional, from 1
            oscillation=(start, width),
            exposure_times=[
                _float(f.get("integration_time"), scan_time) for f in frames
            ],
            epochs={i + 1: _epoch(f.get("date")) for i, f in enumerate(frames)},
        )


def _epoch(date: str | None) -> float:
    """Seconds since the Unix epoch for an ISO 8601 date; 0.0 if absent.
    Naive timestamps are taken to be UTC."""
    if date is None:
        return 0.0
    dt = datetime.fromisoformat(date.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


# --------------------------------------------------------------------------
# Pixel readers
# --------------------------------------------------------------------------
_MAGIC = {
    "CBF": (b"###CBF",),
    "HDF5": (b"\x89HDF\r\n\x1a\n",),
    "TIFF": (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"),
}


def check_magic(path: Path, fmt: str) -> None:
    """Fail early and clearly if a file is not what the imgCIF says it is."""
    with open(path, "rb") as f:
        head = f.read(8)
    if not any(head.startswith(m) for m in _MAGIC[fmt]):
        raise ValueError(f"{path} does not look like a {fmt} file")


def _looks_like_cif_text(path) -> bool:
    """Cheap test on the first 4 kB: plain ASCII, starting like a CIF (blank
    space and '#' comment lines, then 'data_'). Rejects HDF5, TIFF and binary
    CBF (which has a header, so is not external-data imgCIF) without reading
    the rest of the file."""
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except OSError:
        return False
    if not head.isascii() or b"\0" in head:
        return False
    for line in head.splitlines():
        line = line.strip()
        if not line or line.startswith(b"#"):
            continue
        return line.lower().startswith(b"data_")
    return False


def _to_flex(array: np.ndarray):
    """2D numpy array -> flex array (flex.int for integers, flex.double for
    floats), preserving the slow x fast shape."""
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D image, got shape {array.shape}")
    slow, fast = array.shape
    if array.dtype.kind in "iub":
        data = flex.int(np.ascontiguousarray(array, dtype=np.int32).ravel())
    elif array.dtype.kind == "f":
        data = flex.double(np.ascontiguousarray(array, dtype=np.float64).ravel())
    else:
        raise ValueError(f"Unsupported pixel type {array.dtype}")
    data.reshape(flex.grid(slow, fast))
    return data


_CBF_BINARY_MARKER = b"--CIF-BINARY-FORMAT-SECTION--"
_CBF_BINARY_START = bytes.fromhex("0c1a04d5")


def _cbf_mime_section(path: Path):
    """(MIME header as a dict, packed bytes) of the first binary section of a
    CBF file, or None if the file has no binary section in the usual layout
    (Content-Transfer-Encoding: BINARY)."""
    with open(path, "rb") as f:
        data = f.read()
    marker = data.find(_CBF_BINARY_MARKER)
    if marker < 0:
        return None
    start = data.find(_CBF_BINARY_START, marker)
    if start < 0:
        return None
    text = data[marker + len(_CBF_BINARY_MARKER) : start].decode("ascii", "ignore")
    header = {}
    for line in text.replace("\r\n", "\n").split("\n"):
        if ":" in line:
            key, _, value = line.partition(":")
            header[key.strip().lower()] = value.strip()
    match = re.search(r'conversions="([^"]*)"', text)
    header["conversions"] = match.group(1).lower() if match else ""
    if header.get("content-transfer-encoding", "").upper() != "BINARY":
        return None
    try:
        size = int(header["x-binary-size"])
    except (KeyError, ValueError):
        return None
    packed = data[
        start + len(_CBF_BINARY_START) : start + len(_CBF_BINARY_START) + size
    ]
    if len(packed) != size:
        raise ValueError(f"{path}: binary section is truncated")
    return header, packed


def read_cbf(path: Path):
    """Pixel data from a CBF file, decoded using only the MIME header of its
    binary section (element type, dimensions and compression). That is what
    the other dxtbx CBF formats do, and it works for miniCBF files, whose text
    header does not describe the array in imgCIF terms. All other metadata
    comes from the imgCIF. Byte-offset and uncompressed 32-bit integer data are
    decoded directly; any other encoding falls back to pycbf."""
    section = _cbf_mime_section(path)
    if section is None:
        return _read_cbf_pycbf(path)
    header, packed = section
    conversions = header["conversions"]
    element_type = header.get("x-binary-element-type", "").strip('"').lower()
    byte_order = header.get("x-binary-element-byte-order", "LITTLE_ENDIAN").upper()
    try:
        fast = int(header["x-binary-size-fastest-dimension"])
        slow = int(header["x-binary-size-second-dimension"])
        third = int(header.get("x-binary-size-third-dimension", "1"))
    except (KeyError, ValueError):
        return _read_cbf_pycbf(path)
    if (
        third != 1
        or element_type != "signed 32-bit integer"
        or byte_order != "LITTLE_ENDIAN"
    ):
        return _read_cbf_pycbf(path)

    if "x-cbf_byte_offset" in conversions:
        from dxtbx.ext import uncompress

        return uncompress(packed=packed, fast=fast, slow=slow)
    if conversions in ("", "x-cbf_none"):
        if len(packed) != 4 * fast * slow:
            raise ValueError(f"{path}: uncompressed data has the wrong size")
        raw = np.frombuffer(packed, dtype="<i4")
        return _to_flex(raw.reshape(slow, fast))
    return _read_cbf_pycbf(path)


def _read_cbf_pycbf(path: Path):
    """Pixel data from a CBF file via pycbf. Needs the CBF's own array_structure
    and array_data categories, so it is only the fallback for compressions that
    read_cbf cannot decode from the MIME header alone."""
    import pycbf

    handle = pycbf.cbf_handle_struct()
    handle.read_widefile(os.fspath(path).encode(), pycbf.MSG_DIGEST)
    try:
        handle.find_category(b"array_structure")
        handle.find_column(b"encoding_type")
        handle.select_row(0)
        encoding = handle.get_value()

        handle.select_category(0)
        while handle.category_name().lower() != b"array_data":
            handle.next_category()
        handle.select_column(0)
        handle.select_row(0)
        handle.find_column(b"data")

        if encoding == b"signed 32-bit integer":
            raw = np.frombuffer(handle.get_integerarray_as_string(), dtype=np.int32)
            params = handle.get_integerarrayparameters_wdims_fs()
            fast, mid, slow = params[9], params[10], params[11]
        elif encoding == b"signed 64-bit real IEEE":
            raw = np.frombuffer(handle.get_realarray_as_string(), dtype=np.float64)
            params = handle.get_realarrayparameters_wdims_fs()
            fast, mid, slow = params[5], params[6], params[7]
        else:
            raise ValueError(f"{path}: unsupported CBF encoding {encoding!r}")
        if slow != 1:
            raise ValueError(f"{path}: CBF sections are not supported")
        return _to_flex(raw.reshape(mid, fast))
    finally:
        handle.__swig_destroy__(handle)


def read_tiff(path: Path, frame: int | None):
    try:
        import tifffile
    except ImportError as exc:
        raise ImportError("Reading TIFF frames needs the 'tifffile' package") from exc
    page = 0 if frame is None else frame - EXTERNAL_FRAME_BASE
    with tifffile.TiffFile(path) as tf:
        return _to_flex(tf.pages[page].asarray())


def read_hdf5(handle, dataset: str | None, frame: int | None, path: Path):
    """handle is an open h5py.File (cached by the Format instance)."""
    if dataset is None:
        raise ValueError(f"{path}: HDF5 external data needs a dataset path")
    ds = handle[dataset]
    if ds.ndim == 2:
        array = ds[()]
    elif ds.ndim == 3:
        if frame is None:
            raise ValueError(f"{path}:{dataset} is 3D but no frame index was given")
        array = ds[frame - EXTERNAL_FRAME_BASE]
    else:
        raise ValueError(f"{path}:{dataset} has unsupported shape {ds.shape}")
    return _to_flex(np.asarray(array))


# --------------------------------------------------------------------------
# The Format
# --------------------------------------------------------------------------
class FormatImgCIFExternal(FormatMultiImage, FormatCBFFull, Format):
    """imgCIF describing a whole sweep, with the frames held in external local
    CBF, HDF5 or TIFF files."""

    @staticmethod
    def understand(image_file):
        # FormatCBFFull.understand() assumes FormatCBF.understand() has already
        # matched "###CBF" and goes straight to reading the whole file looking
        # for a binary marker. Applied to a multi-GB HDF5 file that takes
        # minutes, so look at the first few bytes ourselves before anything
        # expensive. imgCIF files need not start with "###CBF" (ours usually
        # start with "data_"), so test for "looks like short ASCII CIF text".
        if not _looks_like_cif_text(image_file):
            return False
        header = FormatCBF.get_cbf_header(image_file)
        if "_axis.id" not in header and "_diffrn_radiation.type" not in header:
            return False
        return EXT_CATEGORY in header

    def __init__(self, image_file, **kwargs):
        if not self.understand(image_file):
            raise IncorrectFormatError(self, image_file)
        self._h5_files = {}
        FormatMultiImage.__init__(self, **kwargs)
        FormatCBFFull.__init__(self, image_file, **kwargs)

    def __del__(self):
        for handle in getattr(self, "_h5_files", {}).values():
            try:
                handle.close()
            except Exception:
                pass
        if hasattr(self, "_cbf_handle"):
            FormatCBFFull.__del__(self)

    # -- model construction ---------------------------------------------------
    def _start(self):
        super()._start()
        self._tables = ImgCIFTables(self._image_file)
        self._frames = self._tables.external_frames()

    def _goniometer(self):
        # Not FormatCBFFull._goniometer: GoniometerFactory.imgCIF_H demands one
        # diffrn_scan_axis row per goniometer axis, and no pycbf is needed.
        g = self._tables.goniometer_axes()
        axes, angles, names = flex.vec3_double(), flex.double(), flex.std_string()
        for name, vector, angle in zip(g.names, g.vectors, g.angles):
            names.append(name)
            axes.append(vector)
            angles.append(angle)
        return self._goniometer_factory.multi_axis(axes, angles, names, g.scan_axis)

    def _beam(self):
        # Not FormatCBFFull._beam: BeamFactory.imgCIF_H reads the wavelength
        # through cbflib, which needs _diffrn.id and
        # _diffrn_radiation.wavelength_id, and the CIF-core item name
        # _diffrn_radiation_wavelength.value is not understood.
        b = self._tables.beam_parameters()
        radians = math.pi / 180.0
        # As BeamFactory.imgCIF_H: the plane normal is the angle from +Y,
        # measured about Z (see the FIXME there).
        normal = (
            math.sin(b.polarization_angle * radians),
            math.cos(b.polarization_angle * radians),
            0.0,
        )
        return self._beam_factory.make_polarized_beam(
            sample_to_source=b.sample_to_source,
            wavelength=b.wavelength,
            polarization=normal,
            polarization_fraction=b.polarization_fraction,
        )

    def _detector(self):
        # Not FormatCBFFull._detector: DetectorFactory.imgCIF_H gets its geometry
        # from cbflib, which demands diffrn_detector_element, detector_element_id
        # and a setting for every detector axis, and cannot follow axes that are
        # reached only through depends_on. Multi-panel detectors are rejected
        # earlier, by ImgCIFTables.external_frames.
        g = self._tables.detector_geometry()
        factory = self._detector_factory
        return factory.make_detector(
            factory.sensor("unknown"),
            g.fast,
            g.slow,
            g.origin,
            g.pixel_size,
            g.image_size,
            g.trusted_range,
            gain=g.gain,
        )

    def _scan(self):
        params = self._tables.scan_parameters()
        if params.image_range[1] != len(self._frames):
            raise ValueError("Scan frame count disagrees with external data")
        return self._scan_factory.make_scan(
            params.image_range,
            params.exposure_times,
            params.oscillation,
            params.epochs,
            deg=True,
        )

    # -- FormatMultiImage API ---------------------------------------------------
    def get_num_images(self):
        return len(self._frames)

    def get_raw_data(self, index=None):
        frame = self._frames[0 if index is None else index]
        if not frame.path.is_file():
            raise FileNotFoundError(frame.path)
        check_magic(frame.path, frame.fmt)
        if frame.fmt == "CBF":
            return read_cbf(frame.path)
        if frame.fmt == "TIFF":
            return read_tiff(frame.path, frame.frame)
        return read_hdf5(
            self._open_hdf5(frame.path), frame.dataset, frame.frame, frame.path
        )

    def _open_hdf5(self, path: Path):
        handle = self._h5_files.get(path)
        if handle is None:
            import h5py

            try:  # registers bitshuffle/LZ4 filters if available
                import hdf5plugin  # noqa: F401
            except ImportError:
                pass
            handle = self._h5_files[path] = h5py.File(path, "r")
        return handle
