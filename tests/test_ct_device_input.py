import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    CTImageStorage,
    ExplicitVRLittleEndian,
    RawDataStorage,
    generate_uid,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ct_motion_stress import shift_columns
from ingest_ct_device import MAYO, ingest


def write_plane(path, series, study, frame, index, raw=False, z=None):
    uid = generate_uid()
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = RawDataStorage if raw else CTImageStorage
    meta.MediaStorageSOPInstanceUID = uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    d = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
    d.SOPClassUID = meta.MediaStorageSOPClassUID
    d.SOPInstanceUID = uid
    d.SeriesInstanceUID = series
    d.StudyInstanceUID = study
    d.FrameOfReferenceUID = frame
    d.Modality = "CT"
    d.PatientID = "demo"
    d.InstanceNumber = index
    d.Rows = 4
    d.Columns = 3
    d.SamplesPerPixel = 1
    d.PhotometricInterpretation = "MONOCHROME2"
    d.BitsAllocated = 16
    d.BitsStored = 16
    d.HighBit = 15
    d.PixelRepresentation = 0
    d.RescaleSlope = 0.25
    d.RescaleIntercept = -100
    if raw:
        b = d.private_block(0x7029, MAYO, create=True)
        b.add_new(0x10, "US", 3)
        b.add_new(0x11, "US", 4)
        d.private_block(0x7039, MAYO, create=True).add_new(3, "CS", "NO")
    else:
        d.ImagePositionPatient = [0, 0, z if z is not None else index]
        d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        d.PixelSpacing = [1, 1]
    a = np.arange(12, dtype="<u2").reshape(4, 3) + index * 10
    d.PixelData = a.tobytes()
    d.save_as(path, enforce_file_format=True)
    return a


@pytest.mark.parametrize("raw", [True, False])
def test_no_sample_correction_and_unknown_source_flags(tmp_path, raw):
    folder = tmp_path / "scanner"
    folder.mkdir()
    ids = [generate_uid() for _ in range(3)]
    second = write_plane(folder / "a", *ids, 2, raw)
    first = write_plane(folder / "b.dcm", *ids, 1, raw)
    out = tmp_path / "out"
    r = ingest(folder, out)
    np.testing.assert_array_equal(np.load(out / "stored_samples.npy"), [first, second])
    assert r["source_motion_correction"] == "UNKNOWN"
    assert (
        r["planes"][0]["sample_sha256"] == hashlib.sha256(first.tobytes()).hexdigest()
    )
    if raw:
        flags = r["planes"][0]["source_corrections"]
        assert flags["beam_hardening"] == "NO" and flags["gain"] == "UNKNOWN"
        with pytest.raises(ValueError, match="reconstructed"):
            ingest(folder, tmp_path / "invalid", embed=True)
        assert not (tmp_path / "invalid").exists()


def test_irregular_slices_preserved_and_series_choice_explicit(tmp_path):
    folder = tmp_path / "d"
    folder.mkdir()
    ids = [generate_uid() for _ in range(3)]
    for i, z in enumerate([0.0, 1.0, 3.0]):
        write_plane(folder / str(i), *ids, i, z=z)
    write_plane(folder / "other", generate_uid(), *ids[1:], 4)
    with pytest.raises(ValueError, match="Select one"):
        ingest(folder, tmp_path / "out")
    r = ingest(folder, tmp_path / "out", ids[0])
    assert r["affine_lps"] is None and "Irregular" in r["geometry_issue"]
    assert [v["position_lps_mm"][2] for v in r["planes"]] == [0.0, 1.0, 3.0]


def test_control_translations_preserve_edges_without_wrap():
    image = np.arange(12).reshape(2, 2, 3)
    shifted = shift_columns(image, np.array([1, -1]))
    np.testing.assert_array_equal(
        shifted, [[[0, 0, 1], [3, 3, 4]], [[7, 8, 8], [10, 11, 11]]]
    )
