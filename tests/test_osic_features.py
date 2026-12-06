"""Physical geometry and source-integrity tests for frozen CT features."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import osic_features


def headers(positions=(0, 1, 2), orientation=(1, 0, 0, 0, 1, 0)):
    normal = np.cross(orientation[:3], orientation[3:])
    output = []
    for z in positions:
        d = Dataset()
        d.SeriesInstanceUID, d.StudyInstanceUID, d.FrameOfReferenceUID = (
            "1.2.3",
            "1.2.4",
            "1.2.5",
        )
        d.Modality, d.ImageType = "CT", ["ORIGINAL", "PRIMARY", "AXIAL"]
        d.Rows, d.Columns = 2, 3
        d.PixelSpacing = [2, 3]
        d.ImageOrientationPatient = list(orientation)
        d.ImagePositionPatient = (np.asarray([10, 20, 30]) + normal * z).tolist()
        output.append(d)
    return output


def test_physical_slice_order_and_linear_hu_resampling():
    order, affine, report = osic_features.geometry(headers((2, 0, 1)))
    assert order.tolist() == [1, 2, 0]
    np.testing.assert_allclose(affine[:3, 3], [10, 20, 30])
    z, row, col = np.indices((3, 2, 3))
    volume = (-1000 + 10 * z + 20 * row + 30 * col).astype(np.float32)
    cube, target = osic_features.resample_spl(volume, affine, size=3)
    assert cube.shape == (3, 3, 3)
    assert target["target_orientation"] == "SPL"
    assert report["source_normal_slice_spacing_mm"] == 1
    np.testing.assert_allclose(float(cube[0, 0, 0]), 24 / 3072, atol=1e-5)
    np.testing.assert_allclose(float(cube[1, 1, 1]), 74 / 3072, atol=1e-5)
    np.testing.assert_allclose(float(cube[-1, -1, -1]), 124 / 3072, atol=2e-5)


def test_negative_patient_axes_are_reoriented_to_spl():
    _, affine, _ = osic_features.geometry(headers(orientation=(1, 0, 0, 0, -1, 0)))
    z, row, col = np.indices((3, 2, 3))
    
    x_lps, y_lps, z_lps = 10 + 3 * col, 20 - 2 * row, 30 - z
    volume = (-1000 + x_lps + 2 * y_lps + 3 * z_lps).astype(np.float32)
    cube, target = osic_features.resample_spl(volume, affine, size=3)
    np.testing.assert_allclose(
        target["physical_bbox_lps_mm"], [[10, 18, 28], [16, 20, 30]]
    )
    expected = [
        (-1000 + 10 + 2 * 18 + 3 * 28 + 1024) / 3072,
        (-1000 + 16 + 2 * 20 + 3 * 30 + 1024) / 3072,
    ]
    np.testing.assert_allclose(
        [float(cube[0, 0, 0]), float(cube[-1, -1, -1])], expected, atol=2e-5
    )


@pytest.mark.parametrize(
    "positions,message", [((0, 0, 1), "Duplicate"), ((0, 1, 3), "Irregular")]
)
def test_bad_slice_positions_rejected(positions, message):
    with pytest.raises(ValueError, match=message):
        osic_features.geometry(headers(positions))


def test_multiseries_and_varying_orientation_rejected():
    h = headers()
    h[-1].SeriesInstanceUID = "1.9.9"
    with pytest.raises(ValueError, match="Multiple Series"):
        osic_features.geometry(h)
    h = headers()
    h[-1].ImageOrientationPatient = [1, 0, 0, 0, -1, 0]
    with pytest.raises(ValueError, match="Varying slice orientation"):
        osic_features.geometry(h)


def test_nonlinear_position_drift_rejected():
    h = headers()
    h[1].ImagePositionPatient = [11, 20, 31]
    with pytest.raises(ValueError, match="Nonaffine"):
        osic_features.geometry(h)


def test_training_inventory_never_needs_test_csv(tmp_path):
    (tmp_path / "train.csv").write_text("Patient,Weeks\nP2,0\nP1,0\nP2,1\n")
    assert osic_features.training_patients(tmp_path) == ["P1", "P2"]
    assert not (tmp_path / "test.csv").exists()


def test_patient_preprocessing_applies_each_slice_rescale_and_rejects_tampering(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(osic_features, "ROOT", tmp_path)
    raw = tmp_path / "raw"
    output = tmp_path / "processed"
    patient = "SyntheticPatient"
    entries = []
    for index, header in enumerate(headers()):
        path = raw / "train" / patient / f"{index}.dcm"
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = FileMetaDataset()
        metadata.TransferSyntaxUID = ExplicitVRLittleEndian
        metadata.MediaStorageSOPClassUID = CTImageStorage
        metadata.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(
            str(path), dict(header), file_meta=metadata, preamble=b"\0" * 128
        )
        ds.PatientID = patient
        ds.SOPClassUID, ds.SOPInstanceUID = (
            CTImageStorage,
            metadata.MediaStorageSOPInstanceUID,
        )
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = (
            16,
            16,
            15,
            1,
        )
        ds.RescaleSlope, ds.RescaleIntercept = 2, -1200 + index * 10
        ds.PixelData = np.full((2, 3), 100 + index * 10, dtype="<i2").tobytes()
        pydicom.dcmwrite(path, ds, enforce_file_format=True)
        entries.append(
            {
                "path": str(path.relative_to(raw)),
                "bytes": path.stat().st_size,
                "sha256": osic_features.digest(path),
            }
        )
    record = osic_features.prepare_patient(
        (patient, entries, str(raw), str(output), "script-hash")
    )
    assert record["status"] == "prepared", json.dumps(record)
    cube = np.load(tmp_path / record["cache_path"], allow_pickle=False)
    assert cube.shape == (64, 64, 64)
    np.testing.assert_allclose(
        [float(cube[0, 0, 0]), float(cube[-1, 0, 0])], [24 / 3072, 84 / 3072], atol=1e-5
    )
    changed = [dict(entry) for entry in entries]
    changed[0]["sha256"] = "incorrect"
    rejected = osic_features.prepare_patient(
        (patient, changed, str(raw), str(output), "script-hash")
    )
    assert rejected["status"] == "excluded"
    assert "acquisition manifest" in rejected["reason"]
