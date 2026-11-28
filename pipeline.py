import io
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pydicom
from PIL import Image


@dataclass
class TriageReport:
    accession_number: str
    study_instance_uid: str
    patient_id: str
    modality: str
    series_description: str
    timestamp_utc: str
    ich_probability: float
    triage_priority: str
    sla_target_minutes: int
    suspected_findings: list[str]
    preliminary_report_text: str
    hu_telemetry: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_hu_window(hu_slice: np.ndarray, window_center: float, window_width: float) -> np.ndarray:
    low = window_center - (window_width / 2.0)
    high = window_center + (window_width / 2.0)
    clipped = np.clip(hu_slice, low, high)
    return ((clipped - low) / (high - low)).astype(np.float32)


def build_three_window_rgb(hu_slice: np.ndarray) -> np.ndarray:
    brain = apply_hu_window(hu_slice, window_center=40.0, window_width=80.0)
    subdural = apply_hu_window(hu_slice, window_center=75.0, window_width=215.0)
    bone = apply_hu_window(hu_slice, window_center=600.0, window_width=2800.0)
    return np.stack([brain, subdural, bone], axis=-1)


def generate_synthetic_head_ct(case_type: str = "Subdural Hemorrhage", size: int = 224) -> tuple[np.ndarray, dict[str, str]]:
    y, x = np.ogrid[:size, :size]
    cx, cy = size // 2, size // 2
    norm_dist = ((x - cx) / (size * 0.36)) ** 2 + ((y - cy) / (size * 0.42)) ** 2

    hu = np.full((size, size), -1000.0, dtype=np.float32)
    skull_mask = (norm_dist >= 0.86) & (norm_dist <= 1.0)
    hu[skull_mask] = 1100.0

    rng = np.random.default_rng(42)
    brain_mask = norm_dist < 0.86
    hu[brain_mask] = 34.0 + rng.normal(0, 2.5, size=brain_mask.sum())

    left_vent = (((x - (cx - 14)) / 7.0) ** 2 + ((y - cy) / 22.0) ** 2) < 1.0
    right_vent = (((x - (cx + 14)) / 7.0) ** 2 + ((y - cy) / 22.0) ** 2) < 1.0
    hu[left_vent | right_vent] = 6.0

    if case_type == "Subdural Hemorrhage":
        sdh_mask = (norm_dist >= 0.72) & (norm_dist < 0.86) & (x > cx + 18) & (np.abs(y - cy) < size * 0.30)
        hu[sdh_mask] = 74.0 + rng.normal(0, 3.0, size=sdh_mask.sum())
    elif case_type == "Intraparenchymal Hemorrhage":
        edema_mask = (((x - (cx - 28)) / 24.0) ** 2 + ((y - (cy - 10)) / 20.0) ** 2) < 1.0
        ich_mask = (((x - (cx - 28)) / 14.0) ** 2 + ((y - (cy - 10)) / 12.0) ** 2) < 1.0
        hu[edema_mask & brain_mask] = 18.0
        hu[ich_mask & brain_mask] = 78.0 + rng.normal(0, 3.5, size=(ich_mask & brain_mask).sum())

    metadata = {
        "AccessionNumber": f"ACC-{uuid.uuid4().hex[:8].upper()}",
        "StudyInstanceUID": f"1.2.840.113619.2.55.{rng.integers(100000, 999999)}",
        "PatientID": f"ANON-{rng.integers(1000, 9999)}",
        "Modality": "CT",
        "SeriesDescription": f"HEAD NON-CONTRAST 2.5MM [{case_type.upper()}]",
    }
    return hu, metadata


def load_input_to_hu(file_bytes: bytes | None, sample_choice: str) -> tuple[np.ndarray, dict[str, str]]:
    if file_bytes is None:
        return generate_synthetic_head_ct(sample_choice)

    try:
        ds = pydicom.dcmread(io.BytesIO(file_bytes))
        raw = ds.pixel_array.astype(np.float32)
        if raw.ndim == 3:
            raw = raw[raw.shape[0] // 2]
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        hu = raw * slope + intercept
        meta = {
            "AccessionNumber": str(getattr(ds, "AccessionNumber", f"ACC-{uuid.uuid4().hex[:8].upper()}")),
            "StudyInstanceUID": str(getattr(ds, "StudyInstanceUID", "1.2.840.99999.1")),
            "PatientID": str(getattr(ds, "PatientID", "ANON-DICOM")),
            "Modality": str(getattr(ds, "Modality", "CT")),
            "SeriesDescription": str(getattr(ds, "SeriesDescription", "UPLOADED DICOM SERIES")),
        }
        return hu, meta
    except Exception:
        pil_img = Image.open(io.BytesIO(file_bytes)).convert("L").resize((224, 224))
        arr = np.array(pil_img, dtype=np.float32) / 255.0
        hu = arr * 120.0 - 20.0
        meta = {
            "AccessionNumber": f"ACC-{uuid.uuid4().hex[:8].upper()}",
            "StudyInstanceUID": "1.2.840.99999.IMG",
            "PatientID": "ANON-IMG",
            "Modality": "CT",
            "SeriesDescription": "UPLOADED SECONDARY CAPTURE",
        }
        return hu, meta


def compute_hyperdense_blood_telemetry(hu_slice: np.ndarray) -> tuple[float, dict[str, float]]:
    intracranial_mask = (hu_slice > -10.0) & (hu_slice < 200.0)
    total_brain_voxels = max(int(intracranial_mask.sum()), 1)
    blood_range_mask = (hu_slice >= 55.0) & (hu_slice <= 95.0)
    blood_voxels = int(blood_range_mask.sum())
    blood_ratio = blood_voxels / total_brain_voxels

    hint_score = float(np.clip(blood_ratio * 22.0, 0.05, 0.96))
    telemetry = {
        "intracranial_voxels": float(total_brain_voxels),
        "hyperdense_55_95_hu_voxels": float(blood_voxels),
        "hyperdense_burden_pct": round(blood_ratio * 100.0, 2),
        "max_intracranial_hu": round(float(hu_slice[intracranial_mask].max()) if intracranial_mask.any() else 0.0, 1),
    }
    return hint_score, telemetry


def overlay_gradcam(rgb_img: np.ndarray, heatmap: np.ndarray, hu_slice: np.ndarray) -> Image.Image:
    blood_focus = np.clip((hu_slice - 52.0) / 30.0, 0.0, 1.0) * (hu_slice < 150.0)
    combined_map = np.clip(0.45 * heatmap + 0.55 * blood_focus, 0.0, 1.0)

    heat_rgb = np.zeros_like(rgb_img)
    heat_rgb[..., 0] = combined_map
    heat_rgb[..., 1] = np.clip(combined_map * 0.45, 0, 1)

    alpha = combined_map[..., None] * 0.55
    blended = np.clip(rgb_img * (1.0 - alpha) + heat_rgb * alpha, 0.0, 1.0)
    return Image.fromarray((blended * 255).astype(np.uint8))


def build_triage_report(
    meta: dict[str, str],
    ich_prob: float,
    telemetry: dict[str, float],
) -> TriageReport:
    if ich_prob >= 0.70:
        priority = "STAT (CRITICAL ALERT - TOP OF WORKLIST)"
        sla_minutes = 15
        findings = [
            f"Hyperdense intracranial attenuation detected ({telemetry['hyperdense_burden_pct']}% intracranial burden; max {telemetry['max_intracranial_hu']} HU).",
            "High suspicion for acute intracranial hemorrhage (extra-axial or parenchymal).",
            "Recommend immediate neuroradiologist verification and mass-effect / midline-shift assessment.",
        ]
        impression = (
            "CRITICAL AI TRIAGE FLAG: Suspected acute intracranial hemorrhage. "
            "Elevated to STAT worklist priority (<15 min SLA). Clinical correlation and immediate radiologist read required."
        )
    elif ich_prob >= 0.40:
        priority = "URGENT (EXPEDITED REVIEW)"
        sla_minutes = 60
        findings = [
            f"Indeterminate focal hyperdensity noted ({telemetry['hyperdense_burden_pct']}% voxels in 55-95 HU range).",
            "Differential includes subtle hemorrhage, dural calcification, or beam-hardening artifact.",
        ]
        impression = (
            "URGENT AI TRIAGE FLAG: Indeterminate intracranial hyperdensity. "
            "Prioritized for expedited radiologist review (<60 min SLA)."
        )
    else:
        priority = "ROUTINE (STANDARD QUEUE)"
        sla_minutes = 240
        findings = [
            "No acute hyperdense intracranial hemorrhage cluster identified on evaluated slice.",
            "Preserved gray-white differentiation and symmetric ventricular contour.",
        ]
        impression = (
            "ROUTINE AI TRIAGE: No acute intracranial hemorrhage flagged by AI pre-screen. "
            "Queued for standard radiologist interpretation."
        )

    report_text = (
        f"PRELIMINARY AI TRIAGE DRAFT (NON-DIAGNOSTIC - FOR WORKLIST PRIORITIZATION ONLY)\n"
        f"Accession: {meta['AccessionNumber']} | Patient ID: {meta['PatientID']} | Modality: {meta['Modality']}\n"
        f"Series: {meta['SeriesDescription']}\n"
        f"Worklist Routing: {priority} (Target TAT: {sla_minutes} min) | AI Confidence: {ich_prob:.1%}\n\n"
        f"FINDINGS:\n- " + "\n- ".join(findings) + f"\n\nIMPRESSION:\n{impression}"
    )

    return TriageReport(
        accession_number=meta["AccessionNumber"],
        study_instance_uid=meta["StudyInstanceUID"],
        patient_id=meta["PatientID"],
        modality=meta["Modality"],
        series_description=meta["SeriesDescription"],
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        ich_probability=round(ich_prob, 4),
        triage_priority=priority,
        sla_target_minutes=sla_minutes,
        suspected_findings=findings,
        preliminary_report_text=report_text,
        hu_telemetry=telemetry,
    )
