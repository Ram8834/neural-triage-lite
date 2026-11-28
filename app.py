from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import gradio as gr
import numpy as np
import torch

from model import NeuralTriageEngine
from pipeline import (
    build_three_window_rgb,
    build_triage_report,
    compute_hyperdense_blood_telemetry,
    load_input_to_hu,
    overlay_gradcam,
)

fastapi_app = FastAPI(
    title="Neural-Triage-Lite RIS-PACS Microservice",
    description="End-to-End Head CT Emergency Triage, Grad-CAM Localization & Preliminary Report API",
    version="1.0.0",
)
engine = NeuralTriageEngine()


def execute_triage_pipeline(file_bytes: bytes | None, sample_choice: str):
    hu_slice, meta = load_input_to_hu(file_bytes, sample_choice)

    if hu_slice.shape != (224, 224):
        pil_hu = Image.fromarray(hu_slice.astype(np.float32)).resize((224, 224), resample=Image.BILINEAR)
        hu_slice = np.array(pil_hu, dtype=np.float32)

    rgb_3window = build_three_window_rgb(hu_slice)
    input_tensor = torch.from_numpy(rgb_3window).permute(2, 0, 1).float()

    hint_score, telemetry = compute_hyperdense_blood_telemetry(hu_slice)
    ich_prob, gradcam_map = engine.predict_with_gradcam(input_tensor, hyperdense_hint=hint_score)

    windowed_pil = Image.fromarray((rgb_3window * 255).astype(np.uint8))
    overlay_pil = overlay_gradcam(rgb_3window, gradcam_map, hu_slice)
    report = build_triage_report(meta, ich_prob, telemetry)

    return windowed_pil, overlay_pil, report.preliminary_report_text, report.to_dict()


@fastapi_app.get("/health")
def health_check():
    return {"status": "healthy", "service": "neural-triage-lite", "device": str(engine.device)}


@fastapi_app.post("/api/v1/triage")
async def triage_study_endpoint(
    file: UploadFile | None = File(default=None),
    sample_case: str = Form(default="Subdural Hemorrhage"),
):
    file_bytes = await file.read() if file is not None else None
    _, _, _, report_json = execute_triage_pipeline(file_bytes, sample_case)
    return JSONResponse(content=report_json)


def gradio_run(dicom_file, sample_case: str):
    file_bytes = None
    if dicom_file is not None:
        with open(dicom_file.name, "rb") as f:
            file_bytes = f.read()
    return execute_triage_pipeline(file_bytes, sample_case)


with gr.Blocks(theme=gr.themes.Soft(), title="Neural-Triage-Lite | Head CT RIS-PACS AI") as demo:
    gr.Markdown(
        """
        # Neural-Triage-Lite: Head CT Emergency Triage & Preliminary Report Microservice
        **End-to-End Clinical AI Pipeline:** `DICOM / HU Ingestion` -> `3-Window RGB Stacking (Brain / Subdural / Bone)` -> `PyTorch DenseNet121 + Grad-CAM` -> `RIS-PACS Worklist Router & Preliminary Draft`
        > *REST API available at `POST /api/v1/triage` and `GET /health`.*
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            sample_dropdown = gr.Dropdown(
                choices=[
                    "Subdural Hemorrhage",
                    "Intraparenchymal Hemorrhage",
                    "Normal Head CT",
                ],
                value="Subdural Hemorrhage",
                label="1. Select Built-In Head CT Case (Zero-Setup Demo)",
            )
            file_input = gr.File(
                label="2. Or Upload Real DICOM (.dcm) / CT Slice Image",
                file_types=[".dcm", ".png", ".jpg", ".jpeg"],
            )
            run_btn = gr.Button("Run Emergency CT Triage", variant="primary")

        with gr.Column(scale=1):
            windowed_out = gr.Image(label="3-Window Composite (R:Brain | G:Subdural | B:Bone)", type="pil")

        with gr.Column(scale=1):
            cam_out = gr.Image(label="AI Localization Overlay (Grad-CAM + Hyperdense Focus)", type="pil")

    with gr.Row():
        report_box = gr.Textbox(label="Preliminary Radiology Triage Draft (RIS-PACS Worklist)", lines=10)
        json_out = gr.JSON(label="HL7 / FHIR-Style Structured AI Output Payload")

    run_btn.click(
        fn=gradio_run,
        inputs=[file_input, sample_dropdown],
        outputs=[windowed_out, cam_out, report_box, json_out],
    )

app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
