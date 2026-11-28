# Neural-Triage-Lite: Head CT Emergency Triage & RIS-PACS Microservice

End-to-end clinical imaging AI microservice mirroring emergency Head CT triage and RIS-PACS worklist prioritization (`STAT` / `URGENT` / `ROUTINE`).

## Architecture
1. **DICOM & Hounsfield Unit (HU) Preprocessing (`pipeline.py`):** Extracts raw CT pixels via `pydicom` (`RescaleSlope` / `RescaleIntercept`) and stacks **Brain (`40/80`)**, **Subdural (`75/215`)**, and **Bone (`600/2800`)** windows into a 3-channel RGB tensor.
2. **PyTorch Inference + Grad-CAM (`model.py`):** `DenseNet121` classifier (with `ScratchHeadCTNet` edge option) and forward/backward feature hooks generating Grad-CAM localization overlays.
3. **RIS-PACS Router & Structured Reporting (`pipeline.py`):** Routes studies to `STAT (<15 min SLA)`, `URGENT (<60 min SLA)`, or `ROUTINE` worklist queues and emits HL7/FHIR-style JSON payloads alongside preliminary draft reports.
4. **Unified Gradio UI + FastAPI REST Microservice (`app.py`):** Serves an interactive clinical viewer at `/` and REST endpoints (`POST /api/v1/triage`, `GET /health`) on port `7860`.

## Quickstart
```bash
pip install -r requirements.txt
python app.py
```
