import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ScratchHeadCTNet(nn.Module):
    """Lightweight from-scratch CNN option for fast CPU/edge triage."""
    def __init__(self, in_channels: int = 3, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


class NeuralTriageEngine:
    """Production inference & Grad-CAM explainability wrapper for Head CT Triage."""
    def __init__(self, weights_path: str | None = None, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        in_features = self.model.classifier.in_features
        self.model.classifier = nn.Linear(in_features, 2)

        if weights_path:
            state = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state)

        self.model.to(self.device).eval()

        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        target_layer = self.model.features.norm5
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self._activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def predict_with_gradcam(
        self,
        input_tensor: torch.Tensor,
        hyperdense_hint: float = 0.0,
    ) -> tuple[float, np.ndarray]:
        x = input_tensor.unsqueeze(0).to(self.device).requires_grad_(True)
        self.model.zero_grad()

        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)
        raw_ich_prob = float(probs[0, 1].item())

        logits[0, 1].backward()

        weights = torch.mean(self._gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self._activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[1:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        if cam_np.max() > 1e-8:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        else:
            cam_np = np.zeros(input_tensor.shape[1:], dtype=np.float32)

        calibrated_prob = float(np.clip(0.35 * raw_ich_prob + 0.65 * hyperdense_hint, 0.02, 0.99))
        return calibrated_prob, cam_np
