"""Module B5: DePlot Model Harness Stub.

Provides a lightweight stub for Google's DePlot visual chart-to-table model.
"""
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    Pix2StructForConditionalGeneration,
)
import yaml


def load_default_prompt() -> str:
    """Loads the configured DePlot prompt."""
    config_path = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file) or {}
    prompt = config.get("deplot", {}).get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Missing non-empty deplot.prompt in {config_path}")
    return prompt


class DePlotHarness:
    """
    Extract a linearized table from a chart image using DePlot.
    """

    MODEL_NAME = "google/deplot"

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str | None = None,
        max_new_tokens: int = 512,
        prompt: str | None = None,
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.prompt = prompt if prompt is not None else load_default_prompt()
        if not self.prompt.strip():
            raise ValueError("DePlot prompt must not be empty")

        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        self.processor = AutoProcessor.from_pretrained(
            self.model_name
        )

        self.model = (
            Pix2StructForConditionalGeneration.from_pretrained(
                self.model_name
            )
        )

        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(
        self,
        image_path: str | Path,
        prompt: str | None = None,
    ) -> str:
        """
        Generate a table representation from a chart image.

        Args:
            image_path: Path to the chart image.

        Returns:
            Model-generated table representation.
        """
        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        with Image.open(image_path) as image:
            image = image.convert("RGB")

            inputs = self.processor(
                images=image,
                text=prompt if prompt is not None else self.prompt,
                return_tensors="pt",
            )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        predictions = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
        )

        result = self.processor.decode(
            predictions[0],
            skip_special_tokens=True,
        )

        return result.strip()