"""
OpenAI-compatible client for connecting to a vLLM deck and captioning images.
"""

import asyncio
import base64
import logging
import math
from io import BytesIO
from typing import Optional

from PIL import Image
from openai import AsyncOpenAI

# Silence the httpx and openai loggers
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


class VLLM_OpenAI_Captioner:
    def __init__(
        self,
        openai_api_key: str,
        openai_api_base_url: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        checkpoint: Optional[str] = None,
        single_message_mode: bool = False,
    ):
        # Checkpoint is a legacy field from the old BaseVLMModel — use the `model` param instead.
        # Kept for backward compatibility with the old main.py interface.
        self.checkpoint = checkpoint or model
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.single_message_mode = single_message_mode

        self.client = AsyncOpenAI(
            api_key=openai_api_key,
            base_url=openai_api_base_url,
        )

    def _encode_image_to_data_uri(self, image: Image.Image, format: str) -> str:
        """Encode a PIL Image object into a Base64 Data URI string."""
        buffered = BytesIO()
        image.save(buffered, format=format)
        image_bytes = buffered.getvalue()

        base64_encoded_image = base64.b64encode(image_bytes).decode("utf-8")

        mime_type = f"image/{format.lower()}"
        data_uri = f"data:{mime_type};base64,{base64_encoded_image}"
        return data_uri

    def downscale_image(self, image: Image.Image) -> Image.Image:
        """
        Downscale an image while maintaining aspect ratio.
        Respects max dimension, target megapixel count, and stride alignment.
        """
        width, height = image.size
        downscale_max_dim = 128
        downscale_target_mp = 1.0
        downscale_stride = 64

        target_pixels = downscale_target_mp * 1_000_000.0
        current_pixels = width * height

        # Constraint from max_dim
        scale_by_max_dim = min(downscale_max_dim / width, downscale_max_dim / height) if max(width, height) > downscale_max_dim else 1.0

        # Constraint from target_mp
        scale_by_target_mp = 1.0
        if current_pixels > target_pixels:
            scale_by_target_mp = math.sqrt(target_pixels / current_pixels)

        scale_factor = min(scale_by_max_dim, scale_by_target_mp)

        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)

        def round_down_to_multiple(dim, stride):
            return math.floor(dim / stride) * stride

        final_width = round_down_to_multiple(new_width, downscale_stride)
        final_height = round_down_to_multiple(new_height, downscale_stride)
        final_width = max(downscale_stride, final_width)
        final_height = max(downscale_stride, final_height)

        if scale_factor < 1.0:
            logging.debug(f"Downscaled image from ({width}, {height}) to ({final_width}, {final_height}).")

        return image.resize((final_width, final_height), Image.Resampling.LANCZOS)

    def _preprocess_image(self, img_path: str) -> Image.Image:
        image = Image.open(img_path).convert("RGB")
        image = self.downscale_image(image)
        return image

    def caption_image(self, img_path: str) -> str:
        """Synchronous wrapper around caption_image_async."""
        return asyncio.run(self.caption_image_async(img_path))

    async def caption_image_async(self, img_path: str) -> str:
        """Purely async call for a single image."""
        image = self._preprocess_image(img_path)
        data_uri = self._encode_image_to_data_uri(image, format="PNG")

        if self.single_message_mode:
            # Legacy mode: concatenate system + user into a single user message
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{self.system_prompt}\n{self.user_prompt}"},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ]
        else:
            # Two-message mode: system role + user role with image
            # This allows the VLM to properly distinguish system instructions from user input
            messages = [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.user_prompt},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                },
            ]

        chat_response = await self.client.chat.completions.create(
            model=self.checkpoint,
            messages=messages,
        )
        return chat_response.choices[0].message.content
