from __future__ import annotations

import numpy as np
from PIL import Image


class Sam3Proposer:
    def __init__(self, checkpoint: str | None, confidence_threshold: float, device: str = "cuda"):
        import torch
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        if not torch.cuda.is_available():
            raise RuntimeError("SAM3 proposals need a CUDA device")
        self.torch = torch
        model = build_sam3_image_model(checkpoint_path=checkpoint, load_from_HF=checkpoint is None, device=device, compile=False)
        self.processor = Sam3Processor(model, device=device, confidence_threshold=confidence_threshold)

    def run(self, image_path, queries: list[dict]) -> tuple[np.ndarray, list[dict], tuple[int, int]]:
        torch, processor = self.torch, self.processor
        source = Image.open(image_path).convert("RGB")
        masks, candidates = [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(source)
            for query in queries:
                processor.reset_all_prompts(state)
                output = processor.set_text_prompt(query["phrase"], state)
                query_masks = output["masks"].detach().cpu().numpy().copy()
                boxes = output["boxes"].detach().float().cpu().numpy().copy()
                scores = output["scores"].detach().float().cpu().numpy().copy()
                for index, score in enumerate(scores):
                    mask = query_masks[index].reshape(source.height, source.width).astype(np.uint8)
                    candidates.append({"index": len(masks), "phrase": query["phrase"], "role": query["role"],
                                       "score": float(score), "box_xyxy_pixels": boxes[index].tolist()})
                    masks.append(mask)
            del state
        array = np.stack(masks) if masks else np.zeros((0, source.height, source.width), np.uint8)
        return array, candidates, source.size
