"""Single-GPU Qwen-VL inference and final-prompt-token extraction."""

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor, StoppingCriteriaList

SOURCE_MODEL = "ChenShawn/DeepEyes-7B"
TARGET_MODEL = "Qwen/Qwen3-VL-4B-Instruct"


class VisionModel:
    def __init__(self, checkpoint):
        if not torch.cuda.is_available():
            raise RuntimeError("A visible CUDA GPU is required. Set CUDA_VISIBLE_DEVICES before starting.")
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = AutoModelForImageTextToText.from_pretrained(
            checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}
        ).eval()
        self.layers = self.model.model.language_model.layers
        self.hidden_size = self.model.config.text_config.hidden_size

    def check_layers(self, layers):
        if any(not 0 <= layer < len(self.layers) for layer in layers):
            raise ValueError(f"Layer indices must be in [0, {len(self.layers) - 1}]")

    def inputs(self, messages, generation):
        try:
            batch = self.processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=generation,
                return_dict=True, return_tensors="pt",
            )
        except (ValueError, TypeError, OSError):
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation)
            images, videos = process_vision_info(messages)
            batch = self.processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt")
        return batch.to("cuda:0")

    @torch.inference_mode()
    def activations(self, messages, layers):
        batch = self.inputs(messages, generation=False)
        output = self.model(**batch, output_hidden_states=True, return_dict=True, use_cache=False)
        pos = int(batch["attention_mask"][0].nonzero()[-1].item())
        return {layer: output.hidden_states[layer + 1][0, pos].to("cpu", dtype=torch.float32)
                for layer in layers}

    @torch.inference_mode()
    def generate(self, messages, max_new_tokens, steering):
        batch = self.inputs(messages, generation=True)
        length = batch["input_ids"].shape[1]
        criteria = None
        if steering is not None:
            criteria = StoppingCriteriaList([steering.begin_turn(self.processor.tokenizer, length)])
        output = self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                     stopping_criteria=criteria)
        return self.processor.batch_decode(output[:, length:], skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0].strip()
