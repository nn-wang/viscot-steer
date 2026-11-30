"""In-memory FFT alignment and phase-aware decoder hooks."""

from collections import Counter
from contextlib import contextmanager

import torch
from transformers import StoppingCriteria


def align_vector(vector, target_size):
    vector = vector.detach().cpu().float()
    if vector.numel() == target_size:
        return vector
    aligned = torch.fft.irfft(torch.fft.rfft(vector), n=target_size)
    return aligned / aligned.norm().clamp_min(1e-6) * vector.norm().clamp_min(1e-6)


def load_vector(directory, kind, layer, hidden_size):
    path = directory / f"{kind}_layer{layer}.pt"
    vector = torch.load(path, map_location="cpu", weights_only=True)["vectors"][str(layer)]
    if vector.ndim != 1 or not torch.isfinite(vector).all():
        raise ValueError(f"Expected a finite one-dimensional vector: {path}")
    return align_vector(vector, hidden_size)


def detect_phase(text, initial):
    text = text.lower()
    answer = text.rfind("<answer")
    think = text.rfind("<think")
    tool = max(text.rfind(tag) for tag in ("<tool_call", "<tool>", "<tool "))
    if answer > max(think, tool, text.rfind("</answer>")):
        return "answer"
    if tool > max(think, answer, text.rfind("</tool_call>"), text.rfind("</tool>")):
        return "tool"
    if think > max(tool, answer):
        return "think"
    return initial if max(answer, think, tool) < 0 else "none"


class PhaseTracker(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length, steering):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.steering = steering

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tokenizer.decode(input_ids[0, self.prompt_length:], skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)
        self.steering.phase = detect_phase(text, self.steering.initial)
        return False


class Steering:
    def __init__(self, interventions):
        # Each intervention specifies its target layer, phase, direction and strength.
        self.interventions = interventions
        self.initial = "think" if any(phase == "think" for _, phase, _, _ in interventions) else "none"
        self.phase = "none"
        self.applied = Counter()

    def begin_turn(self, tokenizer, prompt_length):
        self.phase = "none"
        return PhaseTracker(tokenizer, prompt_length, self)

    def hook(self, phase, vector, beta):
        def apply(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            current = "prefill" if hidden.shape[1] > 1 else self.phase
            active = current == phase or phase == "all" or (phase == "think" and current == "prefill")
            if not active or beta == 0:
                return output
            result = hidden.clone()
            token = hidden[:, -1, :]
            mixed = token + beta * vector.to(device=token.device, dtype=token.dtype)
            result[:, -1, :] = (
                mixed / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                * token.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            )
            self.applied[current] += 1
            return (result, *output[1:]) if isinstance(output, tuple) else result
        return apply

    @contextmanager
    def attach(self, model):
        model.check_layers([layer for layer, _, _, _ in self.interventions])
        handles = []
        try:
            for layer, phase, vector, beta in self.interventions:
                handles.append(model.layers[layer].register_forward_hook(self.hook(phase, vector, beta)))
            yield
        finally:
            for handle in handles:
                handle.remove()
