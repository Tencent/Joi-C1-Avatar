# Adapted for single-GPU avatar inference. Imports and runtime scope have changed.
import torch
from .taehv.taehv import MemBlock, TAEHV


class TAEH3Decoder:
    def __init__(self, checkpoint, *, microbatch: bool = False):
        # madebyollin/taehv @ 9055eee0391548d1787938d040a161cbe396bf98 (MIT).
        self.checkpoint = str(checkpoint)
        self.model = TAEHV(self.checkpoint)
        del self.model.encoder
        self.model.eval().to(device="cuda", dtype=torch.float16, memory_format=torch.channels_last)
        self.history = {}
        self.microbatch = bool(microbatch)

    @property
    def name(self) -> str:
        return "TAEH3"

    def info(self) -> dict:
        return {"type": "taeh3", "quant": "fp16", "microbatch": self.microbatch, "checkpoint": self.checkpoint}

    def reset(self):
        self.history.clear()

    def _run_decoder(self, x):
        for i, block in enumerate(self.model.decoder):
            if isinstance(block, MemBlock):
                last = self.history.get(i)
                if last is None:
                    last = torch.zeros_like(x[:1])
                memory = torch.cat((last, x[:-1]), dim=0)
                self.history[i] = x[-1:].clone()
                x = block(x, memory)
            else:
                x = block(x)
        return x

    def push(self, latents, final):
        # H3 emits 17 frames per complete five-token block and five frames for the final two tokens.
        x = latents[0].transpose(0, 1).to(dtype=torch.float16, memory_format=torch.channels_last)
        if self.microbatch and x.shape[0] > 1:
            parts = [self._run_decoder(x[t : t + 1]) for t in range(x.shape[0])]
            x = torch.cat(parts, dim=0)
        else:
            x = self._run_decoder(x)
        if final:
            self.history.clear()
        out = self.model.postprocess_output_frames(x[self.model.frames_to_trim:])
        return out if self.microbatch else out.float()

    def snapshot(self):
        return {layer: value.detach().clone() for layer, value in self.history.items()}

    def restore(self, state):
        self.history = {
            layer: value.detach().clone().contiguous(memory_format=torch.channels_last)
            for layer, value in state.items()
        }
