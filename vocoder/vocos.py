from __future__ import annotations
from typing import Optional
import torch

from .base import BaseVocoder

class VocosVocoder(BaseVocoder):
    """F5-TTS compatible Vocos vocoder (100 mels @ 24kHz).

    Single class that loads the HF Vocos model and decodes mel->waveform.
    """
    def __init__(self, device: Optional[str] = None, hf_cache_dir: Optional[str] = None):
        super().__init__(sample_rate=24000, n_mels=100, device=device)
        self.hf_cache_dir = hf_cache_dir
        self.vocoder = None
        self._load_vocos()

    def _load_vocos(self) -> None:
        from vocos import Vocos
        from huggingface_hub import hf_hub_download
        repo_id = "charactr/vocos-mel-24khz"
        config_path = hf_hub_download(repo_id=repo_id, cache_dir=self.hf_cache_dir, filename="config.yaml")
        model_path = hf_hub_download(repo_id=repo_id, cache_dir=self.hf_cache_dir, filename="pytorch_model.bin")
        self.vocoder = Vocos.from_hparams(config_path)
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
        # Handle EncodecFeatures if present
        from vocos.feature_extractors import EncodecFeatures
        if isinstance(self.vocoder.feature_extractor, EncodecFeatures):
            encodec_parameters = {
                "feature_extractor.encodec." + key: value
                for key, value in self.vocoder.feature_extractor.encodec.state_dict().items()
            }
            state_dict.update(encodec_parameters)
        self.vocoder.load_state_dict(state_dict)
        self.vocoder = self.vocoder.eval().to(self.device)

    @torch.inference_mode()
    def generate(self, mel):
        m = self._ensure_batch_mel(mel)  # (B, 100, T)
        m = m.to(self.device)
        wav = self.vocoder.decode(m).squeeze(0).detach().cpu()
        return wav

    # Optional callable alias
    __call__ = generate
