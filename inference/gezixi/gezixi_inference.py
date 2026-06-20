import torch
from inference.gezixi.base_inference import BaseSVSInfer
from utils import load_ckpt
from utils.hparams import hparams
from usr.gezixi_task import FastSpeech2Perceptual
from modules.fastspeech.pe import PitchExtractor
import utils


class GeZiXiInfer(BaseSVSInfer):
    def __init__(self, hparams, device=None):
        import os
        import numpy as np
        super().__init__(hparams, device)
        embed_path = 'data/binary/goat/spk_embeds.npy'
        if os.path.exists(embed_path):
            self.spk_embeds = np.load(embed_path, allow_pickle=True).item()
            print(f"| Loaded speaker embeddings for {list(self.spk_embeds.keys())}")
        else:
            self.spk_embeds = None
            print(f"| Warning: {embed_path} not found. Will use zero embeddings.")

    def build_model(self):
        from modules.fastspeech.fs2 import FastSpeech2
        model = FastSpeech2(self.ph_encoder)
        model.eval()
        load_ckpt(model, hparams['work_dir'], 'model')

        if hparams.get('pe_enable') is not None and hparams['pe_enable']:
            self.pe = PitchExtractor().to(self.device)
            utils.load_ckpt(self.pe, hparams['pe_ckpt'], 'model', strict=True)
            self.pe.eval()
        return model

    def forward_model(self, inp):
        import numpy as np
        sample = self.input_to_batch(inp)
        txt_tokens = sample['txt_tokens']  # [B, T_t]
        if hparams.get('use_spk_embed', False):
            spk_ids = sample.get('spk_ids')
            if self.spk_embeds is not None and spk_ids is not None:
                spk_id_val = int(spk_ids[0].item())
                if spk_id_val in self.spk_embeds:
                    embed_val = self.spk_embeds[spk_id_val]
                else:
                    embed_val = self.spk_embeds.get(0, np.zeros(256))
                spk_embed = torch.FloatTensor(embed_val).to(self.device)
                spk_id = spk_embed.unsqueeze(0).repeat(txt_tokens.shape[0], 1)
            else:
                spk_id = torch.zeros((txt_tokens.shape[0], 256), dtype=torch.float32, device=self.device)
        else:
            spk_id = sample.get('spk_ids')
        mel2ph = sample.get('mel2ph')
        print(f"Mel length {mel2ph.shape[1] * hparams['hop_size'] / hparams['audio_sample_rate']}s")
        from utils.pitch_utils import midi_to_f0, norm_f0
        import torch.nn.functional as F
        import scipy.ndimage
        import numpy as np
        with torch.no_grad():
            pitch_midi_frame = torch.gather(F.pad(sample['pitch_midi'], [1, 0]), 1, mel2ph)
            f0_midi = midi_to_f0(pitch_midi_frame)
            
            # 1. 引入高斯平滑，平抑音符间由于硬突变产生的电子咔哒声（阶跃滑音过渡）
            f0_midi_np = f0_midi.cpu().numpy()
            f0_midi_smoothed = scipy.ndimage.gaussian_filter1d(f0_midi_np, sigma=3.5, axis=-1)
            
            # 2. 引入 LFO 颤音模块，模拟声带自然产生的 6.0 Hz 颤音，提升拟真度
            t = np.arange(f0_midi_smoothed.shape[-1]) * hparams['hop_size'] / hparams['audio_sample_rate']
            vibrato = 1.0 + 0.015 * np.sin(2.0 * np.pi * 6.0 * t)
            vibrato_mask = (f0_midi_smoothed > 50).astype(float)
            f0_midi_vibrated = f0_midi_smoothed * (1.0 + (vibrato - 1.0) * vibrato_mask)
            
            # log 归一化（pitch_norm='log'）：无声帧先填1避免 log2(0)=-inf
            f0_midi = torch.FloatTensor(f0_midi_vibrated).to(pitch_midi_frame.device)  # [B, T] Hz
            f0_for_norm = f0_midi.clone()
            voiced_mask = f0_for_norm > 50  # Hz
            uv = ~voiced_mask
            f0_for_norm[uv] = 1.0   # log2(1)=0
            f0_midi_norm = norm_f0(f0_for_norm, None, hparams)
            f0_midi_norm[uv] = 0.0  # 无声帧归零
            
            # 基础 FastSpeech2.forward（无 MIDI 参数，use_pitch_embed=True 路径）
            output = self.model(txt_tokens, mel2ph=mel2ph, spk_embed=spk_id, ref_mels=None,
                                f0=f0_midi_norm, uv=uv, infer=True)
            mel_out = output['mel_out']  # [B, T, 80]
            
            # vocoder 接收的 f0 必须是 Hz 单位，且无声帧严格为 0
            f0_vocoder = f0_midi.clone()
            f0_vocoder[uv] = 0.0
            f0_pred = f0_vocoder

            # 裁剪 mel_out 到合理范围，防止 vocoder 出现失真
            mel_out = torch.clamp(mel_out, hparams['mel_vmin'], hparams['mel_vmax'])
            wav_out = self.run_vocoder(mel_out, f0=f0_pred)
        wav_out = wav_out.cpu().numpy()
        return wav_out[0]


if __name__ == '__main__':
    inp = {
            'text': '你 说 你 不 懂 sp 为 何 在 这 时 牵 手 - - sp',
            'notes': 'D#4 D#4 D#4 D#4 sp D#4 D4 D4 D4 D#4 F4 D#4 D4 C4 B3 sp',
            'notes_duration': '0.113740 0.329060 0.287950 0.133480 0.150900 0.484730 0.242010 0.180820 0.343570 0.152050 0.266720 0.280310 0.633300 0.21 0.13 0.444590',
            'input_type': 'word',
            'spk_name': '姚琼男',
    }  # user input: Chinese characters
    c = {
        'text': 'sp 阿 兄 - 勤 - - - 劳 - sp 又 - - 善 - - - 良 - sp',
        'notes': 'sp D4 E4 F♯4 A♯3 A3 B3 D4 G♯3 A3 sp E4 F♯4 A4 F4 D♯4 C♯4 B3 D4 E4 sp',
        'notes_duration': '0.415 0.81 0.602 0.36 0.328 0.217 0.278 0.202 0.322 0.386 0.3 0.448 0.25 0.142 0.577 0.138 0.148 0.211 0.563 0.959 0.039',
    }  # input like Opencpop dataset.
    d = {
        'text': '夫 唱 妇 - - - 随 - sp 相 敬 如 - 宾 sp',
        'notes': 'C5 E4 G4 A4 F4 D4 A3 C4 sp C4 A3 C4 D4 E4 sp',
        'notes_duration': '0.545 0.666 0.485 0.244 0.247 0.23 0.784 1.142 0.541 0.64 1.245 0.323 0.339 1.534 0.316',
    }  # input like Opencpop dataset.
    e = {
        'text': '小 酒 窝 长 - 睫 - 毛 SP 是 你 最 美 的 记 号',
        'notes': 'C#4 F#4 G#4 A#4 F#4 F#4 C#4 C#4 sp C#4 A#4 G#4 A#4 G#4 F4 C#4',
        'notes_duration': '0.407 0.376 0.242 0.509 0.183 0.315 0.235 0.361 0.223 0.377 0.340 0.299 0.344 0.283 0.323 0.360',
    }  # input like Opencpop dataset.

    GeZiXiInfer.example_run(d)


# python inference/svs/ds_e2e.py --config usr/configs/midi/e2e/opencpop/ds100_adj_rel.yaml --exp_name 0228_opencpop_ds100_rel