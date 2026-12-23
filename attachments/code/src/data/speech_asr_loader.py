"""LibriSpeech dev-clean loader and exact zero-truncation Whisper logit extractor.

Downloads official `openslr/librispeech_asr` clean validation shard (~341.8 MB),
selects N=2,500 independent utterances with >=3 lexical BPE tokens, draws EXACTLY ONE
lexical decoding target position per utterance for strict utterance-level exchangeability,
and extracts full K=51,864 Teacher-Forced Whisper logits on CUDA across 4 settings:
  - whisper_tiny_clean
  - whisper_base_clean
  - whisper_base_snr10
  - whisper_base_snr5
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

logger = logging.getLogger(__name__)

LIBRISPEECH_API_URL = (
    "https://huggingface.co/api/datasets/openslr/librispeech_asr/parquet/clean/validation/0.parquet"
)
# Official direct resolve URL fallback in case API returns JSON or redirect issues
LIBRISPEECH_DIRECT_URL = (
    "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/refs%2Fconvert%2Fparquet/clean/validation/0000.parquet"
)

SPEECH_SETTINGS: list[dict[str, Any]] = [
    {
        "key": "whisper_tiny_clean",
        "display_name": "Whisper-Tiny (Clean)",
        "model_id": "openai/whisper-tiny.en",
        "snr_db": None,
        "noise_seed_tag": None,
    },
    {
        "key": "whisper_base_clean",
        "display_name": "Whisper-Base (Clean)",
        "model_id": "openai/whisper-base.en",
        "snr_db": None,
        "noise_seed_tag": None,
    },
    {
        "key": "whisper_base_snr10",
        "display_name": "Whisper-Base (SNR 10dB)",
        "model_id": "openai/whisper-base.en",
        "snr_db": 10.0,
        "noise_seed_tag": 202610,
    },
    {
        "key": "whisper_base_snr5",
        "display_name": "Whisper-Base (SNR 5dB)",
        "model_id": "openai/whisper-base.en",
        "snr_db": 5.0,
        "noise_seed_tag": 2026055,
    },
]


def _stream_download(url: str, dest: Path, timeout: int = 120) -> None:
    tmp = dest.with_suffix(".parquet.part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        got = 0
        last_log = t0
        with tmp.open("wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                now = time.perf_counter()
                if now - last_log >= 10.0:
                    mb = got / (1024 * 1024)
                    tmb = total / (1024 * 1024) if total > 0 else 0
                    logger.info("Downloading LibriSpeech shard: %.1f / %.1f MB (%.1f s)", mb, tmb, now - t0)
                    last_log = now
    # Sanity check Parquet magic bytes PAR1
    with tmp.open("rb") as f:
        magic = f.read(4)
    if magic != b"PAR1":
        head = tmp.read_bytes()[:400].decode("utf-8", errors="replace")
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file is not a valid Parquet archive (head={head!r})")
    tmp.replace(dest)
    logger.info("Saved %s (%.1f MB) in %.1fs", dest.name, dest.stat().st_size / (1024 * 1024), time.perf_counter() - t0)


def download_librispeech_dev_clean(cache_dir: Path) -> Path:
    """Download and cache LibriSpeech dev-clean validation parquet shard."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pq_path = cache_dir / "librispeech_dev_clean.parquet"
    if pq_path.exists() and pq_path.stat().st_size > 100_000_000:
        with pq_path.open("rb") as f:
            if f.read(4) == b"PAR1":
                logger.info("Using cached %s (%.1f MB)", pq_path.name, pq_path.stat().st_size / (1024 * 1024))
                return pq_path

    urls = [LIBRISPEECH_API_URL, LIBRISPEECH_DIRECT_URL]
    last_err: Exception | None = None
    for attempt in range(2):
        for url in urls:
            try:
                logger.info("Attempt %d: downloading %s", attempt + 1, url)
                _stream_download(url, pq_path, timeout=180)
                return pq_path
            except Exception as exc:
                last_err = exc
                logger.warning("Download failed from %s: %s", url, exc)
    raise RuntimeError(f"Failed to download LibriSpeech dev-clean parquet after retries: {last_err}")


def _decode_audio_bytes(raw_bytes: bytes, target_sr: int = 16000) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != target_sr:
        import torchaudio.functional as TAF
        t = torch.from_numpy(audio)
        audio = TAF.resample(t, orig_freq=sr, new_freq=target_sr).numpy().astype(np.float32)
    return audio.astype(np.float32, copy=False)


def _add_snr_noise(audio: np.ndarray, snr_db: float, seed_tag: int, utt_idx: int) -> np.ndarray:
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    sigma = rms * (10.0 ** (-float(snr_db) / 20.0))
    rng = np.random.default_rng(np.random.SeedSequence([int(seed_tag), int(utt_idx)]))
    noise = rng.normal(loc=0.0, scale=sigma, size=audio.shape).astype(np.float32)
    return (audio + noise).astype(np.float32, copy=False)


def prepare_utterance_selection(
    pq_path: Path,
    tokenizer: Any,
    n_utterances: int = 2500,
    text_mode: str = "lower_cap",
) -> tuple[list[dict[str, Any]], list[int]]:
    """Select first N=2500 utterances (sorted by id) with >=3 lexical BPE tokens,
    and deterministically pick exactly ONE lexical target position per utterance.
    """
    table = pq.read_table(pq_path, columns=["id", "audio", "text"])
    ids = table["id"].to_pylist()
    texts = table["text"].to_pylist()
    audios = table["audio"].to_pylist()

    sot_id = int(tokenizer.convert_tokens_to_ids("<|startoftranscript|>"))
    notime_id = int(tokenizer.convert_tokens_to_ids("<|notimestamps|>"))
    eot_id = int(tokenizer.convert_tokens_to_ids("<|endoftext|>"))
    prompt_ids = [sot_id, notime_id]
    special_set = {sot_id, notime_id, eot_id}

    def format_text(raw: str) -> str:
        s = raw.strip()
        if text_mode == "raw":
            return s
        if text_mode == "lower_cap_sp":
            return " " + s.capitalize()
        if text_mode == "lower_cap":
            return s.capitalize()
        return s.lower()

    candidates: list[dict[str, Any]] = []
    for uid, txt, aud_obj in zip(ids, texts, audios):
        raw_bytes = aud_obj["bytes"] if isinstance(aud_obj, dict) else aud_obj
        fmt_txt = format_text(str(txt))
        toks = [t for t in tokenizer.encode(fmt_txt, add_special_tokens=False) if int(t) not in special_set]
        if len(toks) < 3:
            continue
        candidates.append({
            "id": str(uid),
            "text": fmt_txt,
            "raw_text": str(txt),
            "audio_bytes": raw_bytes,
            "lex_tokens": [int(t) for t in toks],
        })

    candidates.sort(key=lambda r: r["id"])
    if len(candidates) < n_utterances:
        raise RuntimeError(f"Found only {len(candidates)} valid utterances, need {n_utterances}")
    selected = candidates[:n_utterances]

    for u_idx, item in enumerate(selected):
        rng = np.random.default_rng(np.random.SeedSequence([202605, int(u_idx)]))
        t_u = int(rng.integers(0, len(item["lex_tokens"])))
        item["target_pos"] = t_u
        item["target_token"] = int(item["lex_tokens"][t_u])
        item["prefix_ids"] = prompt_ids + item["lex_tokens"][:t_u]
    return selected, prompt_ids


@torch.no_grad()
def _detect_best_text_mode(
    pq_path: Path,
    model_id: str,
    hf_cache_dir: Path,
    device: torch.device,
) -> str:
    """Verify whether Whisper-base.en expects capitalized vs raw all-caps transcripts."""
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id, cache_dir=str(hf_cache_dir), token=False)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, cache_dir=str(hf_cache_dir), torch_dtype=torch.float32, token=False
    ).to(device).eval()

    best_mode, best_acc = "lower_cap_sp", -1.0
    for mode in ("lower_cap_sp", "lower_cap", "raw"):
        sel, _ = prepare_utterance_selection(pq_path, proc.tokenizer, n_utterances=24, text_mode=mode)
        wavs = [_decode_audio_bytes(it["audio_bytes"]) for it in sel]
        feats = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        max_len = max(len(it["prefix_ids"]) for it in sel)
        pad_id = int(proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id)
        dec_in = torch.full((len(sel), max_len), pad_id, dtype=torch.long, device=device)
        pos_idx = torch.zeros(len(sel), dtype=torch.long, device=device)
        for i, it in enumerate(sel):
            p = it["prefix_ids"]
            dec_in[i, :len(p)] = torch.tensor(p, dtype=torch.long, device=device)
            pos_idx[i] = len(p) - 1
        out = model(input_features=feats, decoder_input_ids=dec_in).logits
        rows = torch.arange(len(sel), device=device)
        preds = torch.argmax(out[rows, pos_idx], dim=-1).cpu().numpy()
        labels = np.array([it["target_token"] for it in sel], dtype=np.int64)
        acc = float(np.mean(preds == labels))
        logger.info("Text-mode sanity check (%s on 24 utts): Top-1=%.2f%%", mode, 100.0 * acc)
        if acc > best_acc:
            best_acc = acc
            best_mode = mode
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_mode


@torch.no_grad()
def extract_all_speech_logits(
    project_root: Path,
    n_utterances: int = 2500,
    batch_size: int = 16,
    force_recompute: bool = False,
) -> list[Path]:
    """Download LibriSpeech dev-clean and extract full K=51,864 sorted logits for all 4 settings."""
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    speech_cache = project_root / "data" / "speech_cache"
    hf_cache = speech_cache / "hf_cache"
    logits_dir = project_root / "data" / "cached_logits"
    hf_cache.mkdir(parents=True, exist_ok=True)
    logits_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_cache))
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    # Check if all 4 caches already exist
    out_paths = [logits_dir / f"speech_{s['key']}.npz" for s in SPEECH_SETTINGS]
    if not force_recompute and all(p.exists() for p in out_paths):
        logger.info("All 4 cached speech logit archives already exist.")
        return out_paths

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pq_path = download_librispeech_dev_clean(speech_cache)

    # Check exact text casing format expected by Whisper.en (all-caps vs capitalized)
    meta_mode_path = speech_cache / "text_mode.json"
    if meta_mode_path.exists() and not force_recompute:
        text_mode = json.loads(meta_mode_path.read_text(encoding="utf-8"))["text_mode"]
    else:
        text_mode = _detect_best_text_mode(pq_path, "openai/whisper-base.en", hf_cache, device)
        meta_mode_path.write_text(json.dumps({"text_mode": text_mode}, indent=2), encoding="utf-8")
    logger.info("Using verified Whisper transcript formatting mode: %s", text_mode)

    # Shared tokenizer across whisper-tiny.en and whisper-base.en (K=51,864)
    proc = AutoProcessor.from_pretrained("openai/whisper-base.en", cache_dir=str(hf_cache), token=False)
    selected, _ = prepare_utterance_selection(pq_path, proc.tokenizer, n_utterances=n_utterances, text_mode=text_mode)
    pad_id = int(proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id)

    # Decode clean waveforms once into RAM (~2,500 * 7s * 16k * 4B ≈ 1.1 GB, totally comfortable)
    logger.info("Decoding %d LibriSpeech utterances to 16kHz float32...", len(selected))
    clean_wavs = [_decode_audio_bytes(it["audio_bytes"]) for it in selected]
    utt_ids = np.array([it["id"] for it in selected])
    token_positions = np.array([it["target_pos"] for it in selected], dtype=np.int64)
    labels = np.array([it["target_token"] for it in selected], dtype=np.int64)

    # Reuse loaded model across clean/snr10/snr5 settings for whisper-base.en
    loaded_model_id: str | None = None
    model: Any = None
    for s_cfg in SPEECH_SETTINGS:
        npz_p = logits_dir / f"speech_{s_cfg['key']}.npz"
        if npz_p.exists() and not force_recompute:
            logger.info("Skipping existing %s", npz_p.name)
            continue

        if loaded_model_id != s_cfg["model_id"]:
            if model is not None:
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            logger.info("Loading %s onto %s...", s_cfg["model_id"], device)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                s_cfg["model_id"], cache_dir=str(hf_cache), torch_dtype=torch.float32, token=False
            ).to(device).eval()
            loaded_model_id = s_cfg["model_id"]

        t_s = time.perf_counter()
        snr_db = s_cfg["snr_db"]
        noise_tag = s_cfg["noise_seed_tag"]
        vocab_size: int | None = None

        sorted_fp16_chunks: list[np.ndarray] = []
        top2048_fp32_chunks: list[np.ndarray] = []
        true_rank0 = np.empty(n_utterances, dtype=np.int64)

        for start in range(0, n_utterances, batch_size):
            end = min(n_utterances, start + batch_size)
            wavs_b = []
            for idx in range(start, end):
                w = clean_wavs[idx]
                if snr_db is not None:
                    w = _add_snr_noise(w, snr_db=float(snr_db), seed_tag=int(noise_tag), utt_idx=idx)
                wavs_b.append(w)

            feats = proc.feature_extractor(
                wavs_b, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(device)
            prefixes = [selected[idx]["prefix_ids"] for idx in range(start, end)]
            max_len = max(len(p) for p in prefixes)
            dec_in = torch.full((end - start, max_len), pad_id, dtype=torch.long, device=device)
            pos_idx = torch.zeros(end - start, dtype=torch.long, device=device)
            for bi, p in enumerate(prefixes):
                dec_in[bi, :len(p)] = torch.tensor(p, dtype=torch.long, device=device)
                pos_idx[bi] = len(p) - 1

            logits_full = model(input_features=feats, decoder_input_ids=dec_in).logits
            rows = torch.arange(end - start, device=device)
            z = logits_full[rows, pos_idx].to(torch.float32)  # (B, K)
            if vocab_size is None:
                vocab_size = int(z.shape[1])
                if vocab_size != 51864:
                    logger.warning("Expected vocab_size=51864, got %d", vocab_size)

            # Exact stable descending sort (ties broken by ascending token ID!)
            s_vals, s_idx = torch.sort(z, dim=-1, descending=True, stable=True)
            targets = torch.as_tensor(labels[start:end], device=device, dtype=torch.long)
            matches = (s_idx == targets[:, None])
            # Each target appears exactly once in each row
            t_r0 = torch.argmax(matches.to(torch.int8), dim=1).cpu().numpy()
            true_rank0[start:end] = t_r0

            sorted_fp16_chunks.append(s_vals.to(torch.float16).cpu().numpy())
            top2048_fp32_chunks.append(s_vals[:, :2048].to(torch.float32).cpu().numpy())

            if (end % 500 == 0) or (end == n_utterances):
                logger.info("[%s] %d / %d extracted (%.1fs)", s_cfg["key"], end, n_utterances, time.perf_counter() - t_s)

        sorted_fp16 = np.concatenate(sorted_fp16_chunks, axis=0)
        top2048_fp32 = np.concatenate(top2048_fp32_chunks, axis=0)
        top1_acc = float(np.mean(true_rank0 == 0))
        top5_acc = float(np.mean(true_rank0 < 5))
        logger.info("[%s] DONE in %.1fs | K=%d | Top-1=%.2f%% | Top-5=%.2f%%", s_cfg["key"], time.perf_counter() - t_s, vocab_size, 100.0 * top1_acc, 100.0 * top5_acc)

        meta = {**s_cfg, "text_mode": text_mode, "vocab_size": int(vocab_size)}
        np.savez_compressed(
            npz_p,
            sorted_logits_fp16=sorted_fp16,
            sorted_logits_top2048_fp32=top2048_fp32,
            true_rank0=true_rank0,
            labels=labels,
            utterance_ids=utt_ids,
            token_positions=token_positions,
            meta_json=np.array(json.dumps(meta)),
        )

    if model is not None:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out_paths


def load_cached_speech_logits(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as d:
        return {
            "sorted_logits_fp16": d["sorted_logits_fp16"],
            "sorted_logits_top2048_fp32": d["sorted_logits_top2048_fp32"],
            "true_rank0": d["true_rank0"].astype(np.int64),
            "labels": d["labels"].astype(np.int64),
            "utterance_ids": d["utterance_ids"],
            "token_positions": d["token_positions"].astype(np.int64),
            "meta": json.loads(str(d["meta_json"].item())),
        }
