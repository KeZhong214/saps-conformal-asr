# Experiment Task Book — Round 05: Speech/ASR Large-Vocabulary Conformal Candidate Set & Dynamic Speculative Tree Pruning

- **Author (Orchestrator)**: `Gemini Carbon (High)`
- **Executor**: `helium_experimenter` (`Gemini Helium (High)`)
- **Project Root**: `./`
- **Python Environment**: `./.venv/Scripts/python.exe` (Fallback for HF `transformers` extraction if `.venv` lacks `transformers`: `D:/Anaconda_envs/envs/llm_study/python.exe`)
- **Objective**: Replace the retired tabular extension with a high-impact cross-domain Speech & Audio application: **Autoregressive Decoding-Step Vocabulary Conformal Candidate Set Construction for Pretrained Speech Transformers (`Whisper`, $K = 51{,}864$ BPE tokens)**, serving dynamic candidate tree width pruning in ASR **Speculative Decoding（投机解码）** under clean and acoustically noisy conditions.

---

## 1. Scientific & Statistical Invariants (Strictly Mandatory)

1. **Dataset & Caching (`src/data/speech_asr_loader.py`)**:
   - Download official **`LibriSpeech dev-clean`** validation shard from:
     `https://huggingface.co/api/datasets/openslr/librispeech_asr/parquet/clean/validation/0.parquet` (~341.8 MB, 2,703 real spoken English utterances across 40 speakers) into `data/speech_cache/librispeech_dev_clean.parquet`.
   - Read audio bytes via `pyarrow.parquet` and decode FLAC/WAV bytes via `soundfile.read(io.BytesIO(raw_bytes))` (or `torchaudio.load(io.BytesIO(raw_bytes))`), resampling to `16,000 Hz` mono `float32` if needed.
   - *(Network fallback per Plan: ONLY if LibriSpeech shard fails after 2 retries, report immediately so we can re-plan; do NOT substitute synthetic audio!)*
   - Tokenize each utterance's reference transcript with the official `WhisperTokenizer` (`openai/whisper-base.en` / `openai/whisper-tiny.en` — both share the exact same English vocabulary of size $K = 51{,}864$).
   - Filter utterances having at least 3 lexical BPE tokens (excluding special prompt tokens `<|startoftranscript|>`, `<|notimestamps|>` and `<|endoftext|>`), sort deterministically by utterance ID string (`id`), and select the first **$N = 2{,}500$ independent utterances**.

2. **Strict Utterance-Level Exchangeability Protocol**:
   - Token steps inside the same utterance are temporally correlated and would violate split-conformal exchangeability if split across calibration and test sets.
   - Therefore, for each independent utterance $u \in \{0, \dots, 2499\}$, draw **exactly ONE lexical decoding target position** $t_u \in \{0, \dots, L_u - 1\}$ (predicting lexical token $y_u$ from ground-truth Teacher-Forced prefix `[<|startoftranscript|>, <|notimestamps|>, y_{u,0}, ..., y_{u,t_u-1}]`) using deterministic `np.random.default_rng(np.random.SeedSequence([202605, u]))`.
   - Hold the exact triplets `(utterance_id[u], t_u, y_u)` **identical** across all 4 speech settings (`whisper_tiny_clean`, `whisper_base_clean`, `whisper_base_snr10`, `whisper_base_snr5`).

3. **4 Speech Experimental Settings (Models $\times$ Acoustic Noise Regimes)**:
   - `whisper_tiny_clean`: `openai/whisper-tiny.en` ($39\text{M}$, Draft-scale Speech Transformer) on Clean speech.
   - `whisper_base_clean`: `openai/whisper-base.en` ($74\text{M}$, Target/Base Speech Transformer) on Clean speech.
   - `whisper_base_snr10`: `openai/whisper-base.en` under additive zero-mean Gaussian waveform noise calibrated per utterance to exact **`SNR = 10 dB`**:
     $$\sigma_{\text{noise}}(u) = \text{RMS}(x_u) \cdot 10^{-\text{SNR}/20}, \quad \epsilon_u \sim \mathcal{N}(0, \sigma_{\text{noise}}^2(u) I)$$
     generated with deterministic `SeedSequence([202610, u])`.
   - `whisper_base_snr5`: `openai/whisper-base.en` under severe acoustic noise **`SNR = 5 dB`** generated with deterministic `SeedSequence([2026055, u])`.
   - Use Teacher-Forced single forward pass per batch on CUDA GPU (`float32`, batch size 16–32) to extract the exact next-token logit vector $z_u \in \mathbb{R}^{51864}$ predicting $y_u$.

4. **Exact Zero-Truncation Storage & Fast Rank-Space CUDA Solver (`src/conformal/large_vocab_solver.py`)**:
   - **DO NOT truncate** $K = 51{,}864$ to Top-$M$, because `APS` legitimately expands past thousands of tail tokens on noisy ASR frames!
   - **DO NOT materialize** dense unsorted `(N, 51864)` float64 arrays in CPU RAM via `unsort_scores`.
   - Instead, during extraction:
     - Sort logits descending with **exact stable ascending token-ID tie-breaking** (equivalent to `np.argsort(-z, kind="mergesort")`, e.g. `torch.sort(z, dim=-1, descending=True, stable=True)`), and record `true_rank0[u] \in [0, 51863]` (0-based rank of ground-truth token $y_u$).
     - Cache to `data/cached_logits/speech_{setting_key}.npz`:
       - `sorted_logits_fp16`: `(2500, 51864)` `float16`
       - `sorted_logits_top2048_fp32`: `(2500, 2048)` `float32` (when reconstructing `sorted_logits` in `float64` on CUDA, overwrite columns `[:, :2048]` with `sorted_logits_top2048_fp32` so top-2048 probabilities have full FP32 precision while all 51,864 classes remain exact!).
       - `true_rank0`: `(2500,)` `int64`
       - `labels`: `(2500,)` `int64`
       - `utterance_ids`: `(2500,)` string array
       - `token_positions`: `(2500,)` `int64`
   - Implement `src/conformal/large_vocab_solver.py` in PyTorch CUDA (`float64`) operating directly on pre-sorted `(N, K)` tensors (without `unsort_scores`) for all 9 methods:
     1. `LAC`
     2. `APS`
     3. `RAPS`
     4. `SAPS`
     5. `MEA-SAPS(eta=0.5)`
     6. `RC-SAPS`
     7. `RC-MEA-SAPS`
     8. `ConfTS-SAPS`
     9. `ConfTS-RC-MEA-SAPS`
   - **Exact Parity Unit Test (Mandatory)**: Add `test_large_vocab_solver_exact_parity_with_dense` in `tests/test_conformal.py` comparing `large_vocab_solver` against the existing dense NumPy implementations (`predictor.py` & `advanced_methods.py`) on synthetic `(N=300, K=250)` logits across ALL 9 methods, asserting `max_abs_diff < 1e-12` on `q_hat`, `sizes`, `covered`, `apss`, and `escv`!

5. **Disjoint Splits, Hyperparameter Grids & Zero-Leakage Audit Invariants**:
   - Seeds: `42..51` (10 seeds). Split per seed via `make_disjoint_split(2500, 500, 1000, 1000, seed)` (`n_tune=500, n_cal=1000, n_test=1000`).
   - Alphas: `[0.05, 0.10]`.
   - Exact order-statistic quantile `exact_quantile_index(n_cal, alpha)` using `decimal.Decimal` (`ROUND_CEILING`).
   - Stratum thresholds: `min_stratum_size = 15` on `D_test` (`n_test=1000`), `inner_min_stratum = 10` on `D_tune` inner splits (`n_half=250`), with pooled `|C|>=2` tail fallback inside inner tuning matching Round 03/04.
   - Hyperparameter grids (tuned strictly inside `D_tune` via 5 inner splits; all auxiliary stats `R_ref, h_mean, h_std` fitted on `ic_idx` inside inner splits and frozen on `D_tune`):
     - `RAPS`: `k_reg in [1, 2, 5, 10]`, `lam in [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]`
     - `SAPS` & `MEA-SAPS` & `RC-SAPS` & `RC-MEA-SAPS`: `lam in [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50]`
     - `kappa in [0.0, 0.25, 0.50, 0.75, 1.00]`
     - `beta in [0.0, 0.25, 0.50, 0.75]`, `gamma in [0.0, 0.25, 0.50, 0.75]` (staged search: Stage 1 searches `(lam, kappa)`, Stage 2 refines `(beta, gamma)` + local 3-point `lam` neighborhood, always retaining Stage 1 floor)
     - `ConfTS` temperature grid: `temp in [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 1.8, 2.2, 2.6, 3.0]`
   - **CRITICAL AUDIT INVARIANT (Round 04 `[B1]`)**: For ALL methods (including `ConfTS-SAPS` and `ConfTS-RC-MEA-SAPS`), compute `wccg_conf`, `highconf_singleton_rate` (`raw_p1 > 0.99`), `highconf_forced_ge2`, and `highconf90_singleton_rate` (`raw_p1 > 0.90`) strictly against **unmodified `T=1.0` `raw_p1`**, NEVER temperature-scaled `p1_ts`! Assert `hc_sing + hc_ge2 + hc_empty == 1.0` to `1e-12`.

6. **Additional Cross-SNR Acoustic Shift Experiment (`results/tables/speech_asr_cross_snr_shift.csv`)**:
   - Calibrate each method's hyperparameters & conformal quantile $\hat{q}_{1-\alpha}$ strictly on `whisper_base_clean` (`D_tune / D_cal` for each seed `42..51`), then evaluate on `D_test` of `whisper_base_clean`, `whisper_base_snr10`, and `whisper_base_snr5` at $\alpha = 0.10$ and $\alpha = 0.05$. Record `coverage_mean/std`, `apss_mean/std`, `vocab_pruning_pct_mean`, `median_size_mean`, `p90_size_mean`, `singleton_rate_mean`, `escv_mean`.

---

## 2. Deliverables Required from Helium

1. **Code Modules**:
   - `src/data/speech_asr_loader.py`
   - `src/conformal/large_vocab_solver.py`
   - `src/experiments/run_round5_speech_asr.py`
   - `src/visualization/plot_round5_speech.py`
   - Unit test additions in `tests/test_conformal.py`
2. **Data Tables (`results/tables/`)**:
   - `speech_asr_model_stats.csv` (`setting_key, display_name, model_id, snr_db, n_utterances, vocab_size, top1_acc, top5_acc, ece, nll, mean_norm_entropy, pct_p1_gt_99, pct_p1_gt_90`)
   - `speech_asr_extension_summary.csv` (72 rows: 4 settings $\times$ 2 alphas $\times$ 9 methods; must include `coverage_mean/std, apss_mean/std, vocab_pruning_pct_mean, median_size_mean, p90_size_mean, empty_rate_mean/std, escv_mean/std, escv_weighted_mean/std, sscv_mean/std, wccg_conf_mean/std, singleton_rate_mean/std, highconf_singleton_rate_mean/std, highconf_forced_ge2_mean/std, highconf90_singleton_rate_mean/std, best_temp_mean, best_kappa_mean, n_seeds`)
   - `speech_asr_wilcoxon.csv` (paired two-sided Wilcoxon signed-rank tests vs. `SAPS` and `APS` across 10 seeds)
   - `speech_asr_cross_snr_shift.csv` (Clean-calibrated $\to$ Clean / SNR 10dB / SNR 5dB)
3. **Publication Figure (`results/figures/`)**:
   - `fig6_speech_asr_extension.png` (300 DPI) & `fig6_speech_asr_extension.pdf` (vector):
     - Panel `(a)`: Log-scale Dynamic Candidate Tree Width (`APSS`, out of $K = 51{,}864$ tokens) across all 4 speech settings (`Whisper-Tiny Clean`, `Whisper-Base Clean`, `SNR 10dB`, `SNR 5dB`) at $\alpha = 0.10$ with annotated vocabulary pruning percentages (`>99.9%`).
     - Panel `(b)`: `APSS` vs. `ESCV` trade-off across methods on `Whisper-Base` (`Clean`, `SNR 10dB`, `SNR 5dB`) at $\alpha = 0.05$ and $\alpha = 0.10$.
     - Panel `(c)`: Clean-calibrated $\to$ Noisy-tested acoustic shift (`Clean -> 10dB -> 5dB`): empirical token coverage vs. dynamic candidate tree width (`APSS`) and singleton linear-step rate.
     - Use clean colorblind-safe Okabe-Ito palette, crisp annotations, zero overlapping labels, publication typography matching `fig1..fig7`.
4. **Structured Feedback**:
   - `task_books/feedback_round_05.json` following `task_book_schema.md` (with `round: 5`, `status: "completed"`, `unit_test_summary`, `artifacts_produced`, `key_metrics`, `anomalies_or_notes`).
5. **Verification Commands (must ALL pass before reporting back)**:
   - `pytest` (`0 failed`, including exact parity test for `large_vocab_solver`)
   - Check zero NaN/Inf in all 4 Round 05 CSVs and finite-sample coverage bounds (`coverage_mean >= 1 - alpha - 0.025`) on all 72 matched-condition rows in `speech_asr_extension_summary.csv`.
