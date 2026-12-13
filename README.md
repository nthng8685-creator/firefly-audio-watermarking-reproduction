# Audio Watermarking Paper Reproduction (`fireflywm`)

Independent reproduction and critical analysis of:
> Anirudh D. Pai, Aniruddha Kanhe, Suresh Balanethiram, Lakshmi Sutha Kumar,  
> **"Robust Frequency Domain Audio Watermarking based on Firefly Algorithm"**,  
> *Circuits, Systems, and Signal Processing* (2026), DOI: `10.1007/s00034-026-03703-2`

📖 **完整课程复现报告请阅读**：[`FINAL_REPORT.md`](FINAL_REPORT.md)  
🔎 **详细诊断与实验对照**：[`DIAGNOSIS.md`](DIAGNOSIS.md) · [`RESULTS_V2.md`](RESULTS_V2.md)

---

## Key Findings at a Glance

1. **Full Pipeline Reproduced**: Implemented 10 ms Hamming framing with STE/ZCC voiced selection, 16-point DCT-DHT-SVD embedding/extraction (Eq. 1–26), systematic **BCH(511, 175)** ($t=46$) coding, Firefly optimization, and evaluation across **NOIZEUS** (30), **LibriSpeech** (20), **TIMIT** (20), and **MUSDB18** (3 songs × 5 stems = 15 streams) using official **StirMark for Audio 1.3.2 (`smfa2`)**.
2. **5-Seed Robustness (`results/v2_firefly_multiseed/`)**: Across 5 independent seeds (6,600 trials), stored-offset detection reproduces 0% BER / 1.00 NC in **12/13** NOIZEUS, **13/14** LibriSpeech, **12/14** TIMIT, and **15/16** MUSDB18 conditions (NOIZEUS jitter: `0.77 ± 0.49%` vs. paper `0.73%`).
3. **Root Causes of Discrepancies Resolved**:
   - **Table 3 SNR**: Firefly collapses $\alpha \to 0.0001$ under both clean-SNR and post-attack-SNR readings of Section 3.1.1; fixing embedding SNR to the Table 3-implied **21 dB** with 8→16→8 kHz resampling and zero-phase `filtfilt` HPF aligns all 7 measurable Table 3 entries with the paper.
   - **MUSDB18 `Flip Sample`**: Official StirMark `FlippSample (10000, 2000, 6000)` periodically swaps 2,000-sample blocks (replacing active frames in isolated stems with silent stretches → `2.76 ± 0.00%` BER, not reproducible as 0%). Paper Table 2's text instead describes `BitChanger`, which yields `0.00%` BER.
   - **NOIZEUS HPF & Echo**: Explained by frame reselection pushing 1–2/30 files across the sharp 46-bit BCH error cliff.
4. **Critical Methodological Flaw (SVD Key Leakage)**: Controlled experiments confirm that Section 3.2 Eq. 25 (`U1 * S_vn * V1^T`) suffers from classic SVD false-positive key leakage—recovering all 150 watermark bits from **85/85 unwatermarked original audio streams** (v1) and from **52/85 audio-free synthetic `[4,3,2,1]` spectra**.

---

## Repository Structure

```text
.
├── FINAL_REPORT.md                 # 课程最终复现与分析报告（含 4 张结果与机理图）
├── DIAGNOSIS.md                    # 首轮差异根因诊断报告
├── RESULTS_V2.md                   # v2 代码改动与 5 种子汇总对照
├── environment.yml                 # Conda 环境定义 (Python 3.12, NumPy, SciPy)
├── assets/watermark.txt            # 由论文 Fig. 4 重建的 15×10 二值水印 (150 bits)
├── fireflywm/                      # 核心实现包
│   ├── transforms.py               # 16 点正交 DCT-II 与 DHT 组合变换
│   ├── bch.py                      # 系统码 BCH(511, 175), t=46 编解码器
│   ├── watermark.py                # 帧筛选、SVD 嵌入/提取、Firefly 优化、指标
│   ├── audio.py                    # 语音攻击与 StirMark for Audio 1.3.2 调用接口
│   ├── benchmark.py                # Table 1–7 完整基准评测 runner
│   ├── cli.py                      # 单文件嵌入/提取命令行工具
│   └── table3_lpf.py               # Table 3 D 项 8→16→8 kHz 低通补充实验
├── tests/test_core.py              # 核心模块与端到端 CLI 单元测试 (8 tests)
├── diagnostics/                    # 诊断、多种子汇总与出图脚本
│   ├── diag_speech.py              # 语音固定 α 诊断
│   ├── diag_music.py               # 音乐固定 α 与 StirMark 参数变体诊断
│   ├── diag_hpf_echo.py            # NOIZEUS HPF / Echo 变体敏感性分析
│   ├── diag_post_attack_snr.py     # Section 3.1.1 攻击后 SNR 目标函数验证
│   ├── aggregate_multiseed.py      # 5 种子结果统计汇总
│   └── generate_figures.py         # 生成 figures/ 下 4 张 SVG + PNG 图表
├── figures/                        # 报告配图 (fig1–fig4, SVG + PNG)
├── data/                           # 音频数据与 manifest.csv (85 条音频流)
├── results/
│   ├── primary/                    # v1 原始基线结果 (seed 37032, 帧重选)
│   ├── v2_firefly/                 # v2 Firefly 单种子 (seed 37032)
│   ├── v2_firefly_multiseed/       # v2 Firefly 5 种子汇总 (seeds 37032–37036, 主参考)
│   ├── v2_fixed_snr21/             # 固定嵌入 SNR=21 dB 对照结果
│   ├── table3_lpf_supplement/      # Table 3 D 项补充结果
│   └── example/                    # 单文件嵌入/提取输出示例
└── backup_v1/                      # v1 原始代码备份
```

---

## Quick Start & Reproducibility

### 1. Environment Setup
System requirements: `conda`, `ffmpeg`/`ffprobe` (with `libmp3lame`), and ImageMagick (`magick`, only for regenerating PNG figures).

```bash
conda env create -f environment.yml
conda run -n audio-reproduction python fetch_stirmark.py
```

### 2. Run Core Unit Tests (~2 seconds)
Verifies DCT-DHT numerical invertibility (`<1e-12`), BCH(511, 175) 46-bit error correction, key-leakage controls, and end-to-end CLI roundtrip:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  conda run -n audio-reproduction python -m unittest discover -s tests -v
```

### 3. Single-File Watermark Demo (CLI)
```bash
conda run -n audio-reproduction python -m fireflywm.cli embed \
  data/noizeus/sp01.wav /tmp/sp01_wm.wav --key /tmp/sp01_key.npz --alpha 0.01

conda run -n audio-reproduction python -m fireflywm.cli extract \
  /tmp/sp01_wm.wav /tmp/extracted.txt --key /tmp/sp01_key.npz
```

### 4. Re-run Full Benchmark (~5 min per seed on 7 workers)
> **Important:** Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` to prevent BLAS thread oversubscription across worker processes.

```bash
# v2 Firefly mode (stored primary + reselect diagnostic)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  conda run --no-capture-output -n audio-reproduction \
  python -m fireflywm.benchmark --workers 7 --seed 37032 --output results/v2_firefly

# Fixed embedding SNR = 21 dB control
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  conda run --no-capture-output -n audio-reproduction \
  python -m fireflywm.benchmark --workers 7 --alpha-mode snr --target-snr 21 --output results/v2_fixed_snr21
```

### 5. Re-aggregate 5-Seed Stats & Regenerate Figures
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  conda run -n audio-reproduction python diagnostics/aggregate_multiseed.py

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  conda run -n audio-reproduction python diagnostics/generate_figures.py
```
