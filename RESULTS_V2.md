# 修改后的主实验结果（v2 及 5 种子汇总）

针对 [DIAGNOSIS.md](DIAGNOSIS.md) 中定位的问题修改代码，完成了 v2 单次/5 种子 Firefly 实验、固定 α（21 dB）对照实验，以及 Flip Sample 与 NOIZEUS HPF/Echo 的专项查证。

## 0. 目录与对外口径索引

项目现有多组结果，统一按以下口径使用：

| 路径 | 协议与定位 | 说明 |
|---|---|---|
| `results/primary/` | **原始 v1 基线**（种子 37032，帧重选，8→4→8 重采样，2 通道校准） | 保持原样未改动；`results/primary/report.txt` 已加注仅对应 v1 |
| `results/v2_firefly/` | v2 Firefly 单种子（37032，存储为主 + 重选并列，扩展校准攻击） | 5 种子中的第 1 组 |
| `results/v2_firefly_multiseed/seeds/` | v2 Firefly 额外 4 个独立种子（37033–37036） | 与 `v2_firefly` 组成 5 种子集合 |
| `results/v2_firefly_multiseed/` | **v2 Firefly 5 种子汇总（推荐主参考）** | 含 `summary_5seeds.csv` 与 `report.txt` |
| `results/v2_fixed_snr21/` | **固定 α 对照**（目标嵌入 SNR 21 dB，上限 α=0.1） | 验证 Table 3 与大 α 下的 BER |
| `results/table3_lpf_supplement/` | Table 3 D 项 8→16→8 kHz 补充实验 | 仅作补充说明 |
| `backup_v1/fireflywm/` | v1 原始代码备份 | 便于回退对比 |
| `diagnostics/` | 诊断与汇总脚本（`diag_speech.py`、`diag_music.py`、`diag_hpf_echo.py`、`aggregate_multiseed.py`） | 可复现所有诊断表 |

---

## 1. 代码改动

| 文件 | 改动 | 对应问题 |
|---|---|---|
| `fireflywm/benchmark.py` | 默认使用存储的帧位置检测（`--selection stored`）；每次同时输出重选结果 `reselect_ber` 并写入 Table 4/5/6 | 帧重选失同步 |
| `fireflywm/benchmark.py` | Firefly 校准扩展攻击：语音（干净、AWGN 20 dB、HPF 50 Hz、重量化、抖动、Echo 50 ms）；音乐（干净、AddNoise 300、Zero Cross 1000、RC Highpass、Smooth 片段） | Firefly 校准 BER 恒为 0、α 落至下限 |
| `fireflywm/benchmark.py` | 新增 `--alpha-mode snr --target-snr 21`（固定嵌入 SNR，α 上限 0.1） | Table 3 隐含的嵌入强度对照 |
| `fireflywm/audio.py` | NOIZEUS 重采样改为 8→16→8 kHz | 8→4→8 kHz 损失高频导致 SNR 偏低 |
| `fireflywm/audio.py` | 音乐新增补充行：`A2`（`BitChanger 1 99.99`）与 `O2`（`ZeroCross 300`） | Flip Sample 映射、Zero Cross 阈值敏感性 |
| `fireflywm/cli.py` | `extract` 默认 `--selection stored` | 与 benchmark 保持一致 |

运行命令（从项目目录，使用 conda 环境 `audio-reproduction`，必须限制 BLAS 线程以避免约 60 倍的多进程线程超订减速）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m fireflywm.benchmark --workers 7 --seed 37032 --output results/v2_firefly
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m fireflywm.benchmark --workers 7 --alpha-mode snr --target-snr 21 --output results/v2_fixed_snr21
```

---

## 2. 5 种子 Firefly 汇总（种子 37032–37036）

共运行 5 种子 × 85 流 = 425 次流评估、6,600 次攻击试验。

### 2.1 校准稳定性（5 种子均值 ± 种子间 SD）

| 数据集 | 流数 | 落在 α 下限（0.0001）流数 | 平均 α | 平均干净 SNR | 原始音频密钥控制失败数 |
|---|---|---|---|---|---|
| NOIZEUS | 30 | 26.4 ± 0.5 | 0.00045 ± 0.00022 | 67.03 ± 0.76 dB | 0.0 ± 0.0 |
| LibriSpeech | 20 | 19.6 ± 0.5 | 0.00014 ± 0.00005 | 79.31 ± 0.71 dB | 0.0 ± 0.0 |
| TIMIT | 20 | 18.8 ± 0.8 | 0.00012 ± 0.00004 | 61.80 ± 0.68 dB | 0.0 ± 0.0 |
| MUSDB18 | 15 | 7.0 ± 0.0 | 0.01547 ± 0.00008 | 75.74 ± 0.05 dB | 2.0 ± 0.0 |

- 音乐中固定的 8/15 个流在全部 5 个种子下都脱离了 α 下限；语音仍有约 92% 的流落在下限。
- 密钥泄露控制依然成立：70/70 语音原始音频在所有种子下均可直接恢复全部 150 比特。

### 2.2 BER 汇总：哪些差异是稳定现象，哪些是随机波动

排除补充行 A2/O2，5 种子均值为 0% 的条件数：
- **存储模式（主列）：** NOIZEUS 12/13、LibriSpeech 13/14、TIMIT 12/14、MUSDB18 15/16。
- **重选模式：** NOIZEUS 8/13、LibriSpeech 10/14、TIMIT 8/14、MUSDB18 12/16。

全部非零条件（5 种子均值 ± 种子间 SD，%）：

| 数据集 | 攻击 | 论文 | v1 `primary`（重选） | v2 Firefly 5 种子（存储） | v2 Firefly 5 种子（重选） | v2 固定 α 21 dB（存储 / 重选） |
|---|---|---|---|---|---|---|
| NOIZEUS | C HPF 50 Hz | 0.40 ± 2.19 | 0.22 | 0.00 ± 0.00 | 0.05 ± 0.07 | 0 / 0.33（`filtfilt` 0 / 0.20） |
| NOIZEUS | L 抖动 | 0.73 ± 2.80 | 0.67 | **0.77 ± 0.49**（单次 0.00–1.36） | **0.69 ± 0.38** | 0 / 0 |
| NOIZEUS | M Echo 50 ms | 0.84 ± 3.22 | 0.00 | 0.00 ± 0.00 | 0.06 ± 0.13 | 0 / 0 |
| LibriSpeech | C HPF 50 Hz | 0 | 0.70 | 0.00 ± 0.00 | 0.71 ± 0.01 | 0 / 0.83 |
| LibriSpeech | L 抖动 | 0 | 0.00 | 0.39 ± 0.23 | 0.53 ± 0.44 | 0 / 0.67 |
| TIMIT | B 重量化 | 0 | 1.40 | 0.11 ± 0.25（4/5 种子为 0） | 1.41 ± 0.03 | 0 / 1.37 |
| TIMIT | L 抖动 | 0 | 0.00 | 0.05 ± 0.06 | 0.09 ± 0.11 | 0 / 0 |
| MUSDB18 | A Flip Sample | 0 | 3.51 | **2.76 ± 0.00** | **4.36 ± 0.02** | 2.62 / 4.89 |
| MUSDB18 | A2 BitChanger | — | 未测 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0 / 0 |
| MUSDB18 | H RC Highpass | 0 | 2.31 | 0.00 ± 0.00 | 1.96 ± 0.00 | 0 / 0 |
| MUSDB18 | J Smooth 1 | 0 | 1.29 | 0.00 ± 0.00 | 1.29 ± 0.00 | 0 / 0.89 |
| MUSDB18 | O Zero Cross 1000 | 0 | 13.69 | 0.00 ± 0.00 | 2.36 ± 0.00 | 0 / 0 |
| MUSDB18 | O2 Zero Cross 300 | — | 未测 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0 / 0 |

结论：
- **NOIZEUS 抖动：** 5 种子均值 0.77%（存储）/ 0.69%（重选）稳定落在论文 0.73% 附近，但单种子受抖动随机性与 BCH 46 比特悬崖影响波动较大（0.00%–1.36%）。
- **LibriSpeech 抖动：** 在 Firefly α 下稳定存在小幅非零（0.39 ± 0.23%），固定 α 21 dB 存储模式下为 0%。
- **MUSDB18 除 Flip Sample 外全部 15/16 项：** 存储模式下 5 种子全为 `0.00 ± 0.00%`（NC = 1.000）；`RC Highpass`、`Smooth 1`、`Zero Cross 1000` 在重选模式下则确定性非零。

---

## 3. 遗留差异专项查证

### 3.1 MUSDB18 Flip Sample（Attack A）

1. **文献与官方工具核查：**
   - 官方 StirMark for Audio（Steinebach / Petitcolas / Lang，参考文献 [42]，以及本环境实测 `smfa2` v1.3.2 `-h --FlippSample`）中，`FlippSample` 明确定义为**周期性样本块交换**：每 `Period`（默认 10000）个样本，将长度为 `FlippCount`（默认 2000）的样本块与距离 `FlippDist`（默认 6000）处的样本块互换（即交换 `[0, 2000)` 与 `[6000, 8000) mod 10000`，覆盖 40% 音频）。
   - 论文 Table 2 把 Flip Sample 描述为 *"Induce bit-level distortion by flipping selected bits of audio samples"*，该描述实际对应 StirMark 的 **`BitChanger`**（`--BitChanger <number> <threshold>`），而不是 `FlippSample`。Table 2 中类似文字偏差还有 `RC Highpass` / `RC Lowpass` 的滤除频段写反，以及 `AddBrumm 10100` 的参数描述混淆。
2. **失败机理定位：**
   - 实测 15 条 MUSDB18 音轨的嵌入位置与交换区间重叠率：所有存储模式下 `BER > 0` 的 5 条音轨（`Juliet's Rescue vocals`、`Little Chicago vocals`、`Secretariat drums/bass/vocals`）嵌入的 20 ms 窗口都有 **79.1%–100.0%** 落入交换区间。
   - 这些独立分轨（人声、鼓、贝斯）包含大量静音段；当有声嵌入帧被 6000 样本（约 136 ms）外的静音段替换后，4×4 矩阵奇异值变为 `[0, 0, 0, 0]`，连依赖密钥的 Eq. 25 也无法恢复比特，加大 α 无效。
3. **结论：**
   - 按官方 StirMark `FlippSample (10000, 2000, 6000)`，论文的 0 BER **无法复现**（5 种子确定性为 `2.76 ± 0.00%` 存储 / `4.36 ± 0.02%` 重选），记为复现失败。
   - 若按论文 Table 2 文字采用 `BitChanger`（补充行 `A2`），5 种子均为 `0.00 ± 0.00%`。

### 3.2 NOIZEUS HPF（50 Hz）与 Echo（50 ms, 5%）敏感性分析

脚本：`diagnostics/diag_hpf_echo.py`（在 Firefly v2 与固定 SNR 21 dB 两种 α 下遍历 11 种 HPF 变体与 8 种 Echo 变体）。

1. **Table 3 HPF SNR 差异已解决（零相位 `filtfilt`）：**
   - 原实现采用因果二阶 Butterworth（`sosfilt`），通带相位偏移造成大量时域 MSE，使 21 dB 嵌入强度下的 SNR 掉到 **15.93 dB**（论文 **20.55 dB**）。
   - 改为 MATLAB 音频处理常用的**零相位二阶 Butterworth（`filtfilt`）**后，21 dB 嵌入强度下的 SNR 升至 **21.09 dB**（若嵌入强度取 Table 3 反推的 ~20.6 dB 则几乎完全重合 20.55 dB；攻击自身相对带水印信号的 SNR 为 40.51 dB）。
   - 至此 Table 3 所有可实现的 7 项在 21 dB 嵌入强度下均与论文吻合：

| 攻击 | 论文 | v1 `primary` | v2 Firefly（5 种子） | v2 固定 α 21 dB |
|---|---|---|---|---|
| A 重采样 | 21.13 | 14.47 | 61.16 ± 0.62 | **21.32** |
| B 重量化 | 20.28 | 26.79 | 26.78 ± 0.04 | **19.97** |
| C HPF 50 Hz（因果 / `filtfilt`） | 20.55 | 17.60 | 17.60 ± 0.01 | 15.93 / **21.09** |
| D LPF 4 kHz | 20.64 | 无法实现 | 无法实现 | 无法实现（空操作≈21.00） |
| H AWGN 30 dB | 20.00 | 29.94 | 29.93 ± 0.07 | **20.47** |
| I AWGN 20 dB | 17.16 | 19.99 | 19.99 ± 0.01 | **17.44** |
| J MP3 64k | 20.04 | 25.56 | 25.55 ± 0.03 | **20.39** |
| K MP3 128k | 20.05 | 26.00 | 25.99 ± 0.03 | **20.38** |

2. **Table 4 NOIZEUS HPF 与 Echo 非零 BER 的机理（BCH 46 比特悬崖 + 帧重选）：**
   - 论文 Table 4 的三个 NOIZEUS 非零值在 30 个文件样本量下，均对应**极少数文件越过 BCH(511, 175) 的 46 比特纠错上限**后约 11–13% BER 的跳变：
     - HPF `0.40 ± 2.19%`：恰好等于 1/30 文件 BER = 12.0%（18/150 比特），样本 SD = $12/\sqrt{30} = 2.191\%$。
     - Jitter `0.73 ± 2.80%`：约 2/30 文件各自约 11% BER。
     - Echo 50 ms `0.84 ± 3.22%`：约 2/30 文件各自约 12.6% BER。
   - **HPF 实测：** 存储模式下所有 Butterworth/RC 变体 BER 均为 `0.00%`；重选模式 + 21 dB 嵌入下，`butter2_filtfilt_50Hz` 为 `0.20 ± 1.10%`（1/30 文件 BCH 失败），`butter2_causal_50Hz` 为 `0.33 ± 1.83%`（1/30 文件 BCH 失败），量级与论文 `0.40 ± 2.19%` 一致。
   - **Echo 50 ms 实测：** 存储模式下全部 8 种变体（含归一化 FIR、IIR 反馈、循环移位，甚至 50% 衰减）BER 均为 `0.00%`。但在重选模式 + 21 dB 嵌入下，标准 `fir_50ms_5pct` 中 `sp08.wav` 的原始误码已达 **44/46**（匹配槽 0/43，距 BCH 失败仅差 2 比特）；在 5 种子 Firefly 重选模式下也确实偶发失败（`0.06 ± 0.13%`），增强衰减（20% / 50%）时重选 BER 立即跳升至 `0.24%–0.42%`。说明论文的 `0.84%` 并非攻击定义截然不同，而是帧重选模式下个别音频正好跨过了 46 比特 BCH 悬崖，对 MATLAB/Python 数值细节与每文件 α 高度敏感。

---

## 4. 仍未解决的问题与局限

1. **Firefly α 仍大多落在下限（约 92% 语音流），** 因此 Firefly 本身仍未复现论文隐含的 ~21 dB 嵌入强度；固定 α 版本对 Table 3 有反推循环论证成分。若要进一步排查，需测试“攻击后计算 SNR”或实现 Appendix C 双域相关检测。
2. **检测密钥泄露问题未变：** 论文 Eq. 25 依赖保存的 `U1`、`V1`，70/70 语音原始音频可直接恢复水印，因此“BER = 0”本身不足以证明水印波形抗攻击。
3. **校准与评估攻击重叠：** v2 Firefly 校准集包含部分评估攻击，存在测试集调参效应（与论文流程描述一致，但会乐观化 BER）。
4. **未定细节：** LibriSpeech、TIMIT、MUSDB18 录音 ID 论文未提供，仍为固定种子抽样；Appendix C 双域检测与 Table 5/7 对比方法未实现。
