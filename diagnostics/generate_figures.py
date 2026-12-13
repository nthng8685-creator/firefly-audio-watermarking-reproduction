"""Generate 4 publication-quality SVG + PNG figures for the course reproduction report."""
import csv
import math
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

ROOT = Path("/home/fengyixiao/My/Codex/audio_reproduction")
sys.path.insert(0, str(ROOT))
from fireflywm import audio as A, bch, watermark as W

FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
FONT = "Noto Sans CJK SC, DejaVu Sans, sans-serif"
SMFA = "/home/fengyixiao/miniconda3/envs/audio-reproduction/bin/smfa2"


def save_svg_and_png(name, svg_text, density=220):
    svg_path = FIG_DIR / f"{name}.svg"
    png_path = FIG_DIR / f"{name}.png"
    svg_path.write_text(svg_text, encoding="utf-8")
    subprocess.run(
        ["magick", "-density", str(density), "-background", "white",
         str(svg_path), "-flatten", str(png_path)],
        check=True,
    )
    print(f"Generated {svg_path.name} & {png_path.name}")


def txt(x, y, s, size=12, weight="normal", fill="#1f2937", anchor="start", extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {extra}>{escape(str(s))}</text>')


# ==============================================================================
# Figure 1: Watermark 15x10 extraction gallery & SVD key-leakage demonstration
# ==============================================================================
def make_fig1():
    payload = tuple(map(int, "".join((ROOT / "assets/watermark.txt").read_text().split())))
    # Compute real extractions
    cover_sp = A.read_channel(ROOT / "data/noizeus/sp01.wav", 0)
    plan_sp = W.prepare(cover_sp, 8000, "speech", payload)
    marked_sp, key_sp = W.embed(plan_sp, 0.0001)

    det_clean = W.extract(marked_sp, key_sp, "stored", "block")
    det_awgn = W.extract(A.speech_attack("I", marked_sp, 8000, 12345), key_sp, "stored", "block")
    det_cover = W.extract(cover_sp, key_sp, "stored", "block")
    syn_spec = np.tile((4.0, 3.0, 2.0, 1.0), (len(key_sp.offsets), 1))
    syn_payload, _, _ = W.decode_singular_values(key_sp, syn_spec, "block")

    # Failing case: MUSDB18 Secretariat bass stem under official FlippSample (using v2_firefly alpha)
    cal_m = {(r["file"], r["stem"]): float(r["alpha"])
             for r in csv.DictReader((ROOT / "results/v2_firefly/calibration.csv").open())
             if r["dataset"] == "musdb18"}
    alpha_bass = cal_m[("data/musdb18/Secretariat - Borderline.stem.mp4", "bass")]
    stereo = A.read_stereo(ROOT / "data/musdb18/Secretariat - Borderline.stem.mp4", 2)  # bass
    plan_m = W.prepare(stereo[:, 0], 44100, "music", payload)
    marked_m, key_m = W.embed(plan_m, alpha_bass)
    att_flip = A.stirmark("A", A.stereo_pcm(marked_m, stereo[:, 1]), SMFA)
    det_flip = W.extract(att_flip, key_m, "stored", "block")

    panels = [
        ("1. 原始水印 (15×10)", "150 bits (重建自 Fig. 4)", payload, "#2E4762", False),
        ("2. 无攻击提取 (sp01)", f"BER={W.ber(payload, det_clean.payload)*100:.1f}%, NC={W.correlation(payload, det_clean.payload):.2f}", det_clean.payload, "#2F7A6E", False),
        ("3. AWGN 20 dB (sp01)", f"BER={W.ber(payload, det_awgn.payload)*100:.1f}%, NC={W.correlation(payload, det_awgn.payload):.2f}", det_awgn.payload, "#2F7A6E", False),
        ("4. 失败案例：FlippSample", f"Secretariat-bass | BER={W.ber(payload, det_flip.payload)*100:.1f}%, NC={W.correlation(payload, det_flip.payload):.2f}", det_flip.payload, "#B04148", True),
        ("5. 对照1：未嵌水印原音频+密钥", f"BER={W.ber(payload, det_cover.payload)*100:.1f}% (85/85 流完全恢复!)", det_cover.payload, "#A66B21", False),
        ("6. 对照2：无音频[4,3,2,1]+密钥", f"BER={W.ber(payload, syn_payload)*100:.1f}% (52/85 流完全恢复!)", syn_payload, "#A66B21", False),
    ]

    W_svg, H_svg = 960, 520
    elems = [
        f'<rect width="{W_svg}" height="{H_svg}" fill="#ffffff"/>',
        txt(W_svg / 2, 34, "图 1  水印提取效果与 SVD 密钥泄露对照实验（15×10 二值水印）", 17, "bold", "#162032", "middle"),
        txt(W_svg / 2, 56, "深蓝像素 = 正确恢复的 1 比特；玫红像素 = 提取错误；暖金卡片为密钥泄露对照（证明 Eq. 25 无需有效音频波形即可提取水印）", 11.5, "normal", "#5A6779", "middle"),
    ]

    cell = 13
    gw, gh = 15 * cell, 10 * cell  # 195 x 130
    cols_x = [60, 382, 704]
    rows_y = [92, 305]

    for idx, (title, sub, bits, accent, highlight_err) in enumerate(panels):
        col, row = idx % 3, idx // 3
        x0, y0 = cols_x[col], rows_y[row]
        # Card background
        card_styles = {
            "#A66B21": ("#FCF8EF", "#E5CCA0"),
            "#B04148": ("#FDF4F5", "#E7BCC0"),
            "#2F7A6E": ("#F3FAF8", "#B7DDD6"),
            "#2E4762": ("#F7F9FC", "#D7E0EA"),
        }
        bg, border = card_styles[accent]
        elems.append(f'<rect x="{x0 - 20}" y="{y0 - 16}" width="{gw + 40}" height="{gh + 66}" rx="10" fill="{bg}" stroke="{border}" stroke-width="1.4"/>')
        elems.append(txt(x0 + gw / 2, y0 + 2, title, 12.5, "bold", accent, "middle"))
        elems.append(txt(x0 + gw / 2, y0 + 19, sub, 10.5, "normal", "#526071", "middle"))
        gy = y0 + 28
        for r in range(10):
            for c in range(15):
                b = bits[r * 15 + c]
                exp_b = payload[r * 15 + c]
                err = highlight_err and (b != exp_b)
                if err:
                    fill = "#C95D63" if b == 1 else "#F5CFD2"
                    stroke = "#993B42" if b == 1 else "#B04B52"
                    sw = "0.6"
                else:
                    fill = "#2E4762" if b == 1 else "#FFFFFF"
                    stroke = "#E2E8F0" if b == 1 else "#E6ECF2"
                    sw = "0.5"
                elems.append(f'<rect x="{x0 + c*cell}" y="{gy + r*cell}" width="{cell-1}" height="{cell-1}" rx="1.6" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_svg}" height="{H_svg}" viewBox="0 0 {W_svg} {H_svg}">\n' + "\n".join(elems) + "\n</svg>"
    save_svg_and_png("fig1_watermark_key_leakage", svg)


# ==============================================================================
# Figure 2: Table 3 NOIZEUS SNR comparison (Paper vs v1 vs v2 Firefly vs v2 Fixed 21 dB + filtfilt)
# ==============================================================================
def make_fig2():
    attacks = ["A", "B", "C", "H", "I", "J", "K"]
    labels = {
        "A": "A 重采样",
        "B": "B 重量化",
        "C": "C HPF 50Hz",
        "H": "H AWGN 30dB",
        "I": "I AWGN 20dB",
        "J": "J MP3 64k",
        "K": "K MP3 128k",
    }
    paper = {"A": 21.13, "B": 20.28, "C": 20.55, "H": 20.00, "I": 17.16, "J": 20.04, "K": 20.05}
    v1 = {r["attack"]: float(r["measured_cover_to_attack_snr_db"])
          for r in csv.DictReader((ROOT / "results/primary/table3_noizeus_snr.csv").open()) if r["attack"] in attacks}
    v2_ff = {r["attack"]: float(r["cover_to_attack_snr_mean_db"])
             for r in csv.DictReader((ROOT / "results/v2_firefly_multiseed/summary_5seeds.csv").open())
             if r["dataset"] == "noizeus" and r["attack"] in attacks}
    v2_fix = {r["attack"]: float(r["measured_cover_to_attack_snr_db"])
              for r in csv.DictReader((ROOT / "results/v2_fixed_snr21/table3_noizeus_snr.csv").open()) if r["attack"] in attacks}
    filtfilt_c = 21.09  # From diagnostics/diag_hpf_echo.py (zero-phase Butterworth 50 Hz at 21 dB)

    W_svg, H_svg = 980, 480
    ml, mr, mt, mb = 72, 30, 88, 92
    pw, ph = W_svg - ml - mr, H_svg - mt - mb
    ymax = 68.0

    def y_of(v):
        return mt + ph * (1.0 - v / ymax)

    elems = [
        f'<rect width="{W_svg}" height="{H_svg}" fill="#ffffff"/>',
        txt(W_svg / 2, 32, "图 2  Table 3 NOIZEUS 攻击后 SNR 对比：α 下限坍缩、重采样与零相位滤波诊断", 16.5, "bold", "#162032", "middle"),
        txt(W_svg / 2, 54, "固定嵌入 SNR=21 dB + 8→16→8 重采样 + 零相位 HPF (filtfilt) 后，全部 7 项均与论文报告值高度吻合（D 项 4 kHz 位于 8 kHz 奈奎斯特处不可测）", 11, "normal", "#5A6779", "middle"),
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#FAFBFD" rx="3"/>',
    ]

    # Grid lines
    for yv in range(0, 65, 10):
        yy = y_of(yv)
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="#E6ECF2" stroke-width="0.9"/>')
        elems.append(txt(ml - 10, yy + 4, f"{yv}", 11, "normal", "#5A6779", "end"))
    elems.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#8A99AD" stroke-width="1.1"/>')
    elems.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#8A99AD" stroke-width="1.1"/>')
    elems.append(txt(22, mt + ph / 2, "SNR (dB)", 12.5, "bold", "#2D3748", "middle", f'transform="rotate(-90 22 {mt+ph/2:.1f})"'))

    series = [
        ("论文报告 (Table 3)", paper, "#355C7D"),
        ("初版基线 (α→1e-4, 8→4→8)", v1, "#C4CDD8"),
        ("改进协议 5种子 (8→16→8)", v2_ff, "#E2955A"),
        ("固定 21 dB 对照 (因果HPF)", v2_fix, "#4A9B8E"),
    ]

    n_g = len(attacks)
    g_w = pw / n_g
    bw = 21
    gap = 3
    total_bw = 4 * bw + 3 * gap

    for gi, att in enumerate(attacks):
        gx = ml + gi * g_w + (g_w - total_bw) / 2
        for si, (_, data, color) in enumerate(series):
            val = data[att]
            bx = gx + si * (bw + gap)
            by = y_of(val)
            bh = mt + ph - by
            elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{color}" rx="2.8"/>')
            elems.append(txt(bx + bw / 2, by - 4, f"{val:.1f}", 8.8, "normal", "#2D3748", "middle"))
        # Special marker on C for filtfilt zero-phase HPF (21.09 dB)
        if att == "C":
            bx_fix = gx + 3 * (bw + gap) + bw / 2
            yy_ff = y_of(filtfilt_c)
            elems.append(f'<polygon points="{bx_fix:.1f},{yy_ff-6:.1f} {bx_fix+6:.1f},{yy_ff:.1f} {bx_fix:.1f},{yy_ff+6:.1f} {bx_fix-6:.1f},{yy_ff:.1f}" fill="#C95D63" stroke="#ffffff" stroke-width="1"/>')
            elems.append(f'<line x1="{bx_fix:.1f}" y1="{yy_ff-7:.1f}" x2="{bx_fix:.1f}" y2="{yy_ff-34:.1f}" stroke="#C95D63" stroke-width="1" stroke-dasharray="2,2"/>')
            elems.append(f'<rect x="{bx_fix-62:.1f}" y="{yy_ff-54:.1f}" width="124" height="20" rx="4" fill="#FDF3F4" stroke="#EABCC0" stroke-width="1"/>')
            elems.append(txt(bx_fix, yy_ff - 40, "零相位 filtfilt: 21.1 dB", 9.8, "bold", "#C95D63", "middle"))
        elems.append(txt(ml + (gi + 0.5) * g_w, mt + ph + 22, labels[att], 11.5, "bold", "#2D3748", "middle"))

    # Legend
    ly = H_svg - 34
    lx_positions = [75, 240, 470, 695]
    for (name, _, color), lx in zip(series, lx_positions):
        elems.append(f'<rect x="{lx}" y="{ly-10}" width="14" height="12" fill="{color}" rx="2.8"/>')
        elems.append(txt(lx + 20, ly, name, 11, "normal", "#2D3748", "start"))
    # Diamond legend
    elems.append(f'<polygon points="75,{ly+13} 81,{ly+19} 75,{ly+25} 69,{ly+19}" fill="#C95D63"/>')
    elems.append(txt(88, ly + 23, "红菱形：C 项采用零相位 Butterworth (filtfilt) 后的 SNR = 21.09 dB（消除因果相位失真）", 10.5, "normal", "#B04148", "start"))

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_svg}" height="{H_svg}" viewBox="0 0 {W_svg} {H_svg}">\n' + "\n".join(elems) + "\n</svg>"
    save_svg_and_png("fig2_table3_snr", svg)


# ==============================================================================
# Figure 3: 5-seed Robustness BER comparison (Speech & Music, Stored vs Reselect)
# ==============================================================================
def make_fig3():
    ms = {(r["dataset"], r["attack"]): r
          for r in csv.DictReader((ROOT / "results/v2_firefly_multiseed/summary_5seeds.csv").open())}
    v1 = {(r["dataset"], r["attack"]): float(r["mean_ber_percent"])
          for r in csv.DictReader((ROOT / "results/primary/summary.csv").open()) if r["mean_ber_percent"]}

    speech_items = [
        ("noizeus", "C", "NOIZEUS HPF 50Hz", 0.40),
        ("noizeus", "L", "NOIZEUS 抖动", 0.73),
        ("noizeus", "M", "NOIZEUS Echo 50ms", 0.84),
        ("librispeech", "C", "LibriSpeech HPF", 0.0),
        ("librispeech", "L", "LibriSpeech 抖动", 0.0),
        ("timit", "B", "TIMIT 重量化", 0.0),
        ("timit", "L", "TIMIT 抖动", 0.0),
    ]
    music_items = [
        ("musdb18", "A", "A FlippSample", 0.0),
        ("musdb18", "A2", "对照 BitChanger", None),
        ("musdb18", "H", "H RC Highpass", 0.0),
        ("musdb18", "J", "J Smooth 1", 0.0),
        ("musdb18", "O", "O ZeroCross 1000", 0.0),
        ("musdb18", "O2", "对照 ZeroCross 300", None),
    ]

    W_svg, H_svg = 1040, 500
    elems = [
        f'<rect width="{W_svg}" height="{H_svg}" fill="#ffffff"/>',
        txt(W_svg / 2, 30, "图 3  关键非零攻击项 5 种子 BER 对比（存储帧位置 vs 重新选帧，误差棒为 5 种子间 ±SD）", 16, "bold", "#162032", "middle"),
        txt(W_svg / 2, 51, "未列出的其余语音与音乐攻击项在存储模式下 5 种子均为 0.00% BER（NOIZEUS 12/13、LibriSpeech 13/14、TIMIT 12/14、MUSDB18 15/16）", 11, "normal", "#5A6779", "middle"),
    ]

    def draw_panel(x0, y0, pw, ph, title, items, ymax):
        elems.append(txt(x0 + pw / 2, y0 - 12, title, 13.5, "bold", "#162032", "middle"))
        elems.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#FAFBFD" rx="3"/>')
        # Horizontal grid
        step = 0.5 if ymax <= 2.5 else 3.0
        yv = 0.0
        while yv <= ymax + 1e-6:
            yy = y0 + ph * (1 - yv / ymax)
            elems.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#E6ECF2" stroke-width="0.9"/>')
            elems.append(txt(x0 - 8, yy + 4, f"{yv:.1f}%", 10, "normal", "#5A6779", "end"))
            yv += step
        elems.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#8A99AD" stroke-width="1.1"/>')
        elems.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#8A99AD" stroke-width="1.1"/>')

        n = len(items)
        gw = pw / n
        bw = 11 if n == 7 else 13
        gap = 2
        tot = 4 * bw + 3 * gap
        colors = ["#355C7D", "#C4CDD8", "#E2955A", "#4A9B8E"]

        for i, (ds, att, lbl, p_val) in enumerate(items):
            r = ms[(ds, att)]
            vals = [
                (p_val, 0.0),
                (v1.get((ds, att)), 0.0),
                (float(r["reselect_ber_mean_percent"]), float(r["reselect_ber_sd_across_seeds"])),
                (float(r["stored_ber_mean_percent"]), float(r["stored_ber_sd_across_seeds"])),
            ]
            gx = x0 + i * gw + (gw - tot) / 2
            for si, (val, sd) in enumerate(vals):
                if val is None:
                    continue
                bx = gx + si * (bw + gap)
                by = y0 + ph * (1 - min(val, ymax) / ymax)
                bh = max(0.0, y0 + ph - by)
                if bh > 0.5:
                    elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{colors[si]}" rx="2.2"/>')
                else:
                    elems.append(f'<rect x="{bx:.1f}" y="{y0+ph-2:.1f}" width="{bw}" height="2" fill="{colors[si]}" opacity="0.72"/>')
                if sd > 0.01:
                    y_hi = y0 + ph * (1 - min(val + sd, ymax) / ymax)
                    y_lo = y0 + ph * (1 - max(val - sd, 0.0) / ymax)
                    cx = bx + bw / 2
                    elems.append(f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="#334155" stroke-width="1.1"/>')
                    elems.append(f'<line x1="{cx-3:.1f}" y1="{y_hi:.1f}" x2="{cx+3:.1f}" y2="{y_hi:.1f}" stroke="#334155" stroke-width="1.1"/>')
                    elems.append(f'<line x1="{cx-3:.1f}" y1="{y_lo:.1f}" x2="{cx+3:.1f}" y2="{y_lo:.1f}" stroke="#334155" stroke-width="1.1"/>')
                if val >= (0.35 if ymax <= 2.5 else 1.2):
                    extra_y = 9 if (ymax <= 2.5 and si == 2 and i in (3, 5)) else 0
                    label_y = (y0 + ph * (1 - min(val + sd, ymax) / ymax)) - 3 - extra_y
                    elems.append(txt(bx + bw / 2, label_y, f"{val:.2f}" if ymax <= 2.5 else f"{val:.1f}", 8.2, "normal", "#162032", "middle"))
            parts = lbl.split(" ", 1)
            lx = x0 + (i + 0.5) * gw
            elems.append(txt(lx, y0 + ph + 18, parts[0], 10, "bold", "#2D3748", "middle"))
            if len(parts) > 1:
                elems.append(txt(lx, y0 + ph + 32, parts[1], 9.5, "normal", "#5A6779", "middle"))

    draw_panel(62, 92, 465, 310, "(a) 语音数据集非零攻击项 (Table 4/5)", speech_items, 2.0)
    draw_panel(585, 92, 430, 310, "(b) MUSDB18 StirMark 关键攻击项 (Table 6/7)", music_items, 15.0)

    # Shared legend
    ly = H_svg - 26
    legend = [
        ("论文报告值", "#355C7D", 85),
        ("初版基线（帧重选，单种子）", "#C4CDD8", 225),
        ("改进协议 5种子（帧重选）", "#E2955A", 480),
        ("改进协议 5种子（存储帧位置）", "#4A9B8E", 725),
    ]
    for name, color, lx in legend:
        elems.append(f'<rect x="{lx}" y="{ly-10}" width="14" height="12" fill="{color}" rx="2.2"/>')
        elems.append(txt(lx + 20, ly, name, 11.5, "normal", "#2D3748", "start"))

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_svg}" height="{H_svg}" viewBox="0 0 {W_svg} {H_svg}">\n' + "\n".join(elems) + "\n</svg>"
    save_svg_and_png("fig3_robustness_ber", svg)


# ==============================================================================
# Figure 4: Mechanisms (Left: BCH 46-bit cliff on NOIZEUS; Right: FlippSample overlap vs BER)
# ==============================================================================
def make_fig4():
    payload = tuple(map(int, "".join((ROOT / "assets/watermark.txt").read_text().split())))
    expected = bch.encode(payload)
    items_n = [r for r in csv.DictReader((ROOT / "data/manifest.csv").open()) if r["dataset"] == "noizeus"]

    hpf_errs, echo_errs = [], []
    for item in items_n:
        cover = A.read_channel(ROOT / item["file"], 0)
        plan = W.prepare(cover, 8000, "speech", payload)
        ce, de = W.power(plan.samples), W.power(plan.delta.ravel())
        alpha = min(0.1, math.sqrt(ce / (de * 10 ** 2.1)))
        marked, key = W.embed(plan, alpha)
        for code, acc in [("C", hpf_errs), ("M", echo_errs)]:
            att = A.speech_attack(code, marked, 8000, 0)
            offs, win = W.frame_offsets(att, 8000, "speech")
            res = W.detect(att, key, offs, win, "block")
            acc.append((sum(a != b for a, b in zip(expected, res.raw)), Path(item["file"]).stem))
    hpf_errs.sort(reverse=True)
    echo_errs.sort(reverse=True)

    # Right panel: MUSDB18 FlippSample swap overlap vs stored BER
    rows_m = {(r["file"], r["stem"]): float(r["ber"]) * 100
              for r in csv.DictReader((ROOT / "results/v2_firefly/per_recording.csv").open())
              if r["dataset"] == "musdb18" and r["attack"] == "A"}
    items_m = [r for r in csv.DictReader((ROOT / "data/manifest.csv").open()) if r["dataset"] == "musdb18"]
    pts_m = []
    for item in items_m:
        cover = A.read_channel(ROOT / item["file"], int(item["stream"]))
        offs, _ = W.frame_offsets(cover, int(item["rate_hz"]), "music")
        s_idx = (offs[:, None] + np.arange(16)).ravel()
        mod = s_idx % 10000
        overlap = float(((mod < 2000) | ((mod >= 6000) & (mod < 8000))).mean() * 100)
        ber_sto = rows_m[(item["file"], item["stem"])]
        song_short = item["file"].split("/")[2].split(" - ")[0][:6]
        pts_m.append((overlap, ber_sto, item["stem"], f"{song_short}-{item['stem']}"))

    W_svg, H_svg = 1040, 480
    elems = [
        f'<rect width="{W_svg}" height="{H_svg}" fill="#ffffff"/>',
        txt(W_svg / 2, 30, "图 4  关键失败机理剖析：BCH(511, 175) 46 比特悬崖与 FlippSample 交换区重叠", 16, "bold", "#162032", "middle"),
        txt(W_svg / 2, 51, "左：NOIZEUS 帧重选下单个音频跨过 t=46 即触发约 12% BER 跳变；右：MUSDB18 独立分轨嵌入帧落入交换区并被静音段替换导致失败", 11, "normal", "#5A6779", "middle"),
    ]

    # --- Left Panel: Top-10 sorted raw bit errors (HPF vs Echo at 21 dB reselect) ---
    lx0, ly0, lpw, lph = 68, 92, 435, 310
    ymax_l = 60.0
    elems.append(txt(lx0 + lpw / 2, ly0 - 12, "(a) NOIZEUS 21 dB 帧重选 Top-10 原始误码数 (BCH 上限 t=46)", 12.5, "bold", "#162032", "middle"))
    elems.append(f'<rect x="{lx0}" y="{ly0}" width="{lpw}" height="{lph}" fill="#FAFBFD" rx="3"/>')
    for yv in range(0, 61, 10):
        yy = ly0 + lph * (1 - yv / ymax_l)
        elems.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lpw}" y2="{yy:.1f}" stroke="#E6ECF2" stroke-width="0.9"/>')
        elems.append(txt(lx0 - 8, yy + 4, str(yv), 10, "normal", "#5A6779", "end"))
    elems.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lph}" stroke="#8A99AD" stroke-width="1.1"/>')
    elems.append(f'<line x1="{lx0}" y1="{ly0+lph}" x2="{lx0+lpw}" y2="{ly0+lph}" stroke="#8A99AD" stroke-width="1.1"/>')
    elems.append(txt(20, ly0 + lph / 2, "原始误码数 (bits / 511)", 11.5, "bold", "#2D3748", "middle", f'transform="rotate(-90 20 {ly0+lph/2:.1f})"'))

    # Rose cliff line at t = 46
    y_cliff = ly0 + lph * (1 - 46 / ymax_l)
    elems.append(f'<rect x="{lx0}" y="{ly0}" width="{lpw}" height="{y_cliff-ly0:.1f}" fill="#FCECED" opacity="0.72"/>')
    elems.append(f'<line x1="{lx0}" y1="{y_cliff:.1f}" x2="{lx0+lpw}" y2="{y_cliff:.1f}" stroke="#C95D63" stroke-width="1.8" stroke-dasharray="6,4"/>')
    elems.append(txt(lx0 + lpw - 6, y_cliff - 6, "BCH 纠错上限 t = 46 (超过即解码失败)", 10.5, "bold", "#B04148", "end"))

    k_top = 10
    gw = lpw / k_top
    bw = 14
    for i in range(k_top):
        e_h, f_h = hpf_errs[i]
        e_e, f_e = echo_errs[i]
        gx = lx0 + i * gw + (gw - 2 * bw - 3) / 2
        yh = ly0 + lph * (1 - e_h / ymax_l)
        ye = ly0 + lph * (1 - e_e / ymax_l)
        elems.append(f'<rect x="{gx:.1f}" y="{yh:.1f}" width="{bw}" height="{ly0+lph-yh:.1f}" fill="#355C7D" rx="2.4"/>')
        elems.append(f'<rect x="{gx+bw+3:.1f}" y="{ye:.1f}" width="{bw}" height="{ly0+lph-ye:.1f}" fill="#E2955A" rx="2.4"/>')
        if i == 0:
            elems.append(txt(gx + bw / 2 + 12, yh - 5, f"{e_h} ({f_h})", 9.5, "bold", "#2A4B67", "middle"))
            elems.append(f'<rect x="{gx+bw+22:.1f}" y="{ye+2:.1f}" width="76" height="17" rx="3" fill="#FCF6EC" stroke="#E5C799" stroke-width="0.8"/>')
            elems.append(txt(gx + bw + 60, ye + 14, f"{e_e} (仅差2位)", 9.2, "bold", "#A16218", "middle"))
        elems.append(txt(lx0 + (i + 0.5) * gw, ly0 + lph + 17, f"#{i+1}", 10, "normal", "#526071", "middle"))
    elems.append(txt(lx0 + lpw / 2, ly0 + lph + 36, "按原始误码降序排列的 NOIZEUS 音频排名（共 30 条，展示前 10 条）", 10.5, "normal", "#5A6779", "middle"))
    # Mini legend
    elems.append(f'<rect x="{lx0+12}" y="{ly0+lph+48}" width="12" height="10" fill="#355C7D" rx="2.4"/>')
    elems.append(txt(lx0 + 29, ly0 + lph + 57, "HPF 50 Hz (1/30 越过悬崖)", 10.5, "normal", "#2D3748", "start"))
    elems.append(f'<rect x="{lx0+210}" y="{ly0+lph+48}" width="12" height="10" fill="#E2955A" rx="2.4"/>')
    elems.append(txt(lx0 + 227, ly0 + lph + 57, "Echo 50 ms 5% (最高 44/46)", 10.5, "normal", "#2D3748", "start"))

    # --- Right Panel: MUSDB18 FlippSample overlap (%) vs Stored BER (%) ---
    rx0, ry0, rpw, rph = 580, 92, 425, 310
    ymax_r = 14.0
    elems.append(txt(rx0 + rpw / 2, ry0 - 12, "(b) MUSDB18 FlippSample 交换区重叠率 vs 存储模式 BER", 12.5, "bold", "#162032", "middle"))
    elems.append(f'<rect x="{rx0}" y="{ry0}" width="{rpw}" height="{rph}" fill="#FAFBFD" rx="3"/>')
    for yv in range(0, 15, 2):
        yy = ry0 + rph * (1 - yv / ymax_r)
        elems.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rpw}" y2="{yy:.1f}" stroke="#E6ECF2" stroke-width="0.9"/>')
        elems.append(txt(rx0 - 8, yy + 4, f"{yv}%", 10, "normal", "#5A6779", "end"))
    for xv in range(0, 101, 20):
        xx = rx0 + rpw * (xv / 100.0)
        elems.append(f'<line x1="{xx:.1f}" y1="{ry0}" x2="{xx:.1f}" y2="{ry0+rph}" stroke="#EDF1F6" stroke-width="0.9"/>')
        elems.append(txt(xx, ry0 + rph + 17, f"{xv}%", 10, "normal", "#5A6779", "middle"))
    elems.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry0+rph}" stroke="#8A99AD" stroke-width="1.1"/>')
    elems.append(f'<line x1="{rx0}" y1="{ry0+rph}" x2="{rx0+rpw}" y2="{ry0+rph}" stroke="#8A99AD" stroke-width="1.1"/>')
    elems.append(txt(rx0 + rpw / 2, ry0 + rph + 36, "嵌入帧落入 FlippSample 40% 交换区间的比例 (%)", 10.5, "normal", "#5A6779", "middle"))

    # Shaded failure zone (overlap > 75%)
    x75 = rx0 + rpw * 0.75
    elems.append(f'<rect x="{x75:.1f}" y="{ry0}" width="{rx0+rpw-x75:.1f}" height="{rph}" fill="#FCECED" opacity="0.65"/>')
    elems.append(f'<line x1="{x75:.1f}" y1="{ry0}" x2="{x75:.1f}" y2="{ry0+rph}" stroke="#D47A80" stroke-width="1.2" stroke-dasharray="4,4"/>')
    elems.append(txt(x75 - 6, ry0 + 18, "全部失败流均位于高重叠区 (≥79%)", 10, "bold", "#B04148", "end"))

    # Plot 15 streams (slight jitter on overlapping zero points for visibility)
    zero_seen = {}
    for overlap, ber_val, stem, tag in pts_m:
        px = rx0 + rpw * (overlap / 100.0)
        if ber_val == 0:
            key_bin = round(overlap / 5)
            k_off = zero_seen.get(key_bin, 0)
            zero_seen[key_bin] = k_off + 1
            py = ry0 + rph - 5 - (k_off % 3) * 8
            px_draw = px - (k_off // 3) * 7
            color = "#4A9B8E" if stem in ("mixture", "other") else "#9AA7B8"
            elems.append(f'<circle cx="{px_draw:.1f}" cy="{py:.1f}" r="5.5" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>')
        else:
            py = ry0 + rph * (1 - ber_val / ymax_r)
            elems.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="#C95D63" stroke="#ffffff" stroke-width="1.5"/>')
            dx = -10 if overlap > 90 else -8
            elems.append(txt(px + dx, py + 4, f"{tag} ({ber_val:.1f}%)", 9.5, "bold", "#9E3B42", "end"))

    # Mini legend right
    elems.append(f'<circle cx="{rx0+5}" cy="{ry0+rph+53}" r="5" fill="#C95D63"/>')
    elems.append(txt(rx0 + 15, ry0 + rph + 57, "失败流 (独立分轨)", 10.2, "normal", "#2D3748", "start"))
    elems.append(f'<circle cx="{rx0+135}" cy="{ry0+rph+53}" r="5" fill="#4A9B8E"/>')
    elems.append(txt(rx0 + 145, ry0 + rph + 57, "BER=0% (混音/其他)", 10.2, "normal", "#2D3748", "start"))
    elems.append(f'<circle cx="{rx0+280}" cy="{ry0+rph+53}" r="5" fill="#9AA7B8"/>')
    elems.append(txt(rx0 + 290, ry0 + rph + 57, "BER=0% (独立分轨)", 10.2, "normal", "#2D3748", "start"))

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_svg}" height="{H_svg}" viewBox="0 0 {W_svg} {H_svg}">\n' + "\n".join(elems) + "\n</svg>"
    save_svg_and_png("fig4_mechanisms", svg)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
