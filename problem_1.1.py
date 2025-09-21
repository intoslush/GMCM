#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
问题1 · 裂缝检测（放宽正弦一致性 + 遮挡容忍 + DP 路径） —— 可直接运行 & 带完整 Debug
-----------------------------------------------------------------------------------------
输入目录/输出目录/调参：请直接到 main() 顶部修改。

产物：
- output_dir/xxx_mask.png  : 与原图同尺寸的二值掩膜（裂缝=黑0，背景=白255）
- debug_dir/xxx_*.png      : 各阶段可视化（方便你调参与诊断）

作者注：
- 为避免“死板正弦”，几何约束改为：分段平滑路径 + 频带能量/相关性（宽容阈值）复核
- 允许局部断裂（跳跃预算）、竖直白带穿越（高代价但非禁止）
- 默认提取 K=3 条候选裂缝并做NMS

"""

import os
import glob
import math
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple

from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage import filters, morphology, feature, exposure
from skimage.filters import frangi, gabor
import matplotlib.pyplot as plt

# ----------------------------
# 工具函数
# ----------------------------

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img

def normalize01(img: np.ndarray, eps=1e-8) -> np.ndarray:
    img = img.astype(np.float32)
    mn, mx = np.percentile(img, 1), np.percentile(img, 99)
    if mx - mn < eps:
        return np.zeros_like(img, np.float32)
    x = np.clip((img - mn) / (mx - mn), 0, 1)
    return x

def save_png(path: Path, img: np.ndarray):
    if img.dtype != np.uint8:
        img8 = np.clip(img * 255, 0, 255).astype(np.uint8)
    else:
        img8 = img
    cv2.imwrite(str(path), img8)

def color_overlay(gray: np.ndarray, mask: np.ndarray, color=(255, 0, 0), alpha=0.6) -> np.ndarray:
    """将二值mask（1=高亮）覆盖到灰度图上"""
    g = gray if gray.ndim == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay = g.copy()
    c = np.zeros_like(g)
    c[:, :, 2] = 255  # red
    m3 = (mask > 0)[..., None].astype(np.uint8)
    overlay = (g * (1 - alpha) + c * alpha).astype(np.uint8)
    out = g.copy()
    out[m3.repeat(3, axis=2) > 0] = overlay[m3.repeat(3, axis=2) > 0]
    return out

def debug_fig(path: Path, title: str, images: List[Tuple[str, np.ndarray]]):
    """把若干张图拼在一页，保存为png（仅用于调试）"""
    n = len(images)
    cols = 2
    rows = (n + cols - 1) // cols
    plt.figure(figsize=(6 * cols, 4 * rows))
    plt.suptitle(title)
    for i, (name, im) in enumerate(images, 1):
        plt.subplot(rows, cols, i)
        if im.ndim == 2:
            plt.imshow(im, cmap='gray')
        else:
            plt.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        plt.title(name)
        plt.axis('off')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(str(path), dpi=150)
    plt.close()


# ----------------------------
# 核心模块
# ----------------------------

@dataclass
class Params:
    # 预处理
    clahe_clip: float = 2.0
    clahe_grid: Tuple[int, int] = (8, 8)
    illum_sigma: int = 60          # 光照大尺度
    # 竖白带/拼接检测
    bright_col_quantile: float = 0.96
    bright_band_min_width: int = 6 # 列最小宽度
    bright_band_penalty: float = 2.5
    # 暗脊增强（多尺度）
    frangi_scales: Tuple[int, int, int] = (1, 5, 1)  # (min, max, step)
    frangi_alpha: float = 0.5
    frangi_beta: float = 0.5
    frangi_gamma: float = 15.0
    gabor_thetas_deg: Tuple[int, ...] = (-30, -15, 0, 15, 30)
    gabor_freq: float = 0.1
    # 成本图加权
    w_ridge: float = 0.65   # (1-ridge)权重
    w_bright: float = 0.20  # 亮度惩罚
    w_vertical: float = 0.10 # 竖直偏向惩罚
    w_band: float = 0.25    # 白带/拼接额外惩罚
    # DP 路径（左到右）
    K_paths: int = 3
    dp_nei: int = 6         # 垂直邻域半径
    slope_penalty: float = 0.015
    curvature_penalty: float = 0.015
    gap_allow: int = 35     # 允许的局部无观测跳跃
    # 频带/相关复核（放宽）
    min_cov_ratio: float = 0.35
    max_gap_ratio: float = 0.45
    band_energy_thr: float = 0.30
    corr_thr: float = 0.30
    # 自适应宽度渲染
    dilate_min: int = 1
    dilate_max: int = 3
    # NMS
    path_nms_dist: int = 6
    # 调试开关
    save_intermediate: bool = True


def illumination_normalize(img: np.ndarray, sigma: int) -> np.ndarray:
    """大尺度Gaussian做平场校正"""
    low = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    out = img.astype(np.float32) - low.astype(np.float32)
    out = normalize01(out)
    return out

def clahe_enhance(img01: np.ndarray, clip: float, grid: Tuple[int, int]) -> np.ndarray:
    img8 = np.clip(img01 * 255, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
    out = clahe.apply(img8)
    return normalize01(out)

def detect_bright_vertical_bands(img01: np.ndarray, q=0.96, minw=6) -> np.ndarray:
    """粗检竖直亮带（泥浆/拼接高光） -> 二值掩膜"""
    h, w = img01.shape
    thr = np.quantile(img01, q)
    bright = (img01 >= thr).astype(np.uint8)
    # 列方向求和，连续高亮 -> band
    col_ratio = bright.mean(axis=0)
    band = col_ratio > 0.35  # 这一列有超过35%像素很亮
    # 连通域过滤（最小宽度）
    mask = np.zeros((h, w), np.uint8)
    s = 0
    for x in range(w):
        if band[x] and (x == 0 or not band[x-1]):
            s = x
        if band[x] and (x == w-1 or not band[x+1]):
            e = x
            if e - s + 1 >= minw:
                mask[:, s:e+1] = 1
    return mask

def ridge_enhance(img01: np.ndarray, P: Params) -> Tuple[np.ndarray, np.ndarray]:
    """暗脊增强：Frangi(反极性) + Gabor(接近水平方向)"""
    # Frangi
    f = frangi(
        1 - img01,  # 暗脊 -> 反极性
        scale_range=(P.frangi_scales[0], P.frangi_scales[1]),
        scale_step=P.frangi_scales[2],
        alpha=P.frangi_alpha, beta=P.frangi_beta, gamma=P.frangi_gamma,
        black_ridges=False
    )
    f = normalize01(f)

    # Gabor 方向增强（强调水平附近）
    gmax = np.zeros_like(img01, np.float32)
    for deg in P.gabor_thetas_deg:
        theta = np.deg2rad(deg)
        gb, _ = gabor(img01, frequency=P.gabor_freq, theta=theta)
        gb = np.abs(gb)
        gmax = np.maximum(gmax, normalize01(gb))
    gmax = normalize01(gmax)

    ridge = normalize01(0.6 * f + 0.4 * gmax)
    width_est = estimate_width_map(ridge)
    return ridge, width_est

def estimate_width_map(ridge: np.ndarray) -> np.ndarray:
    """用最大响应尺度的近似替代：对ridge做开运算差分估宽（粗估）"""
    # 简化实现：多尺度开运算，寻找能保留细线的最小结构元
    h, w = ridge.shape
    widths = np.zeros_like(ridge, np.float32)
    for rad in [1, 2, 3, 4]:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*rad+1, 2*rad+1))
        opened = cv2.morphologyEx((ridge*255).astype(np.uint8), cv2.MORPH_OPEN, se)
        gain = normalize01(ridge - opened/255.0)
        widths = np.where(gain > widths, rad, widths)
    widths = np.clip(widths, 1, 4)
    return widths

def gradient_orientation_penalty(img01: np.ndarray) -> np.ndarray:
    """对接近竖直的梯度方向加罚：返回[0,1]的惩罚"""
    gx = cv2.Sobel(img01, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img01, cv2.CV_32F, 0, 1, ksize=3)
    angle = np.arctan2(gy, gx)  # [-pi, pi]
    # 竖直方向 ~ ±pi/2，水平 ~ 0
    penalty = np.abs(np.sin(angle))  # 竖直=1,水平=0
    return normalize01(penalty)

def build_cost_map(img01: np.ndarray, ridge: np.ndarray, vertical_pen: np.ndarray,
                   band_mask: np.ndarray, P: Params) -> np.ndarray:
    """组合成本图，值越小越像裂缝"""
    bright = img01  # 亮度直接作为惩罚（避免亮层理）
    C = (P.w_ridge * (1 - ridge)
         + P.w_bright * bright
         + P.w_vertical * vertical_pen
         + P.w_band * band_mask.astype(np.float32))
    C = normalize01(C)
    return C

def viterbi_paths(cost: np.ndarray, P: Params, K=1) -> List[np.ndarray]:
    """
    在成本图上用DP找从左到右的最小代价路径（允许有限垂直跳转）
    返回每条路径的y(x)，长度=width；路径处为y坐标，缺失用-1
    """
    H, W = cost.shape
    used_mask = np.zeros_like(cost, np.uint8)
    paths = []
    for _ in range(K):
        # DP 表
        INF = 1e9
        dp = np.full((H, W), INF, np.float32)
        ptr = np.full((H, W), -1, np.int16)  # 上一列行号
        # 第一列
        dp[:, 0] = cost[:, 0]
        # 逐列推
        for x in range(1, W):
            for y in range(H):
                # 附近邻域
                y0 = max(0, y - P.dp_nei)
                y1 = min(H, y + P.dp_nei + 1)
                prev = dp[y0:y1, x-1]
                if prev.size == 0:
                    continue
                # 斜率惩罚（与竖直位移相关）
                dy = np.arange(y0, y1) - y
                slope_cost = (np.abs(dy)).astype(np.float32) * P.slope_penalty
                # 曲率惩罚：与上一步选择相关（用二阶差分近似, 简化为偏斜率）
                # 这里只用 slope_cost 作为近似，避免三维回溯带来的GPU需求
                cand = prev + cost[y, x] + slope_cost
                j = np.argmin(cand)
                dp[y, x] = cand[j]
                ptr[y, x] = (y0 + j)
        # 回溯
        y_end = int(np.argmin(dp[:, -1]))
        ypath = np.full(W, -1, np.int32)
        ypath[-1] = y_end
        for x in range(W-1, 0, -1):
            y_prev = ptr[ypath[x], x]
            if y_prev < 0:
                break
            ypath[x-1] = y_prev
        # 标记使用区域（做NMS）
        valid = ypath >= 0
        if valid.sum() < int(W * 0.2):  # 太短则结束
            break
        paths.append(ypath.copy())
        # 把邻域扣掉，避免找到几乎相同的路径
        for x in range(W):
            y = ypath[x]
            if y < 0:
                continue
            y0 = max(0, y - P.path_nms_dist)
            y1 = min(H, y + P.path_nms_dist + 1)
            used_mask[y0:y1, x] = 1
        cost = normalize01(cost + used_mask.astype(np.float32) * 0.4)
    return paths

def path_masks_from_width(ypath: np.ndarray, width_map: np.ndarray, P: Params) -> np.ndarray:
    """根据路径与局部宽度估计，渲染成细线mask（膨胀）"""
    H, W = width_map.shape
    mask = np.zeros((H, W), np.uint8)
    for x, y in enumerate(ypath):
        if y < 0:
            continue
        half = int(np.clip(width_map[y, x], P.dilate_min, P.dilate_max))
        y0 = max(0, y - half)
        y1 = min(H, y + half + 1)
        mask[y0:y1, x] = 1
    return mask

def fft_band_energy(y: np.ndarray, valid: np.ndarray) -> Tuple[float, float]:
    """计算1D路径的主频与频带能量占比（只在有效位置上）"""
    xs = np.where(valid)[0]
    if xs.size < 20:
        return 0.0, 0.0
    yy = y[valid].astype(np.float32)
    yy = yy - yy.mean()
    if np.std(yy) < 1e-6:
        return 0.0, 0.0
    # 零填充到2的幂，提升频率分辨率
    n = int(2 ** int(np.ceil(np.log2(yy.size))))
    spec = np.fft.rfft(yy, n=n)
    mag = np.abs(spec)
    # 忽略0频
    mag[0] = 0
    k = np.argmax(mag)
    peak = mag[k]
    total = mag.sum() + 1e-8
    band_ratio = float(peak / total)
    # 返回“主频索引”和“能量比”
    return float(k) / n, band_ratio

def sine_corr(y: np.ndarray, valid: np.ndarray) -> float:
    """与单频正弦的相关性（相位扫一圈取最大）"""
    xs = np.where(valid)[0]
    if xs.size < 20:
        return 0.0
    yy = y[valid].astype(np.float32)
    yy = yy - yy.mean()
    n = yy.size
    # 估主频
    spec = np.fft.rfft(yy - yy.mean())
    mag = np.abs(spec)
    mag[0] = 0
    k = np.argmax(mag)
    if k == 0:
        return 0.0
    freq = k / n
    # 相位扫描
    xsn = np.linspace(0, 2 * np.pi * freq * (n - 1), n)
    best = 0.0
    for phi in np.linspace(0, 2*np.pi, 16, endpoint=False):
        s = np.sin(xsn + phi)
        r = np.corrcoef(yy, s)[0, 1]
        best = max(best, float(r))
    return best

def validate_path(ypath: np.ndarray, ridge: np.ndarray, P: Params, dbg_prefix: Path=None) -> Tuple[bool, dict]:
    """按放宽准则验证一条路径；返回 是否保留 + 诊断字典"""
    H, W = ridge.shape
    valid = (ypath >= 0)
    cov = valid.sum() / float(W)
    if cov < P.min_cov_ratio:
        return False, {"cov": cov, "band_energy": 0, "corr": 0, "gap_ratio": 1.0}

    # 缺失比例（把连续缺失当跳跃）
    gaps = 0
    cur = 0
    prev = -1
    for x in range(W):
        if ypath[x] < 0:
            cur += 1
        else:
            if prev >= 0 and cur > 0:
                gaps += cur
                cur = 0
            prev = x
    if cur > 0:
        gaps += cur
    gap_ratio = gaps / float(W)

    # 频带能量&相关性
    freq, band_ratio = fft_band_energy(ypath, valid)
    corr = sine_corr(ypath, valid)

    ok = (gap_ratio <= P.max_gap_ratio) and (band_ratio >= P.band_energy_thr) and (corr >= P.corr_thr)

    info = dict(cov=float(cov), gap_ratio=float(gap_ratio),
                band_energy=float(band_ratio), corr=float(corr),
                peak_freq=float(freq))

    # 可视化（可选）
    if dbg_prefix is not None:
        yv = ypath.copy().astype(float)
        yv[~valid] = np.nan
        plt.figure(figsize=(8, 3))
        plt.plot(yv, lw=1.2)
        plt.title(f"path y(x)  cov={cov:.2f}, gap={gap_ratio:.2f}, band={band_ratio:.2f}, corr={corr:.2f}")
        plt.tight_layout()
        plt.savefig(str(dbg_prefix.with_suffix(".png")), dpi=140)
        plt.close()

    return ok, info

def non_maximum_suppression(masks: List[np.ndarray], dist: int=6) -> List[int]:
    """对路径mask做NMS，返回保留的索引"""
    keep = []
    used = np.zeros_like(masks[0], np.uint8)
    for i, m in enumerate(masks):
        overlap = (used & m).sum()
        if overlap > 0.5 * m.sum():
            continue
        keep.append(i)
        # 膨胀后累积
        se = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2*dist+1))
        u = cv2.dilate(m, se, iterations=1)
        used = np.clip(used + (u > 0).astype(np.uint8), 0, 1)
    return keep

# ----------------------------
# 主流程（处理单张）
# ----------------------------

def process_one(img_path: Path, out_dir: Path, dbg_dir: Path, P: Params):
    name = img_path.stem
    print(f"[PROCESS] {name}")

    # 读取与基础尺度
    img = read_gray(img_path)
    H, W = img.shape

    # Step0：归一 & 光照校正 & CLAHE
    img01 = normalize01(img)
    illum = illumination_normalize(img01, sigma=P.illum_sigma)
    enh = clahe_enhance(illum, P.clahe_clip, P.clahe_grid)

    # Step1：竖直白带/拼接缝（高代价但可穿越）
    band_mask = detect_bright_vertical_bands(enh, q=P.bright_col_quantile, minw=P.bright_band_min_width)

    # Step2：暗脊增强（Frangi + Gabor），估宽
    ridge, width_map = ridge_enhance(enh, P)

    # Step3：竖直方向惩罚（ suppress 竖纹 ）
    vpen = gradient_orientation_penalty(enh)

    # Step4：成本图
    C = build_cost_map(enh, ridge, vpen, band_mask, P)

    # Step5：DP找多条候选路径
    paths = viterbi_paths(C.copy(), P, K=P.K_paths)

    # Step6：逐条验证+渲染
    masks = []
    infos = []
    dbg_imgs = []
    for k, ypath in enumerate(paths):
        ok, info = validate_path(ypath, ridge, P, dbg_prefix=dbg_dir / f"{name}_path{k+1}_profile")
        infos.append(info)
        mask = path_masks_from_width(ypath, width_map, P)
        masks.append(mask)
        # 叠加可视化
        overlay = cv2.cvtColor((enh*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for x, y in enumerate(ypath):
            if y >= 0:
                overlay[int(y), x] = (0, 0, 255)
        dbg_imgs.append((f"path{k+1}  ok={ok}  {info}", overlay))

    # Step7：按打分排序 & NMS & 合成
    # 打分：更大的 band_energy / corr / cov 更好，gap 更小更好
    scores = []
    for info in infos:
        s = (0.45*info.get("band_energy",0)
             + 0.35*info.get("corr",0)
             + 0.20*info.get("cov",0)
             - 0.25*info.get("gap_ratio",1))
        scores.append(s)
    order = np.argsort(scores)[::-1].tolist()
    masks_sorted = [masks[i] for i in order]
    infos_sorted = [infos[i] for i in order]

    keep_idx = non_maximum_suppression(masks_sorted, dist=P.path_nms_dist) if len(masks_sorted)>0 else []
    final_mask = np.zeros((H, W), np.uint8)
    kept_infos = []
    for i in keep_idx:
        # 再用宽松阈值过滤一次（确保不把明显伪线带上）
        # 容许通过：满足 4/6 条则算通过（这里简化为band/corr/gap/cov四项）
        info = infos_sorted[i]
        pass4 = (info["band_energy"] >= P.band_energy_thr) + (info["corr"] >= P.corr_thr) \
                + (info["gap_ratio"] <= P.max_gap_ratio) + (info["cov"] >= P.min_cov_ratio)
        if pass4 >= 3:
            final_mask = np.clip(final_mask + masks_sorted[i], 0, 1)
            kept_infos.append((i, info))

    # Step8：生成输出掩膜（黑=裂缝，白=背景）
    out_bin = np.where(final_mask > 0, 0, 255).astype(np.uint8)
    save_png(out_dir / f"{name}_mask.png", out_bin)

    # Debug：保存中间图与总结页
    if P.save_intermediate:
        save_png(dbg_dir / f"{name}_00_gray.png", img01)
        save_png(dbg_dir / f"{name}_01_illum.png", illum)
        save_png(dbg_dir / f"{name}_02_enh.png", enh)
        save_png(dbg_dir / f"{name}_03_ridge.png", ridge)
        save_png(dbg_dir / f"{name}_03b_width.png", normalize01(width_map))
        save_png(dbg_dir / f"{name}_04_vertical_penalty.png", vpen)
        save_png(dbg_dir / f"{name}_05_bandmask.png", band_mask*255)
        save_png(dbg_dir / f"{name}_06_cost.png", C)

        ov = color_overlay((enh*255).astype(np.uint8), final_mask, color=(255,0,0), alpha=0.6)
        cv2.imwrite(str(dbg_dir / f"{name}_07_overlay.png"), ov)

        # 汇总页
        figs = [
            ("gray", img01),
            ("illum", illum),
            ("enh", enh),
            ("ridge", ridge),
            ("cost", C),
            ("band-mask", band_mask*255),
            ("final overlay", ov),
            ("final mask", out_bin),
        ]
        # 附上每条候选
        figs.extend(dbg_imgs[:4])
        debug_fig(dbg_dir / f"{name}_summary.png", f"{name}  kept={len(kept_infos)}  scores(sorted)={np.round(np.array(scores)[order],3)}", figs)


# ----------------------------
# main：集中配置路径与参数
# ----------------------------

def main():
    # 路径（按你的要求写死在代码里）
    input_dir  = Path("/home/cxd/storage/project/GMCM/data/附件1")
    output_dir = Path("/home/cxd/storage/project/GMCM/data/附件1/output")
    debug_dir  = Path("/home/cxd/storage/project/GMCM/data/附件1/debug")
    ensure_dir(output_dir)
    ensure_dir(debug_dir)

    # 可直接在此微调参数（召回↑/精度↑的取舍见注释）
    P = Params(
        clahe_clip=2.0, clahe_grid=(8,8),
        illum_sigma=60,
        bright_col_quantile=0.96, bright_band_min_width=6, bright_band_penalty=2.5,
        frangi_scales=(1,5,1), frangi_alpha=0.5, frangi_beta=0.5, frangi_gamma=15.0,
        gabor_thetas_deg=(-30,-15,0,15,30), gabor_freq=0.08,  # 0.06~0.12 可调
        w_ridge=0.65, w_bright=0.20, w_vertical=0.10, w_band=0.25,
        K_paths=3, dp_nei=6, slope_penalty=0.015, curvature_penalty=0.015,
        gap_allow=35,
        min_cov_ratio=0.35, max_gap_ratio=0.45, band_energy_thr=0.30, corr_thr=0.30,
        dilate_min=1, dilate_max=3,
        path_nms_dist=6,
        save_intermediate=True
    )

    # 召回更高（多保留）：适度 ↓band_energy_thr 到 0.25、↓corr_thr 到 0.25、↑max_gap_ratio 到 0.5
    # 精度更高（更接近红线）：↑band_energy_thr 到 0.35、↑corr_thr 到 0.35、↓max_gap_ratio 到 0.35

    exts = ("*.jpg","*.png","*.jpeg","*.bmp","*.tif","*.tiff")
    paths = []
    for e in exts:
        paths += glob.glob(str(input_dir / e))
    paths = [Path(p) for p in sorted(paths)]
    assert len(paths)>0, f"输入目录无图像：{input_dir}"

    for p in paths:
        try:
            process_one(p, output_dir, debug_dir, P)
        except Exception as e:
            print(f"[ERROR] {p.name}: {e}")

    print(f"完成！输出掩膜在：{output_dir}")
    print(f"Debug 图在：{debug_dir}")

if __name__ == "__main__":
    main()
