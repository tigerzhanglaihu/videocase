'''
import cpbd
import cv2
import numpy as np
import os

import time


def analyze_folder(folder_path):
    scores = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            filepath = os.path.join(folder_path, filename)
            image = cv2.imread(filepath)
            if image is None: continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            start = time.perf_counter()
            score = cpbd.compute(gray)
            elapsed = time.perf_counter() - start
            print(score,filename,f"CPBD: {score:.4f}, 耗时: {elapsed * 1000:.1f} ms")



    if not scores:
        print("文件夹中没有图片")
        return

    scores = np.array(scores)
    print(f"图片总数: {len(scores)}")
    print(f"最小分数: {np.min(scores):.2f}")
    print(f"最大分数: {np.max(scores):.2f}")
    print(f"平均分数: {np.mean(scores):.2f}")

    # 打印百分位数，帮你了解分布
    print("\n分数分布:")
    for p in [10, 20, 30, 40, 50, 60, 70, 80, 90]:
        print(f"第 {p} 百分位: {np.percentile(scores, p):.2f}")


# 运行
analyze_folder(r"F:\video_ocr\artifacts\keyframes\1a9d9ac108c782ffaaab5ba928e4039f\20261209_204153_301905_d678bd69\keyframes_forward")
'''


import cv2
import numpy as np
import time
from pathlib import Path


IMAGE_FOLDER = Path(
    r"F:\video_ocr\artifacts\keyframes"
    r"\1a9d9ac108c782ffaaab5ba928e4039f"
    r"\20261209_204153_301905_d678bd69"
    r"\keyframes_forward"
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# 重复测试次数
REPEAT = 3


def calculate_laplacian(gray):
    """Laplacian 方差"""

    lap = cv2.Laplacian(
        gray,
        cv2.CV_64F,
        ksize=3
    )

    return float(lap.var())


def calculate_tenengrad(gray):
    """Tenengrad 梯度能量均值"""

    gx = cv2.Sobel(
        gray,
        cv2.CV_32F,
        1, 0,
        ksize=3
    )

    gy = cv2.Sobel(
        gray,
        cv2.CV_32F,
        0, 1,
        ksize=3
    )

    energy = gx * gx + gy * gy

    return float(np.mean(energy))


def benchmark(func, gray):
    """预热一次，重复测试，取中位耗时"""

    func(gray)

    times = []
    score = None

    for _ in range(REPEAT):
        start = time.perf_counter()
        score = func(gray)
        elapsed = (time.perf_counter() - start) * 1000

        times.append(elapsed)

    return score, float(np.median(times))


def print_statistics(name, results):

    values = np.array([x[name] for x in results])

    times = np.array([
        x[name + "_time"] for x in results
    ])

    print(f"\n========== {name} 统计 ==========")

    print(f"平均值: {np.mean(values):.4f}")
    print(f"中位数: {np.median(values):.4f}")
    print(f"最小值: {np.min(values):.4f}")
    print(f"最大值: {np.max(values):.4f}")

    print(f"平均耗时: {np.mean(times):.3f} ms")

    print("\n分数百分位:")

    for p in [10, 20, 30, 40, 50, 60, 70, 80, 90]:
        print(
            f"P{p}: {np.percentile(values, p):.4f}"
        )

    print("\n最模糊的 5 张图片:")

    for item in sorted(results, key=lambda x: x[name])[:5]:
        print(
            f"{item[name]:.4f} "
            f"{item['filename']}"
        )


def analyze_folder(folder):

    if not folder.exists():
        print(f"目录不存在: {folder}")
        return

    files = sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not files:
        print("文件夹中没有图片")
        return

    results = []

    for index, filepath in enumerate(files, 1):

        image = cv2.imread(str(filepath))

        if image is None:
            continue

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        lap, lap_time = benchmark(
            calculate_laplacian, gray
        )

        ten, ten_time = benchmark(
            calculate_tenengrad, gray
        )

        results.append({
            "filename": filepath.name,
            "Laplacian": lap,
            "Laplacian_time": lap_time,
            "Tenengrad": ten,
            "Tenengrad_time": ten_time,
        })

        print(
            f"[{index}/{len(files)}] {filepath.name}\n"
            f"  Laplacian: {lap:.4f} "
            f"耗时: {lap_time:.3f}ms\n"
            f"  Tenengrad: {ten:.4f} "
            f"耗时: {ten_time:.3f}ms"
        )

    if not results:
        print("没有成功处理的图片")
        return

    print_statistics("Laplacian", results)
    print_statistics("Tenengrad", results)


if __name__ == "__main__":
    analyze_folder(IMAGE_FOLDER)
