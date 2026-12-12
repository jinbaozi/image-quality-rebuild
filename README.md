# image-quality-rebuild

给 GPT 等模型生成的图片去噪，保留细线和纹理。已有成图可以直接处理，无需再次生图。
需要改变材质、补画内容或保形重绘时，可使用线稿、低频色彩参考和中文提示词约束生成。

## 处理一张图

需要 Python 3.10+、Pillow 和 NumPy。在项目根目录运行。

```bash
python -m pip install -r requirements.txt
python scripts/ref_tools.py denoise --input generated.png --output runs/clean.png
```

结果是 `runs/clean.png` 和 `runs/clean.png.json`。脚本不联网，不调用模型，不覆盖原件或已有结果。
方向按 EXIF 归一化，嵌入 sRGB 色彩配置，保留归一化后的像素尺寸。透明输入需指定合成底色，如 `--matte '#ffffff'`。
仅处理单帧图片。请先用合适的工具将 HDR、RAW 和高位深素材转换为 8 位 sRGB。

| 需要 | 参数 | 建议 |
|---|---|---|
| 减少颗粒并保留轮廓 | 默认 `--strength 1 --sharpen 0.3` | 先看实际像素，检查暗部和高反差边缘 |
| 保护发丝和织纹 | `--strength 0.7 --sharpen 0` | 从原件出发，用新文件名重试 |
| 抑制暗背景中的孤立彩点 | 加 `--dark-speckles` | 仅用于确认的噪点。星光、灯串、饰品也可能被去色 |
| 只降噪 | `--sharpen 0` | 关闭亮度边缘增强 |
| 核对方向和色彩处理 | `--strength 0` | 跳过两种滤镜，仍会归一化、移除 EXIF 和导出 |

强度范围 0–2，锐化范围 0–1。程序分开处理亮度和色度，按局部方差降低边缘处的平滑量。
噪声很低时，记录中的 `skipped` 为 `low_noise`，不执行滤镜。极小图片或噪声集中在很小区域时也可能跳过。
请在相同位置检查眼睫、织物、文字与背景。保留有意设计的胶片颗粒。失焦、重复图案和大色块可能需要另外处理。

## 实测范围

1.2.0 在 14 张 1024×1536 历史生成图上，命令耗时中位数为 0.38 秒。10 张执行滤镜，4 张跳过。
对前 10 张，平坦区域的高频波动降幅中位数为 62.78%。该指标也受真实纹理影响。
合成加噪实验、4K 耗时、压缩率取舍和限制见[验证报告](TEST_REPORT.md)。未测在线模型生成速度。

```bash
python -m unittest discover -s tests -v
python -m tests.benchmark --repeat 3
python -m tests.benchmark --repeat 3 path/to/image.png
```

最后一条命令可接多张图片，依输入顺序输出统计。临时结果在测试结束后清理。

## 作为技能使用

将完整项目交给支持该目录结构的宿主，从 [SKILL.md](SKILL.md) 开始。按需要选用下列指令。

- “给附件去噪，保留发丝、针织纹理和字形，不重绘。按原尺寸交付。”
- “按原图生成结构线稿和色彩参考，反推中文提示词，保留身份、姿势、比例和配色，完成多参考重建。”

脚本只做确定性处理。生成新图或线稿需要宿主提供相应的图像工具。生成前可按场景选用[画质约束](references/prompts.zh-CN.md)。
`assets/config.example.json` 供工作流参考，命令行不读取该文件。除 `denoise` 外，原命令仍可在仅有 Pillow 的环境中运行。

## 重建命令速查

以下使用统一的示例目录。仅需成图去噪时可跳过本节。

```bash
python scripts/ref_tools.py inspect --input reference.jpg --report runs/demo/info.json
python scripts/ref_tools.py blur --input reference.jpg --sigma 9 \
  --source-copy runs/demo/source.png --output runs/demo/color_blur.png
```

`blur` 只生成色彩参考。默认在源图像素上使用 9 px 高斯模糊。跨尺寸需要相近的相对模糊程度时加
`--radius-mode relative --reference-long-edge 1536`，实际半径等于基准半径乘输入长边再除以 1536。

由生成工具提供 `lineart_raw.png` 后，核对轮廓和比例，再执行二值化与文件检查。

```bash
python scripts/ref_tools.py binarize --input runs/demo/lineart_raw.png \
  --reference runs/demo/source.png --output runs/demo/lineart_bw.png --threshold 200
python scripts/ref_tools.py check --source runs/demo/source.png \
  --lineart runs/demo/lineart_bw.png --blur runs/demo/color_blur.png --sigma 9
```

根据工具实际能力填写[能力模板](assets/capabilities.template.json)的副本，然后规划原生尺寸。
模板默认未验证。保持原图比例，选取接口与预算允许的最大原生尺寸。4K 不封顶。
生成完成后检查实际文件，并按需导出或插值放大。

```bash
python scripts/ref_tools.py plan --source runs/demo/source.png \
  --capabilities runs/demo/capabilities.json --report runs/demo/plan.json
python scripts/ref_tools.py export --input runs/demo/generated.png \
  --outdir runs/demo/delivery --name final_native
python scripts/ref_tools.py upscale --input runs/demo/delivery/final_native.png \
  --output runs/demo/delivery/final_4k_upscaled_lanczos.png --long-edge 3840
```

放大仅适用于原始长边小于目标值的图片。请区分原生生成、降噪和 Lanczos 插值。
参阅[工作流](references/workflow.md)、[尺寸规划](references/resolution-policy.md)和[验收标准](references/qa.md)。
