# 图片质量提升 Skill

版本：1.1.0。技能名：`image-quality-rebuild`。

这套技能把参考图拆成结构、色彩与文字三类约束，再用原图保住身份和内容。
默认执行四个创作阶段：线稿生成、高斯模糊、提示词反推、多参考重建；
外围增加能力检查、最大尺寸规划与验收。

## 本版尺寸规则

优先使用当前模型与调用接口支持的最大原生尺寸，不固定像素尺寸。
保持参考图比例。4K是优先支持的输出能力，不是尺寸上限。
原生不足4K时，原生图与4K放大版分别命名，记录处理方法。
原图、线稿、模糊图与成图可以拥有不同像素尺寸；几何比例和取景不能因此改变。
“size=auto”不被本技能视为最大尺寸保证。

## 使用方式

把整个`image-quality-rebuild`目录放入宿主支持的技能目录，
或把`SKILL.md`及其引用文件交给可读取文件的Agent。
本交付没有向任何账户、仓库或设备安装技能，也没有调用收费生图。

可用指令：

> 使用image-quality-rebuild处理附件。先从原图生成线稿，再生成高斯模糊色彩图，
> 反推中文提示词，最后多参考重建。保持身份、姿势、比例和配色，
> 使用模型最大原生尺寸，优先原生4K；放大版须标明来源。通过验收后交付。

宿主需要图像生成/编辑工具。Python脚本只负责确定性预处理、尺寸规划与文件核验，
不是独立的AI生图服务，也没有嵌入API密钥。

## 渐进式披露

`SKILL.md`是执行入口；`references/`按阶段读取；`assets/`提供结构化模板；
`scripts/`提供本地工作区处理能力；`tests/`验证脚本行为。
不要把全部参考文件拼成每次生图的提示词。

## 脚本运行

需要Python 3.10+与Pillow。依赖安装在用户授权的工作区进行。

```bash
python -m pip install -r requirements.txt
python scripts/ref_tools.py --help
python -m unittest discover -s tests -v
```

检查原图：

```bash
python scripts/ref_tools.py inspect --input reference.jpg --report runs/demo/source_info.json
```

生成数值可复现的模糊图，保留归一化源图；不改变原图像素尺寸：

```bash
python scripts/ref_tools.py blur \
  --input reference.jpg --output runs/demo/color_blur.png \
  --source-copy runs/demo/source.png --sigma 9
```

线稿由图像生成工具产出，脚本只做二值化和比例检查：

```bash
python scripts/ref_tools.py binarize \
  --input runs/demo/lineart_raw.png --reference runs/demo/source.png \
  --output runs/demo/lineart_bw.png --threshold 200
```

核对原图、线稿和模糊图：

```bash
python scripts/ref_tools.py check \
  --source runs/demo/source.png --lineart runs/demo/lineart_bw.png \
  --blur runs/demo/color_blur.png --sigma 9 \
  --report runs/demo/file_checks.json
```

读取所选工具的实际能力，填写`assets/capabilities.template.json`的副本。
模板未验证时，规划器拒绝把它当作真实能力：

```bash
python scripts/ref_tools.py plan \
  --source runs/demo/source.png --capabilities runs/demo/capabilities.json \
  --report runs/demo/resolution_plan.json
```

将真实生成结果导出为保留原生尺寸的PNG和JPG：

```bash
python scripts/ref_tools.py export \
  --input runs/demo/generated.png --outdir runs/demo/delivery --name final_native
```

只有需要放大交付时，显式调用以下命令。它使用Lanczos插值，不是生成式超分，
不增加有证据的细节，输出名称与记录会标注`upscaled_lanczos`：

```bash
python scripts/ref_tools.py upscale \
  --input runs/demo/delivery/final_native.png \
  --output runs/demo/delivery/final_4k_upscaled_lanczos.png --long-edge 3840
```

路径中的示例尺寸只作用于可选放大，不是全流程固定生成尺寸。
脚本不覆盖已有文件。变更参数时使用新目录或新文件名。
脚本是显式CLI工具，`assets/config.example.json`是Agent决策配置，不会被CLI自动读取。

## 高斯模糊参数

默认在原图原生像素上执行`sigma=9px`。模型输出4K不改变这个输入处理数值。

需要让不同原图尺寸具有接近的相对模糊程度时，可显式使用比例模式：

```bash
python scripts/ref_tools.py blur \
  --input reference_4k.png --output runs/demo_scaled/color_blur.png \
  --sigma 9 --radius-mode relative --reference-long-edge 1536
```

实际sigma = 9 × 输入长边 / 1536。长边3840时为22.5px。
22.5px不是“9px”；记录必须同时保留基准值和实际值。
1536只是示例的模糊标定基准，不是生成尺寸限制。

## 质量边界

线稿和模糊图会删去信息，不能取代原图。
多参考重建可能生成原图不存在的细节，也可能发生身份或结构漂移；
不能把“更清晰”与“更忠实”视作同一件事。
是否改善由并排视觉验收判断，不以“4K”、文件体积或锐度数值代替。
严格证件、证据、医疗或商品真值记录优先使用非生成式修复。

## 交付内容

原生图、预览图、线稿、模糊图、中文提示词、运行参数与验收报告。
可选增加明确标注的放大版。可复用技能包不包含用户人物照片。
本包中的示例只说明流程，不代表已经完成新一轮生图或4K质量验证。
