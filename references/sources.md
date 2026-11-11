# 技术依据与验证边界

核对日期：2026-11-05。运行时以所选模型、接口和宿主工具的当前文档为准。
以下是实现依据，不是对本流程效果的性能背书。

## Agent Skills规范

`https://agentskills.io/specification`

SKILL.md使用YAML元数据与Markdown正文；可附带scripts、references、assets。
资源按需加载。本包采用该目录结构，避免将全部内容写入生图提示词。

## Pillow高斯模糊

`https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html`

GaussianBlur的radius定义为高斯核标准差，内部用扩展盒式滤波近似高斯核。
本包记录Pillow版本及实际数值，便于复现。不同软件同名参数不保证相同结果。

## Pillow方向与缩放

`https://pillow.readthedocs.io/en/stable/reference/ImageOps.html`

exif_transpose按EXIF方向处理图像。尺寸与比例核对在方向归一化后进行。
本包不默认调用裁切或填充函数去适配模型画幅。

## OpenAI图像生成指南与接口

`https://developers.openai.com/api/docs/guides/image-generation`

`https://developers.openai.com/api/reference/resources/images/methods/generate`

尺寸、质量与参考输入选项随模型和接口不同而变化；auto不作为最大尺寸保证。
指南亦列出角色一致性及构图控制的限制。因此本包保留视觉验收，
不把多参考输入视为身份与几何的硬保证。
本包不写死具体模型尺寸上限，避免文档更新后沿用错误数值。

## 本包设计与实测的区分

O/L/C/P职责、最大尺寸选择策略、默认sigma=9、返修上限2轮和P0/P1/P2验收
是本任务设计，不是供应商推荐参数或已验证的最优组合。
脚本测试验证文件操作、参数计算与尺寸策略，不验证生图模型的审美表现。
测试环境与结果见validation_report.json及TEST_REPORT.md。
