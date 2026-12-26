# 第三方组件与数据许可说明

本项目只包含自行编写的训练/数据转换/推理脚本，运行时引用以下第三方组件和资源：

## 1. 烟头检测数据集

- 名称：ImmersiveLimit Cigarette Butt Dataset（用户提供的压缩包 `烟头检测数据集.zip`）
- 作者/许可方：Adam Kelly（ImmersiveLimit.com），Copyright 2018
- 项目地址：http://www.immersivelimit.com
- 许可：ImmersiveLimit.com Non-Commercial, Educational License Agreement
- 原始许可文件：数据集 zip 内的 `license_agreement.txt`；运行 `prepare` 后会复制到 `datasets/cigarette_butt/license_agreement.txt`

许可要点（以原始许可全文为准）：

- 仅允许非商业研究和教育用途；
- 教育课程和教程中使用时须适当署名；
- 再分发内容时须署名 Adam Kelly 并链接到 www.immersivelimit.com，同时附带许可全文；
- 内容按“现状”提供，不附带担保。

因此，如果本项目用于商业产品、商业服务或闭源交付，请先取得数据集权利人的许可，或替换为有相应授权的数据集。

数据集的 `real_test` 目录没有标注，项目不把它当作带指标的测试集。

## 2. Ultralytics YOLO26

- 本地源码：`D:\PCB-Vision\ultralytics-main`（Ultralytics 8.4.254）
- 本地权重：`D:\PCB-Vision\weights\yolo26s.pt`
- 项目地址：https://github.com/ultralytics/ultralytics
- 文档：https://docs.ultralytics.com/models/yolo26/
- 许可：GNU Affero General Public License v3.0（AGPL-3.0）或 Ultralytics Enterprise License

本地源码目录自带原始 `LICENSE`。本项目不分发 Ultralytics 源码或权重，只在运行时加载。网络服务、分发或商业使用训练产物前，请根据 Ultralytics 的许可条款确认义务；AGPL-3.0 通常要求向用户提供对应源代码，闭源商业用途通常需要 Enterprise License。

## 3. PyTorch、torchvision 及其他 Python 依赖

运行时还会使用 PyTorch、torchvision、OpenCV、Pillow、NumPy、PyYAML 等，它们分别遵循各自项目的开源许可，详见 `dl_320` 环境中对应包的元数据。导出功能可选使用 ONNX、ONNX Runtime、onnxslim 等组件，其许可同样以各自项目为准。

本说明不是法律意见；如有商业使用计划，请咨询相关权利人。

