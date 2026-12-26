# 烟头检测（YOLO26s）

基于 Ultralytics YOLO26 的单类别目标检测项目：把 COCO 标注的烟头数据转换为 YOLO 格式，使用本地 `yolo26s.pt` 预训练权重微调，并支持验证、图片/视频/摄像头推理和模型导出。

> 本目录只交付源码和文档。没有附带训练后的权重、已转换的数据集或测试结果；`datasets/`、`runs/` 会在运行命令后生成。

## 1. 已对接的本地资源

项目默认引用你提供的本地文件，不联网下载模型，也不会修改 `D:\PCB-Vision`：

| 用途 | 默认路径 | 说明 |
| --- | --- | --- |
| YOLO26 源码 | `D:\PCB-Vision\ultralytics-main` | Ultralytics 8.4.254，包含 `yolo26s.yaml` |
| 预训练权重 | `D:\PCB-Vision\weights\yolo26s.pt` | 20,422,725 字节；检测任务；10,009,784 参数；COCO 80 类 |
| 原始数据集 | `D:\同步资料8\05-拓展\项目实战\参考数据集\烟头检测数据集.zip` | 训练 2000 张、验证 200 张、无标注真实场景图 10 张 |
| Python 环境 | `C:\Users\imlgq\.conda\envs\dl_320\python.exe` | Python 3.10.22、torch 2.7.1+cu128、torchvision 0.22.1、CUDA 12.8 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU | 4 GB 显存 |

`run.bat` 会优先使用上面的 `dl_320` 解释器；若该路径不存在，则回退到 PATH 里的 `python`。代码在导入前把本地 `ultralytics-main` 放到 `sys.path` 首位，避免误用其他版本。

如果以后移动了源码、权重或 zip，可设置环境变量（也可在对应命令中传 `--model`、`--zip`）：

```powershell
$env:CIGBUTT_ULTRALYTICS_SOURCE = "E:\new\ultralytics-main"
$env:CIGBUTT_PRETRAINED_WEIGHTS = "E:\new\yolo26s.pt"
$env:CIGBUTT_DATASET_ZIP = "E:\new\烟头检测数据集.zip"
```

`yolo26s.pt` 只是 COCO 预训练权重，能识别 80 个通用类别，不是烟头模型；运行 `train` 后才会得到烟头检测权重。训练时 Ultralytics 会保留骨干网络并自动把检测头从 80 类改为 1 类 `cig_butt`。

## 2. 快速开始（Windows）

在项目目录打开 CMD 或 PowerShell：

```bat
cd /d D:\Deepseek_PCB
run.bat doctor
run.bat prepare
run.bat train
run.bat val
run.bat predict
```

也可以直接调用解释器，或先激活 `dl_320` 后使用 `python`：

```powershell
cd D:\Deepseek_PCB
C:\Users\imlgq\.conda\envs\dl_320\python.exe main.py prepare
C:\Users\imlgq\.conda\envs\dl_320\python.exe main.py train
```

各步骤说明：

1. `doctor`：检查本地源码、PyTorch/CUDA、GPU、预训练权重和数据集配置。
2. `prepare`：读取原始 zip，转换 COCO 标注并生成 `datasets/cigarette_butt/`、`configs/data.yaml`。不改动原始 zip。
3. `train`：默认用 `yolo26s.pt` 训练 100 轮。
4. `val`：自动选取 `runs/train/*/weights/best.pt` 中最新修改的权重，在 200 张验证图上评估；也可用 `--weights` 指定某次训练。
5. `predict`：**无需参数**。默认打开本机摄像头 0 做实时检测，自动选取最新训练权重并弹出实时窗口，按 `q` 退出；用 `--source` 可以改为预测图片、目录或视频。

所有命令都支持 `--help`，例如 `run.bat train --help`。也可用独立入口：`python prepare_dataset.py`、`python train.py`、`python validate.py`、`python predict.py`、`python export.py`。

## 3. 数据集说明

原始 zip 的图片均为 512×512：

| 划分 | 图片 | 标注框 | 用途 |
| --- | ---: | ---: | --- |
| train | 2000 | 2000（每图 1 个） | 训练 |
| val | 200 | 200（每图 1 个） | 验证、计算 mAP |
| real_test | 10 | 0 | 仅作定性推理展示 |

唯一类别是 `cig_butt`，COCO `category_id=1` 映射为 YOLO 类别索引 `0`（id 不要求从 0 连续，脚本按 COCO 的 categories 顺序重映射）。

`prepare` 做了这些检查与转换：

- 检查 train/val 的 image、annotation、category 引用关系、重复 id、重复标签文件名、类别一致性；
- 用 Pillow 核对每张图实际宽高与 COCO 声明尺寸，核对图片是否可读；
- 把 COCO 的 `[x, y, w, h]`（左上角原点）转成 YOLO 归一化 `class cx cy w h`，越界框裁剪到图像边界；
- 没有标注的 train/val 图片生成空 `.txt`（本数据集不存在这种情况）；
- `real_test` 只复制图片，**不写入** `data.yaml` 的 `train/val`，也不用于指标计算。它没有真值，不能报告 mAP；
- 复制原始 `license_agreement.txt`，并在 `dataset_info.json` 记录数量、类别、校验和信息。

转换后的结构：

```text
datasets/cigarette_butt/
├─ images/train/            2000 张 JPG
├─ labels/train/            2000 个 YOLO txt
├─ images/val/              200 张 PNG
├─ labels/val/              200 个 YOLO txt
├─ images/real_test/        10 张 JPG（无标注）
├─ license_agreement.txt
└─ dataset_info.json
```

`configs/data.yaml` 的 `path` 是绝对路径。移动项目目录后，运行 `run.bat prepare --overwrite` 重建配置即可。`--overwrite` 只会删除脚本自己生成、带 `dataset_info.json` 的数据目录。

### 数据与模型许可

- 烟头数据集带有 **ImmersiveLimit.com Non-Commercial, Educational License Agreement**（Copyright 2018 Adam Kelly）：仅限非商业研究和教育用途，再分发需署名 Adam Kelly 并附许可。详见压缩包内 `license_agreement.txt` 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。若用于商业项目，请先自行取得数据授权或更换数据集。
- Ultralytics YOLO26 源码与模型默认按 **AGPL-3.0** 或 Ultralytics Enterprise License 提供；训练得到的模型同样受相应条款约束。内部/闭源商用前请确认授权。

## 4. 训练

### 4.1 修改训练参数

所有常用训练参数集中在 **`D:\Deepseek_PCB\configs\train.yaml`**。每次运行 `train` 都会重新读取这个文件，所以以后调参只需要：

1. 用记事本、VS Code 或 PyCharm 打开 `configs\train.yaml`；
2. 修改其中的值并保存，例如把 `epochs: 100` 改成 `epochs: 150`、把 `batch: 4` 改成 `batch: 2`；
3. 重新运行 `run.bat train`（或 `main.py train`）。

不需要改 Python 代码，也不需要重新运行 `prepare`。YAML 中已包含：数据/权重路径、epochs、imgsz、batch、workers、device、optimizer、lr0、lrf、momentum、weight_decay、warmup_epochs、cos_lr、patience、seed、deterministic、amp、cache、plots、pretrained、close_mosaic、fraction，以及 hsv/翻转/Mosaic/MixUp 等数据增强参数。每个参数旁边的中文注释说明了含义。

```yaml
# configs/train.yaml 示例片段（实际文件包含全部参数）
epochs: 100
imgsz: 640
batch: 4
device: 0
optimizer: auto
lr0: null
```

如果要固定初始学习率，把这两行改为（示例）：

```yaml
optimizer: AdamW
lr0: 0.001
```

注意事项：

- YAML 的布尔值写小写 `true` / `false`，不要加引号；空值写 `null`。
- `data` 等相对路径以 `D:\Deepseek_PCB` 为基准。`model` 默认是 `D:/PCB-Vision/weights/yolo26s.pt`。
- `optimizer: auto` 时会自动选择优化器和学习率，此时 `lr0` 保持 `null`；如果要自己指定 `lr0`，请同时把 `optimizer` 改为 `AdamW` 或 `SGD` 等。
- 如果写错参数名或类型，训练会立即报错并指出是哪个配置项，不会在错误配置下开始训练。
- 输出目录和实验名仍可用命令行 `--project`、`--name`、`--exist-ok` 控制，不写在 `train.yaml` 中。

### 4.2 启动训练

```bat
run.bat train
```

随项目提供的 `train.yaml` 默认值：`epochs=100`、`imgsz=640`、`batch=4`、`workers=4`、`device=0`、`seed=42`、`patience=30`、`close_mosaic=10`、AMP 开启、`optimizer=auto`。`batch=4` 是照顾 4 GB 显存的安全默认值。

命令行参数只覆盖本次运行，不会改写 `train.yaml`。例如：

```bat
run.bat train --batch 2
run.bat train --workers 0
run.bat train --no-amp
run.bat train --no-plots
run.bat train --optimizer AdamW --lr0 0.001
run.bat train --help
```

`run.bat train --help` 会显示从当前 `train.yaml` 读取到的默认值。若显存不足（CUDA out of memory），把 YAML 的 `batch` 或命令行 `--batch` 降到 2 或 1。也可尝试 `--cache`，但会额外占用内存/磁盘。`fraction: 0.02` 只适合快速调试，正式训练保持 `1.0`。

输出在 `runs/train/<name>/`，默认 name 为 `cigarette_butt_yolo26s`：

```text
runs/train/cigarette_butt_yolo26s/
├─ weights/best.pt              验证指标最好的权重
├─ weights/last.pt              最后一轮权重
├─ results.csv                  每轮训练/验证指标
├─ args.yaml                    本次完整训练参数
├─ run_summary.json             本项目追加的摘要（最终权重路径、最终指标）
└─ 曲线/样例图（开启 plots 时）
```

如果同名目录已存在，Ultralytics 默认自动追加序号（如 `cigarette_butt_yolo26s-2`）。请以日志打印的输出路径为准。`val`、`predict` 和 `export` 不传 `--weights` 时会自动选用所有 `runs/train/*/weights/best.pt` 中修改时间最新的一个；想固定用某次训练，可传 `--weights runs\train\<实验目录>\weights\best.pt`，或在训练时加 `--exist-ok` 复用目录（可能覆盖旧结果）。

从最近一次中断的位置续训（只使用 `last.pt`，不要传 `best.pt`）。可以临时用命令行：

```bat
run.bat train --resume runs\train\cigarette_butt_yolo26s\weights\last.pt
```

也可以把 `configs/train.yaml` 里的 `resume` 改成 `runs/train/cigarette_butt_yolo26s/weights/last.pt`，然后运行 `run.bat train`；续训结束后记得把 `resume` 改回 `null`。续训会沿用检查点中的训练参数，修改 YAML 里的 epochs/batch 等不会改变本轮续训设置。

## 5. 验证

```bat
run.bat val
run.bat val --split val
run.bat val --weights runs\train\<某次实验>\weights\best.pt
```

不传 `--weights` 时，自动选取 `runs/train/*/weights/best.pt` 里修改时间最新的一个，因此多次训练产生的 `-2`、`-3` 等目录也能直接用。需要复现某次特定训练时，再显式传入 `--weights`。

输出保存到 `runs/val/cigarette_butt_val/`，其中 `metrics.json` 记录：

- `map50`：IoU=0.5 时的 mAP；
- `map50_95`：IoU 从 0.5 到 0.95（步长 0.05）的平均 mAP，是常用的综合指标；
- `precision`、`recall`：默认在 `conf=0.001` 下统计；
- `per_class_map50_95`：各类别的 mAP50-95；
- `speed_ms_per_image`：预处理、推理、后处理的耗时。

`--nms-free` 可以验证 YOLO26 自带的无 NMS 端到端分支；默认不启用。该分支和默认分支的结果可能不同。

## 6. 摄像头实时检测与推理

### 6.1 直接开启摄像头实时检测

训练出烟头 `best.pt` 后，直接运行（不需要任何参数）：

```bat
run.bat predict
```

或者直接调用 Python 入口，同样不带参数：

```bat
C:\Users\imlgq\.conda\envs\dl_320\python.exe D:\Deepseek_PCB\predict.py
C:\Users\imlgq\.conda\envs\dl_320\python.exe D:\Deepseek_PCB\main.py predict
```

此时默认行为：

- 输入 `--source`：`0`，即本机第一个摄像头
- 权重 `--weights`：自动查找 `runs\train\*\weights\best.pt` 中修改时间最新的 `best.pt`
- 实时窗口 `--show`：摄像头输入默认**开启**，窗口实时显示烟头检测框
- 录制保存 `--save`：摄像头输入默认**关闭**（只显示，不写视频）；需要留存时加 `--save`
- 输出目录：`D:\Deepseek_PCB\runs\predict\camera\`
- 输出内容：`detections.jsonl`（每帧一行检测明细，边检测边写入）、`detections.json`（本次检测结束后的汇总）
- 退出方式：在检测窗口中按 **`q`** 正常退出并写入汇总；也可以在终端按 `Ctrl+C` 终止
- 默认阈值：`conf=0.25`、`iou=0.7`、`imgsz=640`

常用摄像头命令：

```bat
:: 指定第二个摄像头
run.bat predict --source 1

:: 实时显示的同时录制带框视频
run.bat predict --save

:: 不弹出窗口，只后台检测并录制；在终端按 Ctrl+C 结束
run.bat predict --no-show --save

:: 不显示也不保存视频，只在终端输出检测汇总（按 Ctrl+C 结束）
run.bat predict --no-show
```

如果打开摄像头失败，请检查摄像头是否被其他程序占用、Windows 的“相机”权限是否开启，或者尝试 `--source 1`。实时窗口的大小、颜色、置信度阈值可用 `--line-width`、`--conf` 等调整。

### 6.2 预测图片、目录或视频

用同一个烟头模型预测图片/目录/视频时，传入 `--source` 即可（非摄像头输入不会弹窗，默认会保存带框图）：

```bat
:: 整个 real_test 目录（10 张无标注图，仅作定性查看）
run.bat predict --source datasets\cigarette_butt\images\real_test --name real_test

:: 单张图片
run.bat predict --source datasets\cigarette_butt\images\real_test\0000.JPG --name one_image

:: 视频文件（如需实时弹窗，可再加 --show）
run.bat predict --source D:\path\to\video.mp4 --name my_video

:: 临时指定某次训练的权重（不传时自动用最新 best.pt）
run.bat predict --weights runs\train\cigarette_butt_yolo26s-2\weights\best.pt --source datasets\cigarette_butt\images\real_test --name real_test
```

输出在 `runs/predict/<name>/`：带框图片/视频（非摄像头输入默认保存，可用 `--no-save` 关闭）以及 `detections.json`。JSON 中每个目标包含 `class_id`、`class_name`、`confidence` 和像素坐标 `bbox_xyxy`（左上 `x1,y1`，右下 `x2,y2`）。摄像头模式因为帧数不固定，逐帧明细改为实时写入 `detections.jsonl`，`detections.json` 只保存汇总；输入为非摄像头时仍把全部结果放在 `detections.json` 的 `results` 中。

常用参数：`--conf 0.25`、`--iou 0.7`、`--imgsz 640`、`--max-det 100`、`--classes 0`、`--show/--no-show`、`--save/--no-save`、`--save-txt`、`--save-crop`、`--nms-free`、`--line-width`。

## 7. 导出（可选）

导出依赖默认未安装，可先在 `dl_320` 环境按需安装：

```bat
C:\Users\imlgq\.conda\envs\dl_320\python.exe -m pip install -r requirements-export.txt
run.bat export --format onnx
run.bat export --format torchscript
run.bat export --format onnx --nms-free --dynamic --simplify --half
```

不传 `--weights` 时同样自动使用 `runs/train/*/weights/best.pt` 中最新的权重，导出的文件默认位于该权重同目录。ONNX 默认输出仍需要 NMS 后处理；`--nms-free` 导出端到端分支，具体兼容性取决于所安装的 Ultralytics 与导出后端。TensorRT（`--format engine`）要求本机有匹配的 TensorRT。

## 8. Web 可视化界面（Flask + React）

项目内置了一套可直接运行的烟头检测 Web 平台：

- **后端**：`backend/`，Flask REST API，复用根目录 YOLO26 推理与最新 `best.pt`
- **前端**：`frontend/`，React 18 + Vite + Axios，无额外 UI 框架依赖
- **页面**：运行总览、图片检测、实时摄像头、检测记录

### 8.1 一键启动（HTTPS）

双击项目根目录的 `run_web.bat`，或在终端执行：

```bat
cd /d D:\Deepseek_PCB
run_web.bat
```

后端启动并加载模型后会自动打开（首次会显示自签名证书提示，点击“高级 → 继续前往”）：

```text
https://127.0.0.1:5443
```

启动脚本会先等待 Flask 与 YOLO26 模型加载完成（通常约 5~10 秒），确认 HTTPS `/api/health` 可访问后才打开浏览器。请保持 `run_web.bat` 的终端窗口开启；关闭该窗口或按 `Ctrl+C` 会停止 Web 服务。如果浏览器没有自动打开，等终端显示访问地址后手动打开 `https://127.0.0.1:5443`。

Web 服务默认同时监听两个端口：

- **HTTPS `5443`**：主要页面与 API，摄像头功能必须使用这个地址。浏览器只允许 `localhost` 或 HTTPS 页面调用摄像头。
- **HTTP `5000`**：仅用于兼容旧地址，收到请求会 302 自动跳转到 `https://<同一主机>:5443`。

后端会使用 Git 自带的 OpenSSL 在 `backend\certs\` 自动生成包含 `localhost`、`127.0.0.1` 和本机局域网 IP 的自签名证书；网络变化后会自动重建。自签名证书仅用于本地/局域网，不应作为公网服务证书。

Flask 会优先托管 `frontend\dist\` 中已构建好的前端页面，同时提供 `/api/*` 接口。也可以手动启动：

```bat
C:\Users\imlgq\.conda\envs\dl_320\python.exe D:\Deepseek_PCB\backend\app.py
```

Web 端功能：

1. **运行总览**：累计检测次数/烟头数量、平均推理耗时、近 7 天趋势、最近检测、模型与 GPU 状态。
2. **图片检测**：拖拽/选择图片，可调 `conf`、`iou`、`imgsz`，显示带框图、目标明细和置信度，自动保存历史记录。
3. **实时摄像头**：浏览器请求摄像头权限，逐帧上传给 Flask（`/api/detection/frame`），返回检测框并叠加到浏览器画面，显示 FPS、推理耗时、当前目标数；支持抓拍当前带框画面。实时帧不写入历史，避免大量垃圾数据。
4. **检测记录**：搜索、分页、查看大图与明细、下载结果图、清空历史记录。

### 8.2 让同一局域网的其他电脑打开自己的摄像头

其他访问者使用的是**自己电脑的浏览器和摄像头**，只是把压缩后的临时帧发给本机 Flask 做推理。操作步骤：

1. 运行 Web 服务的电脑与访问者电脑连接**同一个 Wi-Fi / 局域网**（不要连“访客网络”，部分路由器开启了“AP 隔离/客户端隔离”会禁止设备互访）。
2. 本机双击 `run_web.bat` 并保持终端窗口打开。终端会打印局域网访问地址，例如：

   ```text
   同一 Wi-Fi/局域网的其他电脑访问：
     https://10.254.1.8:5443
   ```

   摄像头页面顶部也会显示当前可复制的局域网地址。IP 由路由器 DHCP 分配，以终端/页面实时显示的为准。
3. 在**其他电脑**的 Chrome / Edge 地址栏输入上面的 `https://<本机局域网IP>:5443`。**不要输入 `127.0.0.1`**，那表示访问者自己的电脑；也不要漏掉 `https`。
4. 首次打开会提示自签名证书不受信任。点击 **“高级” → “继续前往 <IP>（不安全）”**。这是局域网内自行签发的证书，浏览器明确提示属正常。
5. 进入“实时摄像头”页面，点击“开启摄像头”，在浏览器弹窗中点击“允许”。现在访问者的浏览器会请求**访问者自己电脑的摄像头**，检测框会叠加在访问者的实时画面上；推理在运行 Flask 的电脑上完成。

常见排查：

- 第一次启动时 Windows 可能弹出“Windows Defender 防火墙已阻止此应用的部分功能”，请勾选 **专用网络** 并点击“允许访问”。若没有弹窗或仍连不上，双击项目根目录的 `allow_lan_firewall.bat`，在系统管理员确认框中允许后，它会为“专用网络”添加入站规则：TCP **5443**（HTTPS）与 TCP **5000**（HTTP 跳转）；不会对公网配置文件开放。也可以在 Windows 防火墙中手动放行。
- 访问者能打开页面但点击“开启摄像头”无反应：确认地址是 `https://` 开头；确认浏览器没有禁用摄像头权限；确认本机与服务器在同一网段且没有 AP 隔离。
- 用旧地址 `http://<IP>:5000` 访问会自动跳转到 `https://<IP>:5443`；若浏览器拦截跳转，请手动输入 HTTPS 地址。
- 电脑 IP 变化后，原链接失效，以终端或摄像头页面显示的新地址为准；证书也会按新 IP 自动重建。
- 本 Web 服务没有登录鉴权，只适合在可信的家庭/实验室局域网使用，不要把 5443 端口直接映射到公网。需要公网访问时，请在前面加带正式证书的反向代理或内网穿透 HTTPS 服务。

### 8.3 前端开发模式

如果修改了 React 源码，可在 `frontend` 目录启动 Vite 开发服务器（已安装 `node_modules`）：

```bat
cd /d D:\Deepseek_PCB\frontend
npm run dev
```

打开 `http://127.0.0.1:5173`（Vite 开发服务器在 localhost 下也可调用本机摄像头）。Vite 会把 `/api`、`/uploads`、`/results` 代理到 `https://127.0.0.1:5443` 的 Flask HTTPS 后端，并自动忽略自签名证书校验（见 `frontend/vite.config.js`）。

修改完前端后，重新生成 Flask 托管的生产文件：

```bat
cd /d D:\Deepseek_PCB\frontend
npm run build
```

然后刷新 `https://127.0.0.1:5443` 即可（或重启 `run_web.bat`）。

前端 API 地址可用 `frontend/.env` 里的 `VITE_API_BASE_URL` 覆盖；默认使用同源相对路径（开发模式走 Vite 代理）。

### 8.4 Flask API 约定

所有 JSON 响应格式为 `{ "code": 200, "message": "...", "data": ... }`：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 服务、模型、权重、GPU、类别、上传限制，以及 `access.lan_urls` 局域网访问地址 |
| GET | `/api/stats` | 历史统计与近 7 天趋势 |
| POST | `/api/detection/predict` | 表单字段 `image`（必填）、`conf`、`iou`、`imgsz`；保存上传图、带框结果图和历史 |
| POST | `/api/detection/frame` | 表单字段 `image`（必填）；只返回检测结果，不保存文件/历史，供实时摄像头使用 |
| GET | `/api/records?limit=60` | 最近检测记录 |
| GET | `/api/detection/result/<id>` | 单条记录详情 |
| DELETE | `/api/records` | 清空历史记录（不删除已保存图片） |
| GET | `/uploads/<filename>` | 上传的原始图片 |
| GET | `/results/<filename>` | 检测结果图 |

图片检测/摄像头帧检测的目标字段：`class_id`、`class_name`（`cig_butt`）、`confidence`、`bbox`（像素坐标 `[x1,y1,x2,y2]`）。

后端历史记录保存在 `backend\data\records.db`（SQLite），上传图在 `backend\uploads`，带框图在 `backend\results`，HTTPS 证书在 `backend\certs`。这些运行产物已加入 `.gitignore`。

后端还会按以下顺序查找烟头模型权重：环境变量 `CIGBUTT_API_WEIGHTS`（如设置）→ `runs/train/*/weights/best.pt` 中修改时间最新的一个。默认推理设备为 GPU 0（无 CUDA 时回退 CPU），可用 `CIGBUTT_API_DEVICE=cpu` 覆盖。

新环境安装 Web 后端依赖：

```bat
pip install -r backend\requirements.txt
```

## 9. 项目结构

```text
D:\Deepseek_PCB\
├─ main.py                      统一入口（prepare/train/val/predict/export/doctor）
├─ prepare_dataset.py           独立数据转换入口
├─ train.py / validate.py       独立训练 / 验证入口
├─ predict.py / export.py       独立推理 / 导出入口
├─ run.bat                      自动选用 dl_320 解释器的 Windows 启动脚本
├─ run_web.bat                  ★ 启动 Flask + React Web 平台的 Windows 脚本
├─ allow_lan_firewall.bat       （可选）管理员方式添加局域网入站防火墙规则
├─ requirements.txt             基础 Python 依赖
├─ requirements-export.txt      可选的 ONNX 导出依赖
├─ README.md
├─ THIRD_PARTY_NOTICES.md
├─ backend/
│  ├─ app.py                    Flask API、静态文件托管、上传/检测/历史接口
│  ├─ detector.py               YOLO26 推理封装（复用根目录源码和最新权重）
│  ├─ db.py                     SQLite 历史记录与统计
│  ├─ certs.py                  局域网 HTTPS 自签名证书自动生成（OpenSSL）
│  └─ requirements.txt          Web 后端依赖
├─ scripts/allow_lan_firewall.ps1  供 allow_lan_firewall.bat 调用的防火墙规则脚本
├─ frontend/
│  ├─ package.json / vite.config.js / index.html
│  ├─ public/favicon.svg
│  ├─ src/
│  │  ├─ App.jsx                侧边栏、顶部状态栏、路由
│  │  ├─ api.js                 Axios API 客户端
│  │  ├─ utils.js               格式化/下载工具
│  │  ├─ styles.css             完整响应式样式
│  │  ├─ components/            UI 组件与检测目标列表
│  │  └─ pages/                 Dashboard / ImageDetect / CameraLive / Records
│  ├─ dist/                     已构建的生产前端（Flask 直接托管）
│  └─ node_modules/             已安装依赖（Vite 开发/重建用）
├─ configs/train.yaml           ★ 训练参数配置（随时修改，保存后重新 train 即生效）
├─ configs/data.example.yaml    data.yaml 示例（实际配置由 prepare 生成）
├─ src/cigarette_butt/
│  ├─ config.py                 本地源码、权重、zip 与输出默认路径
│  ├─ runtime.py                本地 ultralytics-main 加载与错误处理
│  ├─ prepare_dataset.py        COCO -> YOLO、校验、统计
│  ├─ train.py                  YOLO26s 微调
│  ├─ validate.py               mAP 指标
│  ├─ predict.py                推理与 JSON 明细
│  ├─ export.py                 模型导出
│  └─ doctor.py                 环境自检
└─ tests/test_prepare_dataset.py 数据转换的单元测试（可选）
```

生成目录：`datasets/`（转换后数据）、`runs/`（训练/验证/推理结果）、`backend/data`、`backend/uploads`、`backend/results`。`.gitignore` 已忽略这些目录、`configs/data.yaml`、`frontend/node_modules`、`frontend/dist` 与 `__pycache__`。

## 10. 新环境安装（可选）

本机现有 `dl_320` 已具备运行依赖，无需安装。若把源码复制到新机器：先安装与本机 CUDA 匹配的 PyTorch/torchvision，然后安装本地 Ultralytics 和基础依赖：

```bat
pip install -e D:\PCB-Vision\ultralytics-main
pip install -r requirements.txt
```

注意：本地源码要求 `ultralytics==8.4.254`；`requirements.txt` 与本机环境一致。若新环境的 torch 是 CPU 版，可运行但训练很慢；GPU 训练需要 CUDA 版 PyTorch。数据转换本身只依赖 Pillow 和 PyYAML。
