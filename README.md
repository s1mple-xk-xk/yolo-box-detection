# YOLO Project

## 保留内容
- 原始数据与标注：`box_dataset/`
- 数据采集脚本：`capture_box_dataset.py`
- 图片逐张预览脚本：`preview_predict.py`
- 摄像头检测脚本：`webcam_detect.py`
- 官方模型：`yolo26x.pt`、`yolo26n.pt`
- 依赖清单：`requirements.txt`

## 安装
```bash
python3 -m pip install -r requirements.txt
```

## 目录说明
- `box_dataset/images/train`：原始训练图片
- `box_dataset/images/val`：原始验证图片
- `box_dataset/labels/train`：原始训练标签
- `box_dataset/labels/val`：原始验证标签

## 脚本用途
### `capture_box_dataset.py`
打开摄像头采集图片，自动命名并按 80/20 分到 `train/val`。

运行示例：
```bash
python3 capture_box_dataset.py
python3 capture_box_dataset.py --output new_dataset --class-name box --camera 0
```

### `preview_predict.py`
逐张预览图片预测结果，默认使用项目根目录下的 `yolo26x.pt` 和 `box_dataset/images/val`。

运行示例：
```bash
python3 preview_predict.py
python3 preview_predict.py --model yolo26n.pt --images box_dataset/images/val --conf 0.20
```

按键：
- `a`：上一张
- `d`：下一张
- `q`：退出

### `webcam_detect.py`
打开摄像头做实时检测，默认使用项目根目录下的 `yolo26x.pt`。

运行示例：
```bash
python3 webcam_detect.py
python3 webcam_detect.py --model yolo26n.pt --camera 0 --conf 0.25
```

按键：
- `q`：退出

## 怎样训练
### 训练当前原始数据集
使用 `box_dataset/data.yaml` 训练：

```bash
yolo detect train   data=box_dataset/data.yaml   model=yolo26x.pt   epochs=50   imgsz=640   project=runs   name=box_yolo26x
```

如果想改用 `yolo26n.pt`，把 `model=` 改成：

```bash
model=yolo26n.pt
```

### 参数说明
- `data`：数据集配置文件
- `model`：训练起点模型
- `epochs=50`：训练 50 轮
- `imgsz=640`：输入尺寸 640
- `project`：训练结果保存目录
- `name`：本次训练的子目录名

### 训练结果位置
训练完成后，结果会保存在：
- `runs/box_yolo26x/weights/best.pt`：效果最好的模型
- `runs/box_yolo26x/weights/last.pt`：最后一轮模型

### 训练前检查
- 确认 `box_dataset/data.yaml` 路径正确
- 确认 `box_dataset/images` 和 `box_dataset/labels` 数量匹配
- 确认当前环境能执行 `yolo` 命令

## 模型切换
三个脚本都支持命令行参数。常见切换方式：
- 预览脚本：`--model yolo26n.pt`
- 摄像头脚本：`--model yolo26x.pt`
