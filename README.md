YOLOV8停车位识别检测系统  图片数量12416张，xml和txt标签； 2类类别：space-empty，space-occupied；![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b8995f17175c4ba9a7d677510731e7d8.png)
1![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d25f2568757d4301a3511544871999b6.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b0faf2f889594c0b8d655bce7fbaf6ce.png)
1
、![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/571897c210154de1a476bf72f0514917.jpeg)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ed9bcccf30a341eba945b917e165b321.jpeg)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3be43520766541da98366c876c7b84cc.jpeg)
基于YOLOv8的停车位识别系统，完成以下步骤：环境设置、数据准备、模型训练、推理和评估。以下是详细的代码示例和说明。仅供参考学习

### 环境设置

1. **CUDA驱动**：确保你的系统GPU型号的CUDA驱动。
2. **Anaconda安装**：下载并安装[Anaconda](https://www.anaconda.com/products/distribution)，它可以帮助我们管理Python虚拟环境。
3. **创建Python虚拟环境**：
    ```bash
    conda create --name yolo_env python=3.8
    conda activate yolo_env
    ```

4. **安装必要的依赖项**：
    - PyTorch: 根据你的CUDA版本选择合适的PyTorch安装命令，例如：
      ```bash
      pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113
      ```
    - YOLOv8: 使用Ultralytics提供的库来安装YOLOv8。
      ```bash
      pip install ultralytics
      ```
    - OpenCV: 用于图像处理。
      ```bash
      pip install opencv-python
      ```

### 数据准备

假设同学你的
数据集结构如下所示，并且标签文件是YOLO格式（即`.txt`文件），每个文件的第一行表示类别索引，后面是边界框信息（中心x, 中心y, 宽度, 高度）。

```
dataset/
├── images/
│   ├── train/
│   │   ├── img_00001.jpg
│   │   └── ...
│   ├── val/
│   │   ├── img_00001.jpg
│   │   └── ...
├── labels/
│   ├── train/
│   │   ├── img_00001.txt
│   │   └── ...
│   ├── val/
│   │   ├── img_00001.txt
│   │   └── ...
```

同时，需要创建一个`data.yaml`文件来描述数据集的信息：

```yaml
train: path/to/images/train
val: path/to/images/val

nc: 2  # 类别数量
names: ['space-empty', 'space-occupied']  # 类别名称
```

### 训练YOLOv8模型

1. **调用官方预训练模型**：
    ```python
    from ultralytics import YOLO

    model = YOLO('yolov8n.pt')  # 可以根据需要选择不同的模型大小
    ```

2. **训练代码**：
    ```python
    from ultralytics import YOLO
    import os

    # 初始化模型
    model = YOLO('yolov8n.pt')

    # 设置数据集路径
    data_path = os.path.join("path", "to", "your", "data.yaml")

    # 开始训练
    results = model.train(data=data_path, epochs=100, imgsz=640)
    ```

### 推理代码

```python
# 加载训练好的模型
model = YOLO('path/to/best.pt')

# 对新图片进行预测
results = model.predict(source='path/to/new/image.jpg', conf=0.25)

# 显示结果
for result in results:
    boxes = result.boxes
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        class_id = box.cls[0].item()
        label = model.names[class_id]
        print(f"Detected {label} at coordinates ({x1}, {y1}) to ({x2}, {y2})")
```

### 评估代码

```python
# 加载训练好的模型
model = YOLO('path/to/best.pt')

# 在验证集上评估模型性能
metrics = model.val()
print(metrics.box.map)  # 打印mAP值
```

### 构建Web界面

为了构建一个简单的Web界面，可以使用Flask框架。

1. **安装Flask**：
    ```bash
    pip install flask
    ```

2. **创建Flask应用**：
    ```python
    from flask import Flask, request, jsonify
    from PIL import Image
    import io

    app = Flask(__name__)

    @app.route('/predict', methods=['POST'])
    def predict():
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'})

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'})

        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))

        # 进行预测
        results = model.predict(source=img, conf=0.25)

        predictions = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                class_id = box.cls[0].item()
                label = model.names[class_id]
                predictions.append({
                    'label': label,
                    'bbox_2d': [x1, y1, x2, y2],
                    'confidence': box.conf[0].item()
                })

        return jsonify(predictions)

    if __name__ == '__main__':
        app.run(debug=True)
    ```

以上步骤涵盖了从环境设置到构建YOLOv8停车位识别系统的全过程。请根据实际情况调整路径和其他参数。记得在开始之前检查所有依赖是否正确安装，并确保你的数据集格式符合要求。
