# 图像处理桌面应用

这是一个基于React前端和Flask后端的图像处理应用，支持拖拽上传图片，使用深度学习模型进行目标检测和图像标注。

## 功能特性

- 🖼️ **拖拽上传图片**：支持JPG、PNG、GIF、BMP格式
- 📁 **位置框信息文件上传**：支持TXT格式的位置框信息文件
- 🤖 **模型A - 目标检测**：检测图片中的目标并生成位置框信息
- 🎨 **模型B - 图像标注**：根据位置框信息生成标注图片
- 💾 **文件下载**：支持下载处理结果和位置框信息文件
- 📱 **响应式设计**：现代化的用户界面

## 项目结构

```
Cursor_test/
├── backend/                 # 后端Flask应用
│   ├── app.py              # 主应用文件
│   ├── models/             # 模型接口
│   │   ├── __init__.py
│   │   ├── model_a.py      # 模型A接口（目标检测）
│   │   └── model_b.py      # 模型B接口（图像标注）
│   ├── uploads/            # 上传文件存储
│   └── results/            # 处理结果存储
├── frontend/               # 前端React应用
│   ├── public/
│   │   └── index.html
│   ├── src/
│   │   ├── components/     # React组件
│   │   │   ├── ImageUploader.js
│   │   │   ├── BoundingBoxUploader.js
│   │   │   ├── ImageProcessor.js
│   │   │   └── ResultViewer.js
│   │   ├── App.js
│   │   ├── index.js
│   │   └── index.css
│   └── package.json
├── requirements.txt        # Python依赖
└── README.md
```

## 安装和运行

### 1. 安装后端依赖

```bash
pip install -r requirements.txt
```

### 2. 启动后端服务

```bash
cd backend
python app.py
```

后端服务将在 `http://localhost:5000` 启动

### 3. 安装前端依赖

```bash
cd frontend
npm install
```

### 4. 启动前端服务

```bash
npm start
```

前端应用将在 `http://localhost:3000` 启动

## 使用说明

### 步骤1：上传图片
- 拖拽图片文件到上传区域，或点击选择文件
- 支持JPG、PNG、GIF、BMP格式

### 步骤2：上传位置框信息（可选）
- 如果已有位置框信息文件，可以拖拽上传
- 文件格式：每行一个位置框，格式为 `x,y,width,height,confidence,class_name`

### 步骤3：图像处理
- **模型A**：点击"运行模型A - 目标检测"按钮
  - 检测图片中的目标
  - 生成位置框信息
  - 自动保存为TXT文件
- **模型B**：点击"运行模型B - 图像标注"按钮
  - 根据位置框信息生成标注图片
  - 在原始图片上绘制检测框

### 步骤4：查看结果
- 查看原始图片和标注结果的对比
- 下载处理结果文件
- 查看位置框详细信息

## API接口

### 图片上传
- `POST /api/upload-image`
- 上传图片文件

### 位置框信息上传
- `POST /api/upload-bounding-boxes`
- 上传TXT格式的位置框信息文件

### 模型A处理
- `POST /api/process-with-model-a`
- 使用模型A进行目标检测

### 模型B处理
- `POST /api/process-with-model-b`
- 使用模型B进行图像标注

### 文件下载
- `GET /api/download/<filename>`
- 下载处理结果文件

## 模型接口说明

### 模型A (model_a.py)
- 输入：图片数组 (numpy.ndarray)
- 输出：位置框信息列表
- 格式：`[{'x': int, 'y': int, 'width': int, 'height': int, 'confidence': float, 'class_name': str}]`

### 模型B (model_b.py)
- 输入：图片数组 + 位置框信息列表
- 输出：标注后的图片数组
- 功能：在图片上绘制位置框和标签

## 自定义模型

要使用你自己的深度学习模型，请修改以下文件：

1. `backend/models/model_a.py` - 替换目标检测模型
2. `backend/models/model_b.py` - 替换图像标注模型

确保模型接口与现有代码兼容，或者修改相应的API调用代码。

## 技术栈

- **后端**：Flask, OpenCV, NumPy
- **前端**：React, Styled Components, React Dropzone
- **通信**：RESTful API, JSON

## 注意事项

- 确保后端服务在启动前端之前运行
- 图片文件大小建议不超过10MB
- 位置框信息文件使用UTF-8编码
- 处理大图片时可能需要较长时间

## 故障排除

1. **前端无法连接后端**：检查后端服务是否在5000端口运行
2. **文件上传失败**：检查文件格式和大小
3. **模型处理失败**：检查模型文件路径和依赖
4. **图片显示异常**：检查图片格式是否支持

## 许可证

MIT License 

🎯 主要功能
拖拽上传图片 - 支持JPG、PNG、GIF、BMP格式
位置框信息文件上传 - 支持TXT格式文件
模型A处理 - 目标检测，生成位置框信息
模型B处理 - 图像标注，生成标注图片
文件下载 - 下载处理结果和位置框信息
��️ 项目结构
后端：Flask API + 模型接口
前端：React + 现代化UI
文件处理：支持图片和TXT文件上传
结果展示：并排显示原图和标注结果
🚀 快速启动
安装依赖：
Apply to README.md
Run
启动后端：
Apply to README.md
Run
启动前端：
Apply to README.md
Run
�� 自定义模型
你只需要修改这两个文件来集成你的深度学习模型：
backend/models/model_a.py - 替换为你的目标检测模型
backend/models/model_b.py - 替换为你的图像标注模型
�� 使用流程
拖拽图片到界面
（可选）上传位置框信息文件
点击"运行模型A"进行目标检测
点击"运行模型B"生成标注图片
查看结果并下载文件
这个应用提供了完整的用户界面和文件处理功能，你只需要将示例模型替换为你的实际深度学习模型即可！