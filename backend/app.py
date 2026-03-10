
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import uuid
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
import cv2
import base64
import io
import json
import sys
from models.model_a import ModelA
from models.model_b import ModelB
from typing import List, Dict, Any

import torch
import torch.nn.functional as F

from models.MedSAM_Inference_1 import medsam_inference
from models.MedSAM.segment_anything import sam_model_registry
from models.MedSAM.sam_lora_image_encoder import LoRA_Sam
# from models.statistical_test import compute_all_scores_for_folder


app = Flask(__name__)
CORS(app)

# 获取应用根目录
def get_app_root():
    if getattr(sys, 'frozen', False):
        # 打包后的路径
        if hasattr(sys, '_MEIPASS'):
            # PyInstaller单文件模式，数据在临时目录中
            return sys._MEIPASS
        else:
            # PyInstaller目录模式
            return os.path.dirname(sys.executable)
    else:
        # 开发环境路径
        return os.path.dirname(os.path.abspath(__file__))

# 配置上传文件夹
APP_ROOT = get_app_root()
UPLOAD_FOLDER = os.path.join(APP_ROOT, 'uploads')
RESULT_FOLDER = os.path.join(APP_ROOT, 'results')
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
ALLOWED_TXT_EXTENSIONS = {'txt'}

# 确保文件夹存在
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

MEDSAM_DIR = os.path.join(APP_ROOT, 'models', 'MedSAM')
MEDSAM_LORA_CKPT = os.path.join(MEDSAM_DIR, 'medsam_lora_best.pth')
MEDSAM_BASE_CKPT = os.path.join(MEDSAM_DIR, 'medsam_vit_b.pth')

# 初始化模型
model_a = ModelA()
model_b = ModelB()

_medsam_model = None
_medsam_device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
def get_medsam_model():
    global _medsam_model
    if _medsam_model is not None:
        return _medsam_model
    
    if os.path.exists(MEDSAM_LORA_CKPT) and os.path.exists(MEDSAM_BASE_CKPT):
        base_sam = sam_model_registry["vit_b"](checkpoint=MEDSAM_BASE_CKPT)
        model = LoRA_Sam(base_sam, r=16)
        model.load_lora_parameters(MEDSAM_LORA_CKPT)
        model = model.to(_medsam_device).eval()
        _medsam_model = model
        print(f"MedSAM模型已加载，设备: {_medsam_device}")
    else:
        print(f"MedSAM模型权重文件不存在: {MEDSAM_LORA_CKPT} 或 {MEDSAM_BASE_CKPT}")
        raise FileNotFoundError("MedSAM模型权重文件不存在")
    return _medsam_model

def _preprocess_to_1024(img_bgr: np.ndarray):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    H,W = img_rgb.shape[:2]
    img_1024 = cv2.resize(img_rgb, (1024, 1024), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    img_1024 = img_1024 / 255.0
    img_1024 = (img_1024 - img_1024.min()) / max(1e-8, img_1024.max() - img_1024.min())
    img_tensor = torch.from_numpy(img_1024).permute(2, 0, 1).unsqueeze(0).to(_medsam_device).float()
    return img_tensor, H, W

def _medsam_embed(model, img_tensor):
    if hasattr(model, 'sam'):
        return model.sam.image_encoder(img_tensor)
    else:
        out = model.image_encoder(img_tensor)
    if isinstance(out,(list,tuple)):
        out = out[0]
    return model.image_encoder(img_tensor)

def generate_mask_with_medsam(image_path: str,boxes,output_path: str):
    """
    使用 MedSAM_Inference.medsam_inference 对多个框进行真实分割并合并保存。
    boxes 支持:
      - dict: {'x','y','width','height'}
      - 或 list: [x1,y1,x2,y2]
    返回: 保存后的 base64 PNG 字符串
    """
    image = cv2.imread(image_path)
    if image is None:
        raise RuntimeError("无法读取图片")

    H, W = image.shape[:2]
    if not boxes:
        mask = np.zeros((H, W), dtype=np.uint8)
        ok, buf = cv2.imencode('.png', mask)
        if not ok: raise RuntimeError("PNG 编码失败")
        cv2.imwrite(output_path, mask)
        return base64.b64encode(buf).decode('utf-8')

    model = get_medsam_model()
    img_tensor, H0, W0 = _preprocess_to_1024(image)
    with torch.no_grad():
        img_embed = _medsam_embed(model, img_tensor)
        if isinstance(img_embed, torch.Tensor):
            img_embed = img_embed.to(_medsam_device, dtype=torch.float32)
        else:
        # 列表模式：把每层特征都转到正确设备/精度
            img_embed = [t.to(_medsam_device, dtype=torch.float32) for t in img_embed]

    # 逐框推理并合并
    merged = np.zeros((H, W), dtype=np.uint8)
    for b in boxes:
        if isinstance(b, dict):
            x1, y1 = int(b['x']), int(b['y'])
            x2, y2 = x1 + int(b['width']), y1 + int(b['height'])
        else:
            x1, y1, x2, y2 = map(int, b)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        # 转 1024 坐标
        box_1024 = [x1 / W * 1024.0, y1 / H * 1024.0, x2 / W * 1024.0, y2 / H * 1024.0]
        # 直接调用 MedSAM_Inference.py 的函数
        seg = medsam_inference(model, img_embed, [box_1024], H, W)  # 返回 0/1
        seg_uint8 = (seg.astype(np.uint8) * 255)
        merged = np.maximum(merged, seg_uint8)

    ok, buf = cv2.imencode('.png', merged)
    if not ok:
        raise RuntimeError("PNG 编码失败")
    cv2.imwrite(output_path, merged)
    return base64.b64encode(buf).decode('utf-8')

@app.route('/api/generate-mask', methods=['POST'])
def generate_mask():
    """生成分割掩码"""
    try:
        data = request.get_json(silent=True) or{}
        image_filename = data.get('image_filename')
        boxes_filename = data.get('boxes_filename')
        boxes_inline = data.get('bounding_boxes')

        if not image_filename:
            return jsonify({'error': '缺少图片文件名'}), 400

        image_path = os.path.join(UPLOAD_FOLDER, image_filename)
        if not os.path.exists(image_path):
            return jsonify({'error': '图片文件不存在'}), 404
        
        # 获取 boxes
        boxes = []
        if boxes_inline and isinstance(boxes_inline, list):
            boxes = boxes_inline
        elif boxes_filename:
            candidates = [
                os.path.join(UPLOAD_FOLDER, boxes_filename),
                os.path.join(RESULT_FOLDER, boxes_filename),
            ]
            txt_path = next((p for p in candidates if os.path.exists(p)), None)
            if not txt_path:
                return jsonify({"success": False, "error": f"边界框文件 {boxes_filename} 不存在"}), 404
            boxes = parse_bounding_boxes_file(txt_path)
        
        # 输出文件名
        original_name = image_filename.rsplit('.', 1)[0]
        result_filename = f"mask_{original_name}.png"
        result_path = os.path.join(RESULT_FOLDER, result_filename)

        img_b64 = generate_mask_with_medsam(image_path, boxes, result_path)

        # 叠加红色半透明遮罩到原图
        orig = cv2.imread(image_path)
        mask_img = cv2.imread(result_path, cv2.IMREAD_GRAYSCALE)
        if orig is None or mask_img is None:
            return jsonify({"success": False, "error": "生成叠加图失败：原图或掩码读取失败"}), 500

        color = np.zeros_like(orig)
        color[mask_img > 0] = (0, 0, 255)  # BGR: 红色
        overlay = cv2.addWeighted(orig, 1.0, color,1.0, 0)

        overlay_filename = f"overlay_{original_name}.png"
        overlay_path = os.path.join(RESULT_FOLDER, overlay_filename)
        cv2.imwrite(overlay_path, overlay)
        _, overlay_buf = cv2.imencode('.png', overlay)
        overlay_b64 = base64.b64encode(overlay_buf).decode('utf-8')

        # 保存预测结果用于后续评估
        # 创建预测结果文件夹
        pred_folder = os.path.join(RESULT_FOLDER, f"predictions_{original_name}")
        os.makedirs(pred_folder, exist_ok=True)
        
        # 将生成的掩码保存到预测文件夹中，按照评估脚本期望的命名格式
        pred_result_path = os.path.join(pred_folder, f"seg_1_0.png")  # 示例命名
        cv2.imwrite(pred_result_path, mask_img)

        return jsonify({
            "success": True,
            "mask_image": img_b64,
            "result_filename": result_filename,
            "overlay_image": overlay_b64,
            "overlay_filename": overlay_filename
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

def allowed_image_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS

def allowed_txt_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_TXT_EXTENSIONS

@app.route('/api/upload-image', methods=['POST'])
def upload_image():
    """处理图片上传"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': '没有文件上传'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400
        
        if file and allowed_image_file(file.filename):
            # 生成唯一文件名
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4()}_{filename}"
            filepath = os.path.join(UPLOAD_FOLDER, unique_filename)
            
            # 保存文件
            file.save(filepath)
            
            return jsonify({
                'success': True,
                'filename': unique_filename,
                'filepath': filepath
            })
        
        return jsonify({'error': '不支持的文件格式'}), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/upload-bounding-boxes', methods=['POST'])
def upload_bounding_boxes():
    """处理位置框信息文件上传"""
    try:
        if 'txt_file' not in request.files:
            return jsonify({'error': '没有文件上传'}), 400
        
        file = request.files['txt_file']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400
        
        if file and allowed_txt_file(file.filename):
            # 生成唯一文件名
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4()}_{filename}"
            filepath = os.path.join(UPLOAD_FOLDER, unique_filename)
            
            # 保存文件
            file.save(filepath)
            
            # 读取并解析txt文件内容
            bounding_boxes = parse_bounding_boxes_file(filepath)
            
            return jsonify({
                'success': True,
                'filename': unique_filename,
                'filepath': filepath,
                'bounding_boxes': bounding_boxes
            })
        
        return jsonify({'error': '不支持的文件格式'}), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def parse_bounding_boxes_file(filepath):
    """解析位置框信息文件"""
    bounding_boxes = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        # 假设文件格式为：x,y,width,height,confidence,class_name
                        parts = line.split(',')
                        if len(parts) >= 4:
                            # 确保所有数值都是有效的
                            x = float(parts[0])
                            y = float(parts[1])
                            width = float(parts[2])
                            height = float(parts[3])
                            
                            # 验证数值范围
                            if x < 0 or y < 0 or width <= 0 or height <= 0:
                                print(f"警告：第{line_num}行包含无效的坐标值: {line}")
                                continue
                                
                            box = {
                                'x': int(x),
                                'y': int(y),
                                'width': int(width),
                                'height': int(height),
                                'confidence': float(parts[4]) if len(parts) > 4 else 1.0,
                                'class_name': parts[5] if len(parts) > 5 else 'unknown'
                            }
                            bounding_boxes.append(box)
                        else:
                            print(f"警告：第{line_num}行格式不正确: {line}")
                    except ValueError as ve:
                        print(f"警告：第{line_num}行包含无效数值: {line}, 错误: {ve}")
                        continue
    except Exception as e:
        print(f"解析文件错误: {e}")
    
    return bounding_boxes

@app.route('/api/process-with-model-a', methods=['POST'])
def process_with_model_a():
    """使用模型A处理图片生成位置框"""
    try:
        data = request.json
        filename = data.get('filename')
        
        if not filename:
            return jsonify({'error': '缺少文件名'}), 400
        
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        
        if not os.path.exists(filepath):
            return jsonify({'error': '文件不存在'}), 404
        
        # 读取图片
        image = cv2.imread(filepath)
        if image is None:
            return jsonify({'error': '无法读取图片'}), 400
        
        # 模型A：生成位置框信息
        bounding_boxes = model_a.predict(image)
        
        # 保存位置框信息到txt文件
        txt_filename = f"boxes_{filename.rsplit('.', 1)[0]}.txt"
        txt_filepath = os.path.join(RESULT_FOLDER, txt_filename)
        
        with open(txt_filepath, 'w', encoding='utf-8') as f:
            for box in bounding_boxes:
                line = f"{box['x']},{box['y']},{box['width']},{box['height']},{box['confidence']},{box['class_name']}\n"
                f.write(line)
        
        return jsonify({
            'success': True,
            'bounding_boxes': bounding_boxes,
            'txt_filename': txt_filename,
            'txt_filepath': txt_filepath
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/process-with-model-b', methods=['POST'])
def process_with_model_b():
    """使用模型B处理图片和位置框信息生成标注图片"""
    try:
        data = request.json
        image_filename = data.get('image_filename')
        bounding_boxes = data.get('bounding_boxes', [])
        
        print(f"调试信息 - 开始处理模型B: 图片={image_filename}, 检测框数量={len(bounding_boxes)}")
        print(f"调试信息 - 检测框数据: {bounding_boxes}")
        
        if not image_filename:
            return jsonify({'error': '缺少图片文件名'}), 400
        
        filepath = os.path.join(UPLOAD_FOLDER, image_filename)
        
        if not os.path.exists(filepath):
            return jsonify({'error': '图片文件不存在'}), 404
        
        # 读取图片
        image = cv2.imread(filepath)
        if image is None:
            return jsonify({'error': '无法读取图片'}), 400
        
        print(f"调试信息 - 图片读取成功，形状: {image.shape}")
        
        # 模型B：生成标注图片
        try:
            print("调试信息 - 调用模型B.predict...")
            annotated_image = model_b.predict(image, bounding_boxes)
            print(f"调试信息 - 模型B处理完成，结果图片形状: {annotated_image.shape}")
        except Exception as model_error:
            print(f"模型B处理失败: {model_error}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'模型B处理失败: {str(model_error)}'}), 500
        
        # 保存结果图片
        result_filename = f"annotated_{image_filename}"
        result_path = os.path.join(RESULT_FOLDER, result_filename)
        cv2.imwrite(result_path, annotated_image)
        
        # 将结果图片转换为base64
        _, buffer = cv2.imencode('.jpg', annotated_image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'result_image': img_base64,
            'result_filename': result_filename
        })
    
    except Exception as e:
        print(f"process_with_model_b 发生异常: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/download/<filename>')
def download_result(filename):
    """下载结果文件"""
    try:
        print(f"下载请求: {filename}")
        
        # 尝试从结果文件夹下载
        result_filepath = os.path.join(RESULT_FOLDER, filename)
        upload_filepath = os.path.join(UPLOAD_FOLDER, filename)
        
        if os.path.exists(result_filepath):
            filepath = result_filepath
            print(f"从结果文件夹找到文件: {filepath}")
        elif os.path.exists(upload_filepath):
            filepath = upload_filepath
            print(f"从上传文件夹找到文件: {filepath}")
        else:
            print(f"文件不存在: {filename}")
            print(f"结果文件夹内容: {os.listdir(RESULT_FOLDER)}")
            print(f"上传文件夹内容: {os.listdir(UPLOAD_FOLDER)}")
            return jsonify({'error': f'文件 {filename} 不存在'}), 404
        
        # 获取文件信息
        file_size = os.path.getsize(filepath)
        print(f"文件大小: {file_size} 字节")
        
        # 设置正确的MIME类型
        if filename.lower().endswith('.txt'):
            mimetype = 'text/plain'
        elif filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            mimetype = 'image/jpeg' if filename.lower().endswith(('.jpg', '.jpeg')) else 'image/png'
        else:
            mimetype = 'application/octet-stream'
        
        print(f"MIME类型: {mimetype}")
        
        return send_file(
            filepath, 
            as_attachment=True,
            download_name=filename,
            mimetype=mimetype
        )
        
    except Exception as e:
        print(f"下载文件时出错: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500
# @app.route('/api/evaluate-model', methods=['GET','POST'])
# def evaluate_model():
#     """评估模型性能"""
#     try:
#         data = request.get_json()
#         image_filename = data.get('image_filename')
        
#         if not image_filename:
#             return jsonify({'success': False, 'error': '缺少图像文件名'}), 400
        
#         # 根据您的项目结构确定预测结果和真实标签的路径
#         # 这里需要根据实际情况调整路径
#         original_name = image_filename.rsplit('.', 1)[0]
#         pred_folder = os.path.join(RESULT_FOLDER, f"predictions_{original_name}")
#         gt_folder = os.path.join(UPLOAD_FOLDER, f"gt_{original_name}")
        
#         # 检查路径是否存在
#         if not os.path.exists(pred_folder):
#             return jsonify({'success': False, 'error': f'预测结果文件夹不存在: {pred_folder}'}), 404
            
#         if not os.path.exists(gt_folder):
#             return jsonify({'success': False, 'error': f'真实标签文件夹不存在: {gt_folder}'}), 404
        
#         # 计算评估指标
#         scores, valid_files = compute_all_scores_for_folder(pred_folder, gt_folder)
        
#         # 计算平均值和标准差
#         metrics = {}
#         for metric, values in scores.items():
#             if values:  # 确保列表不为空
#                 # 使用 np.nanmean 和 np.nanstd 来处理可能的NaN值
#                 mean_val = float(np.nanmean(values)) if values else 0
#                 std_val = float(np.nanstd(values)) if values else 0
#                 metrics[metric] = {
#                     'mean': mean_val,
#                     'std': std_val
#                 }
#             else:
#                 metrics[metric] = {
#                     'mean': 0,
#                     'std': 0
#                 }
        
#         return jsonify({
#             'success': True,
#             'metrics': metrics,
#             'valid_files_count': len(valid_files)
#         })
        
#     except Exception as e:
#         import traceback
#         traceback.print_exc()
#         return jsonify({
#             'success': False,
#             'error': f'评估过程中发生错误: {str(e)}'
#         }), 500
# 修改 /api/evaluate-model 路由，添加GET方法支持
# @app.route('/api/evaluate-model', methods=['GET', 'POST'])
# def evaluate_model():
#     """评估模型性能"""
#     try:
#         image_filename = None
        
#         # 根据请求方法获取图像文件名
#         if request.method == 'POST':
#             data = request.get_json()
#             image_filename = data.get('image_filename') if data else None
#         else:  # GET 请求
#             image_filename = request.args.get('image_filename')
        
#         if not image_filename:
#             return jsonify({
#                 'success': False, 
#                 'error': '缺少图像文件名参数'
#             }), 400
        
#         # 根据您的项目结构确定预测结果和真实标签的路径
#         original_name = image_filename.rsplit('.', 1)[0]
#         pred_folder = os.path.join(RESULT_FOLDER, f"predictions_{original_name}")
#         gt_folder = os.path.join(UPLOAD_FOLDER, f"gt_{original_name}")
        
#         print(f"评估路径: pred_folder={pred_folder}, gt_folder={gt_folder}")
        
#         # 检查路径是否存在
#         if not os.path.exists(pred_folder):
#             return jsonify({
#                 'success': False, 
#                 'error': f'预测结果文件夹不存在: {pred_folder}',
#                 'details': '请确保已完成图像处理流程'
#             }), 404
            
#         if not os.path.exists(gt_folder):
#             return jsonify({
#                 'success': False, 
#                 'error': f'真实标签文件夹不存在: {gt_folder}',
#                 'details': '请上传真实标签文件'
#             }), 404
        
#         # 检查文件夹是否为空
#         try:
#             pred_files = os.listdir(pred_folder)
#             gt_files = os.listdir(gt_folder)
#         except Exception as folder_error:
#             return jsonify({
#                 'success': False, 
#                 'error': f'无法读取文件夹内容: {str(folder_error)}'
#             }), 500
        
#         print(f"预测文件: {pred_files}")
#         print(f"真实标签文件: {gt_files}")
        
#         if not pred_files:
#             return jsonify({
#                 'success': False, 
#                 'error': '预测结果文件夹为空',
#                 'details': '请先完成图像处理流程'
#             }), 400
            
#         if not gt_files:
#             return jsonify({
#                 'success': False, 
#                 'error': '真实标签文件夹为空',
#                 'details': '请上传真实标签文件'
#             }), 400
        
#         # 计算评估指标
#         try:
#             print(f"开始计算评估指标...")
#             scores, valid_files = compute_all_scores_for_folder(pred_folder, gt_folder)
#             print(f"计算得到的分数: {scores}")
#             print(f"有效文件数: {len(valid_files)}")
#         except Exception as compute_error:
#             print(f"计算评估指标时出错: {compute_error}")
#             import traceback
#             traceback.print_exc()
#             return jsonify({
#                 'success': False, 
#                 'error': f'计算评估指标时出错: {str(compute_error)}'
#             }), 500
        
#         # 检查是否有有效的评估结果
#         if not scores:
#             return jsonify({
#                 'success': False, 
#                 'error': '没有评估数据',
#                 'details': '无法计算评估指标'
#             }), 400
        
#         # 计算平均值和标准差
#         metrics = {}
#         has_valid_data = False
        
#         for metric, values in scores.items():
#             # 使用 np.nanmean 和 np.nanstd 来处理可能的NaN值
#             if values and not all(np.isnan(v) for v in values):
#                 mean_val = float(np.nanmean(values))
#                 std_val = float(np.nanstd(values))
#                 metrics[metric] = {
#                     'mean': mean_val,
#                     'std': std_val
#                 }
#                 has_valid_data = True
#                 print(f"{metric}: mean={mean_val}, std={std_val}")
#             else:
#                 metrics[metric] = {
#                     'mean': 0,
#                     'std': 0
#                 }
        
#         if not has_valid_data:
#             return jsonify({
#                 'success': False, 
#                 'error': '没有有效的评估数据',
#                 'details': '所有指标都为NaN或无效值'
#             }), 400
        
#         return jsonify({
#             'success': True,
#             'metrics': metrics,
#             'valid_files_count': len(valid_files)
#         })
        
#     except Exception as e:
#         import traceback
#         traceback.print_exc()
#         return jsonify({
#             'success': False,
#             'error': f'评估过程中发生错误: {str(e)}'
#         }), 500
# @app.route('/api/evaluate-model', methods=['GET', 'POST'])
# def evaluate_model():
#     # ... existing code ...
#     """评估模型性能（优先查找 uploads/{basename}，并包含兜底候选目录）"""
#     try:
#         import numpy as np  # 在函数内导入，避免顶层未导入导致异常

#         image_filename = None
#         # 根据请求方法获取图像文件名
#         if request.method == 'POST':
#             data = request.get_json()
#             image_filename = data.get('image_filename') if data else None
#         else:  # GET 请求
#             image_filename = request.args.get('image_filename')

#         if not image_filename:
#             return jsonify({
#                 'success': False,
#                 'error': '缺少图像文件名参数'
#             }), 400

#         # 基于原图文件名推导预测与真实标签目录
#         original_name = image_filename.rsplit('.', 1)[0]
#         pred_folder = os.path.join(RESULT_FOLDER, f"predictions_{original_name}")
#         # 主策略：真实标签目录优先使用 uploads/{basename}
#         gt_folder = os.path.join(UPLOAD_FOLDER, original_name)

#         print(f"评估路径: pred_folder={pred_folder}, gt_folder={gt_folder}")

#         # 检查预测目录是否存在
#         if not os.path.exists(pred_folder):
#             return jsonify({
#                 'success': False,
#                 'error': f'预测结果文件夹不存在: {pred_folder}',
#                 'details': '请确保已完成图像处理流程'
#             }), 404

#         # 读取预测目录文件列表（用于与GT目录进行同名交集判断）
#         try:
#             pred_files = [
#                 f for f in os.listdir(pred_folder)
#                 if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))
#             ]
#         except Exception as folder_error:
#             return jsonify({
#                 'success': False,
#                 'error': f'无法读取预测文件夹内容: {str(folder_error)}'
#             }), 500

#         if not pred_files:
#             return jsonify({
#                 'success': False,
#                 'error': '预测结果文件夹为空',
#                 'details': '请先完成图像处理流程'
#             }), 400

#         # 如果主GT目录不存在，尝试候选目录兜底
#         if not os.path.exists(gt_folder):
#             candidate_gt_folders = [
#                 os.path.join(UPLOAD_FOLDER, original_name),          # uploads/{basename}（主策略）
#                 os.path.join(UPLOAD_FOLDER, f"gt_{original_name}"),  # 兼容旧策略 uploads/gt_{basename}
#                 os.path.join(UPLOAD_FOLDER, "gt"),                   # uploads/gt
#                 os.path.join(UPLOAD_FOLDER, "ground_truth"),         # uploads/ground_truth
#                 UPLOAD_FOLDER                                        # uploads（最后兜底）
#             ]
#             chosen_gt = None
#             pred_basenames = {os.path.splitext(p)[0] for p in pred_files}

#             for cand in candidate_gt_folders:
#                 if not os.path.exists(cand):
#                     continue
#                 try:
#                     gt_pngs = [f for f in os.listdir(cand) if f.lower().endswith('.png')]
#                 except Exception:
#                     continue
#                 if not gt_pngs:
#                     continue

#                 gt_basenames = {os.path.splitext(g)[0] for g in gt_pngs}
#                 # 优先选择与预测同名（或同basename）有交集的目录
#                 if pred_basenames & gt_basenames:
#                     chosen_gt = cand
#                     break
#                 # 如果没有交集但该目录内有PNG文件，也作为兜底
#                 if chosen_gt is None:
#                     chosen_gt = cand

#             if chosen_gt:
#                 print(f"GT目录兜底选择为: {chosen_gt}")
#                 gt_folder = chosen_gt
#             else:
#                 return jsonify({
#                     'success': False,
#                     'error': f'真实标签文件夹不存在: {os.path.join(UPLOAD_FOLDER, original_name)}',
#                     'details': '请上传真实标签文件或将其放入 uploads/{basename}、uploads/gt_{basename}、uploads/gt、uploads/ground_truth 或 uploads/ 下，并与预测文件名一致'
#                 }), 404

#         # 最终读取GT目录文件
#         try:
#             gt_files = os.listdir(gt_folder)
#         except Exception as folder_error:
#             return jsonify({
#                 'success': False,
#                 'error': f'无法读取真实标签文件夹内容: {str(folder_error)}'
#             }), 500

#         print(f"预测文件: {pred_files}")
#         print(f"真实标签文件: {gt_files}")

#         if not gt_files:
#             return jsonify({
#                 'success': False,
#                 'error': '真实标签文件夹为空',
#                 'details': '请上传真实标签文件'
#             }), 400

#         # 计算评估指标（仅 DSC, IoU, HD95, NSD, PRE）
#         try:
#             print("开始计算评估指标...")
#             scores, valid_files = compute_all_scores_for_folder(pred_folder, gt_folder)
#             print(f"计算得到的分数: {scores}")
#             print(f"有效文件数: {len(valid_files)}")
#         except Exception as compute_error:
#             print(f"计算评估指标时出错: {compute_error}")
#             import traceback
#             traceback.print_exc()
#             return jsonify({
#                 'success': False,
#                 'error': f'计算评估指标失败: {str(compute_error)}'
#             }), 500

#         # 计算均值和标准差（处理NaN）
#         metrics = {}
#         expected_metrics = ['DSC', 'IoU', 'HD95', 'NSD', 'PRE']
#         for metric in expected_metrics:
#             values = scores.get(metric, [])
#             if values:
#                 arr = np.array(values, dtype=float)
#                 metrics[metric] = {
#                     'mean': float(np.nanmean(arr)),
#                     'std': float(np.nanstd(arr)),
#                     'count': int(np.sum(~np.isnan(arr)))
#                 }
#             else:
#                 metrics[metric] = {
#                     'mean': None,
#                     'std': None,
#                     'count': 0
#                 }

#         return jsonify({
#             'success': True,
#             'message': '评估完成',
#             'metrics': metrics,
#             'valid_files': valid_files,
#             'pred_folder': pred_folder,
#             'gt_folder': gt_folder
#         })

#     except Exception as e:
#         return jsonify({
#             'success': False,
#             'error': f'评估接口异常: {str(e)}'
#         }), 500

# @app.route('/api/upload-ground-truth', methods=['POST'])
# def upload_ground_truth():
#     """上传真实标签文件"""
#     try:
#         if 'gt_file' not in request.files:
#             return jsonify({'error': '没有文件上传'}), 400
        
#         file = request.files['gt_file']
#         image_filename = request.form.get('image_filename')
        
#         if file.filename == '':
#             return jsonify({'error': '没有选择文件'}), 400
        
#         if file and allowed_image_file(file.filename):
#             # 生成真实标签文件夹
#             if not image_filename:
#                 return jsonify({'error': '缺少关联的图像文件名'}), 400
                
#             original_name = image_filename.rsplit('.', 1)[0]
#             gt_folder = os.path.join(UPLOAD_FOLDER, f"gt_{original_name}")
#             os.makedirs(gt_folder, exist_ok=True)
            
#             # 保存真实标签文件
#             filename = secure_filename(file.filename)
#             filepath = os.path.join(gt_folder, filename)
#             file.save(filepath)
            
#             return jsonify({
#                 'success': True,
#                 'message': '真实标签上传成功',
#                 'filepath': filepath
#             })
        
#         return jsonify({'error': '不支持的文件格式'}), 400
    
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500
@app.route('/api/health')
def health_check():
    """健康检查接口"""
    return jsonify({'status': 'ok', 'message': 'Backend is running'})
#添加根路由
# 在 app.py 的合适位置添加（比如在 health_check 路由附近）
@app.route('/')
def index():
    return jsonify({
        "message": "图像处理后端服务正常运行",
        "status": "success",
        "endpoints": {
            "health_check": "/api/health",
            "upload_image": "/api/upload-image",
            "upload_bounding_boxes": "/api/upload-bounding-boxes",
            "process_model_a": "/api/process-with-model-a",
            "process_model_b": "/api/process-with-model-b",
            "generate_mask": "/api/generate-mask",
            "download": "/api/download/<filename>"
        }
    })




if __name__ == '__main__':
    # 在桌面应用中，使用localhost而不是0.0.0.0
    app.run(debug=False, host='127.0.0.1', port=5000) 