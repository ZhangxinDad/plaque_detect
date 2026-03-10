import React, { useState } from 'react';
import styled from 'styled-components';
import ImageUploader from './components/ImageUploader';
import ImageProcessor from './components/ImageProcessor';
import ResultViewer from './components/ResultViewer';
import { getApiUrl } from './config/api';
// import EvaluationResults from './components/EvaluationResults';

// 添加API基础URL配置
const API_BASE_URL = process.env.NODE_ENV === 'development'
    ? ''  // 开发环境使用代理
    : 'http://127.0.0.1:5000'; // 生产环境直接连接后端
const AppContainer = styled.div`
  min-height: 100vh;
  padding: 20px;
  background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
`;

const Header = styled.header`
  text-align: center;
  margin-bottom: 40px;
  color: #2c3e50;
`;

const Title = styled.h1`
  font-size: 2.8rem;
  margin-bottom: 12px;
  text-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
  font-weight: 700;
  background: linear-gradient(45deg, #3498db, #2c3e50);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
`;

const Subtitle = styled.p`
  font-size: 1.3rem;
  opacity: 0.8;
  max-width: 600px;
  margin: 0 auto;
  line-height: 1.5;
`;

const MainContent = styled.main`
  max-width: 1400px;
  margin: 0 auto;
`;

const StepContainer = styled.div`
  background: white;
  border-radius: 16px;
  box-shadow: 0 10px 40px rgba(0, 0, 0, 0.1);
  padding: 30px;
  margin-bottom: 30px;
  transition: transform 0.3s ease, box-shadow 0.3s ease;
  
  &:hover {
    transform: translateY(-5px);
    box-shadow: 0 15px 50px rgba(0, 0, 0, 0.15);
  }
`;

const StepTitle = styled.h2`
  color: #2c3e50;
  margin-bottom: 20px;
  font-size: 1.8rem;
  font-weight: 600;
  display: flex;
  align-items: center;
  
  &::before {
    content: '';
    display: inline-block;
    width: 8px;
    height: 30px;
    background: linear-gradient(45deg, #3498db, #2980b9);
    border-radius: 4px;
    margin-right: 12px;
  }
`;

const ResultsContainer = styled.div`
  display: flex;
  flex-wrap: wrap;
  gap: 24px;
  margin-top: 30px;
  
  @media (max-width: 1200px) {
    flex-direction: column;
  }
`;

const MessageContainer = styled.div`
  margin-top: 20px;
  padding: 16px;
  border-radius: 8px;
  text-align: center;
  font-weight: 500;
`;

const ErrorMessage = styled(MessageContainer)`
  background-color: #ffeaea;
  color: #e74c3c;
  border: 1px solid #f5c6cb;
`;

const SuccessMessage = styled(MessageContainer)`
  background-color: #e8f5e9;
  color: #27ae60;
  border: 1px solid #c3e6cb;
`;

function App() {
  const [uploadedImage, setUploadedImage] = useState(null);
  const [resultImage, setResultImage] = useState(null);
  const [boundingBoxes, setBoundingBoxes] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [success, setSuccess] = useState(null);
  const [overlayImage, setOverlayImage] = useState(null);
  // const [evaluationResults, setEvaluationResults] = useState(null);

  const handleImageUpload = (imageData) => {
    setUploadedImage(imageData);
    setError(null);
    setSuccess('Uploaded image successfully!');
  };

  const handleProcessing = async (type) => {
    setLoading(true);
    setError(null);
    setSuccess(null);
    // setEvaluationResults(null);
    try {
      if (type === 'all') {
        // Step 1: 模型A - 生成位置框
        const aResp = await fetch(getApiUrl('/api/process-with-model-a'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ filename: uploadedImage.filename })
        });
        const aData = await aResp.json();
        if (!aData.success) throw new Error(aData.error || '模型A处理失败');
        const boxesFromA = aData.bounding_boxes || [];
        setBoundingBoxes(boxesFromA);

        // Step 2: 模型B - 分割标注
        const bResp = await fetch(getApiUrl('/api/process-with-model-b'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            image_filename: uploadedImage.filename,
            bounding_boxes: boxesFromA
          })
        });
        const bData = await bResp.json();
        if (!bData.success) throw new Error(bData.error || '模型B处理失败');
        setResultImage(bData.result_image);

        // Step 3: 生成分割掩码（直接传 boxes，避免依赖 txt 文件）
        const mResp = await fetch(getApiUrl('/api/generate-mask'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            image_filename: uploadedImage.filename,
            bounding_boxes: boxesFromA
          })
        });
        const mData = await mResp.json();
        if (!mData.success) throw new Error(mData.error || 'Mask generation failed');
        setOverlayImage(mData.overlay_image);
        setSuccess('Processing completed!');
        // // 处理完成后获取评估结果
        // console.log("一键处理完成，准备获取评估结果");
        // await fetchEvaluationResults();
        // console.log("评估结果获取完成");
        return;
      }
      if (type === 'model-a') {
        // 处理模型A
        const response = await fetch(getApiUrl('/api/process-with-model-a'), {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            filename: uploadedImage.filename
          })
        });

        const data = await response.json();
        if (data.success) {
          setBoundingBoxes(data.bounding_boxes);
          setSuccess(`Model A processing completed! Detected ${data.bounding_boxes.length} targets`);
        } else {
          setError(data.error || 'Model A processing failed');
        }
      } else if (type === 'model-b') {
        // 处理模型B
        const response = await fetch(getApiUrl('/api/process-with-model-b'), {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            image_filename: uploadedImage.filename,
            bounding_boxes: boundingBoxes
          })
        });

        const data = await response.json();
        if (data.success) {
          setResultImage(data.result_image);
          setSuccess('Model B processing completed! Annotated image generated.');
        } else {
          setError(data.error || 'Model B processing failed');
        }
      } else if (type === 'mask') {
        // 生成分割掩码（基于 MedSAM_Inference.py）
        const originalName = uploadedImage.filename.split('.')[0];
        const boxesFilename = `boxes_${originalName}.txt`;

        const response = await fetch(getApiUrl('/api/generate-mask'), {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            image_filename: uploadedImage.filename,
            boxes_filename: boxesFilename
          })
        });

        const data = await response.json();
        if (data.success) {
          setOverlayImage(data.overlay_image);
          setSuccess('Segmentation mask generated successfully!');
        } else {
          setError(data.error || 'Mask generation failed');
        }

      }
    } catch (err) {
      setError('Network error, please check if the backend service is running');
    } finally {
      setLoading(false);
    }
  };

  // const fetchEvaluationResults = async () => {
  //   try {
  //     const response = await fetch(getApiUrl('/api/evaluate-model'), {
  //       method: 'GET',
  //       headers: {
  //         'Content-Type': 'application/json',
  //       },
  //     });

  //     if (!response.ok) {
  //       throw new Error(`HTTP error! status: ${response.status}`);
  //     }

  //     const data = await response.json();
  //     setEvaluationResults(data.metrics);
  //   } catch (err) {
  //     console.error('获取评估结果失败:', err);
  //     setError('无法获取评估结果，请稍后重试');
  //   }
  // };

 // 修改 fetchEvaluationResults 函数
// const fetchEvaluationResults = async () => {
//   try {
//     console.log("开始获取评估结果，图像文件名:", uploadedImage.filename);
    
//     // 使用POST请求并传递图像文件名
//     const response = await fetch(getApiUrl('/api/evaluate-model'), {
//       method: 'POST',
//       headers: {
//         'Content-Type': 'application/json',
//       },
//       body: JSON.stringify({
//         image_filename: uploadedImage.filename
//       })
//     });

//     console.log("评估API响应状态:", response.status);
    
//     if (!response.ok) {
//       const errorText = await response.text();
//       console.error("评估API错误响应:", errorText);
//       throw new Error(`HTTP error! status: ${response.status}, message: ${errorText}`);
//     }

//     const data = await response.json();
//     console.log("评估API响应数据:", data);
    
//     if (data.success) {
//       console.log("设置评估结果:", data.metrics);
//       setEvaluationResults(data.metrics);
//     } else {
//       throw new Error(data.error || '评估失败');
//     }
//   } catch (err) {
//     console.error('获取评估结果失败:', err);
//     setError(`无法获取评估结果: ${err.message}`);
//   }
// };

  return (
    <AppContainer>
      <MainContent>
        {/* 步骤1：图片上传 */}
        <StepContainer>
          <StepTitle>Upload Medical Image</StepTitle>
          <ImageUploader onImageUpload={handleImageUpload} />
        </StepContainer>

        {/* 步骤2：图像处理 */}
        <StepContainer>
          <ImageProcessor 
            uploadedImage={uploadedImage}
            onProcessing={handleProcessing}
            loading={loading}
            resultImage={resultImage}
            boundingBoxes={boundingBoxes}
          />
        </StepContainer>

        {/* 结果查看器 */}
        {uploadedImage && (
          <ResultsContainer>
            <ResultViewer 
              uploadedImage={uploadedImage}
              resultImage={resultImage}
              overlayImage={overlayImage}
            />
          </ResultsContainer>
        )}


        {/* 消息显示 */}
        {error && <ErrorMessage>{error}</ErrorMessage>}
        {success && <SuccessMessage>{success}</SuccessMessage>}
      </MainContent>
    </AppContainer>
  );
}

export default App;