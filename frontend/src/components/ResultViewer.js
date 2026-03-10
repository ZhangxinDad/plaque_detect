import React, { useState, useRef, useEffect } from 'react';
import styled from 'styled-components';
import { getApiUrl } from '../config/api';
const ResultContainer = styled.div`
  display: flex;
  justify-content: space-between;
  gap: 20px;
  margin-top: 20px;
  width: 100%;
`;

const ImageSection = styled.div`
  flex: 1;
  min-width: 0; /* 允许内容溢出时缩小 */
  text-align: center;
  background: white;
  border-radius: 8px;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
  padding: 16px;
  display: flex;
  flex-direction: column;
  height: 500px; /* 固定高度使三个卡片对齐 */
`;

const SectionTitle = styled.h3`
  color: #2c3e50;
  margin-bottom: 16px;
  font-size: 1.2rem;
  font-weight: 600;
  padding-bottom: 8px;
  border-bottom: 2px solid #3498db;
  flex-shrink: 0; /* 防止标题区域被压缩 */
`;

const ImageContainer = styled.div`
  border: 1px solid #e0e0e0;
  border-radius: 6px;
  padding: 12px;
  background: #f8f9fa;
  flex: 1; /* 占据剩余空间 */
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 0; /* 允许内容溢出时缩小 */
`;

const DisplayImage = styled.img`
  max-width: 100%;
  max-height: 100%;
  border-radius: 4px;
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.1);
  cursor: pointer;
  transition: transform 0.2s ease;
  
  &:hover {
    transform: scale(1.03);
    box-shadow: 0 4px 10px rgba(0, 0, 0, 0.15);
  }
`;

const PlaceholderText = styled.p`
  color: #999;
  font-style: italic;
  margin: 0;
`;

const DownloadButton = styled.button`
  background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
  color: white;
  border: none;
  padding: 10px 20px;
  border-radius: 6px;
  cursor: pointer;
  font-size: 14px;
  margin-top: 16px;
  transition: all 0.3s ease;
  width: 100%;
  flex-shrink: 0; /* 防止按钮被压缩 */

  &:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
  }
`;

// 全屏显示相关样式
const FullscreenOverlay = styled.div`
  position: fixed;
  top: 0;
  left: 0;
  width: 100vw;
  height: 100vh;
  background-color: rgba(0, 0, 0, 0.95);
  display: flex;
  justify-content: center;
  align-items: center;
  z-index: 1000;
  cursor: grab;
  
  &:active {
    cursor: grabbing;
  }
`;

const FullscreenImage = styled.img`
  max-width: 90vw;
  max-height: 90vh;
  object-fit: contain;
  border-radius: 8px;
  box-shadow: 0 8px 32px rgba(0,0,0,0.5);
  transition: transform 0.1s ease;
  user-select: none;
`;

const CloseButton = styled.button`
  position: absolute;
  top: 20px;
  right: 20px;
  background: rgba(255, 255, 255, 0.2);
  border: 2px solid white;
  color: white;
  padding: 10px 15px;
  border-radius: 25px;
  cursor: pointer;
  font-size: 16px;
  transition: all 0.2s ease;
  z-index: 1001;
  
  &:hover {
    background: rgba(255, 255, 255, 0.3);
    transform: scale(1.05);
  }
`;

const ZoomInfo = styled.div`
  position: absolute;
  top: 20px;
  left: 20px;
  background: rgba(0, 0, 0, 0.7);
  color: white;
  padding: 8px 12px;
  border-radius: 20px;
  font-size: 14px;
  z-index: 1001;
`;

const ResultViewer = ({ uploadedImage, resultImage, overlayImage }) => {
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [fullscreenImage, setFullscreenImage] = useState(null);
  const [imageScale, setImageScale] = useState(1.0);
  const [isDragging, setIsDragging] = useState(false);
  const [dragOffset, setDragOffset] = useState({ x: 0, y: 0 });
  const imageRef = useRef(null);

  const handleImageClick = (imageSrc, imageType) => {
    setFullscreenImage({ src: imageSrc, type: imageType });
    setIsFullscreen(true);
    setImageScale(1.0);
    setDragOffset({ x: 0, y: 0 });
  };

  const handleCloseFullscreen = () => {
    setIsFullscreen(false);
    setFullscreenImage(null);
    setImageScale(1.0);
    setDragOffset({ x: 0, y: 0 });
  };

  const handleWheel = (e) => {
    e.preventDefault();
    const delta = e.deltaY > 0 ? 0.9 : 1.1;
    const newScale = Math.max(0.1, Math.min(5.0, imageScale * delta));
    setImageScale(newScale);
  };

  const handleMouseDown = (e) => {
    if (e.target === imageRef.current) {
      setIsDragging(true);
      setDragOffset({
        x: e.clientX - dragOffset.x,
        y: e.clientY - dragOffset.y
      });
    }
  };

  const handleMouseMove = (e) => {
    if (isDragging) {
      setDragOffset({
        x: e.clientX - dragOffset.x,
        y: e.clientY - dragOffset.y
      });
    }
  };

  const handleMouseUp = () => {
    setIsDragging(false);
  };

  useEffect(() => {
    if (isFullscreen) {
      document.addEventListener('keydown', handleKeyDown);
      document.body.style.overflow = 'hidden';
    } else {
      document.removeEventListener('keydown', handleKeyDown);
      document.body.style.overflow = 'unset';
    }

    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      document.body.style.overflow = 'unset';
    };
  }, [isFullscreen]);

  const handleKeyDown = (e) => {
    if (e.key === 'Escape') {
      handleCloseFullscreen();
    }
  };

  const handleDownload = async (filename) => {
    try {
      const response = await fetch(getApiUrl(`/api/download/${filename}`));
      if (!response.ok) {
        if (response.status === 404) {
          alert(`File ${filename} does not exist, please check the filename`);
        } else {
          alert(`Download failed: ${response.status} ${response.statusText}`);
        }
        return;
      }
      const blob = await response.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      window.URL.revokeObjectURL(url);
      document.body.removeChild(a);
    } catch (error) {
      alert(`Download failed: ${error.message}`);
    }
  };

  const getResultFilename = () => {
    if (!uploadedImage || !resultImage) return null;
    const originalName = uploadedImage.filename.split('.')[0];
    const extension = uploadedImage.filename.split('.').pop();
    return `annotated_${originalName}.${extension}`;
  };

  const getOverlayFilename = () => {
    if (!uploadedImage || !overlayImage) return null;
    const originalName = uploadedImage.filename.split('.')[0];
    return `overlay_${originalName}.png`;
  };

  return (
    <div style={{ width: '100%' }}>
      <ResultContainer>
        {/* 原始图片 */}
        <ImageSection>
          <SectionTitle>Original Image</SectionTitle>
          <ImageContainer>
            {uploadedImage ? (
              <DisplayImage 
                src={uploadedImage.previewUrl} 
                alt="Original Image"
                onClick={() => handleImageClick(uploadedImage.previewUrl, 'original')}
                title="Click to view full screen"
              />
            ) : (
              <PlaceholderText>Please upload an image first</PlaceholderText>
            )}
          </ImageContainer>
        </ImageSection>

        {/* 标注结果 */}
        <ImageSection>
          <SectionTitle>ICAD plaque test results</SectionTitle> 
          <ImageContainer>
            {resultImage ? (
              <DisplayImage 
                src={`data:image/jpeg;base64,${resultImage}`} 
                alt="ICAD plaque test results"
                onClick={() => handleImageClick(`data:image/jpeg;base64,${resultImage}`, 'result')}
                title="Click to view full screen"
              />
            ) : (
              <PlaceholderText>Click the Run Model Button to run the model and display the results</PlaceholderText>
            )}
          </ImageContainer>
          <DownloadButton 
            onClick={() => {
              const filename = getResultFilename();
              if (filename) {
                handleDownload(filename);
              } else {
                alert('无法获取文件名');
              }
            }}
            disabled={!resultImage}
          >
            Download Annotated Image
          </DownloadButton>
        </ImageSection>

        {/* 分割掩码叠加图 */}
        <ImageSection>
          <SectionTitle>Segmentation mask overlay</SectionTitle>
          <ImageContainer>
            {overlayImage ? (
              <DisplayImage 
                src={`data:image/png;base64,${overlayImage}`} 
                alt="Segmentation mask overlay"
                onClick={() => handleImageClick(`data:image/png;base64,${overlayImage}`, 'overlay')}
                title="Click to view full screen"
              />
            ) : (
              <PlaceholderText>Click the Run Model Button to run the model and display the results</PlaceholderText>
            )}
          </ImageContainer>
          <DownloadButton 
            onClick={() => {
              const filename = getOverlayFilename();
              if (filename) {
                handleDownload(filename);
              } else {
                alert('无法获取文件名');
              }
            }}
            disabled={!overlayImage}
          >
            Download Segmentation Mask
          </DownloadButton>
        </ImageSection>
      </ResultContainer>

      {/* 全屏显示 */}
      {isFullscreen && fullscreenImage && (
        <FullscreenOverlay 
          onClick={handleCloseFullscreen}
          onWheel={handleWheel}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
        >
          <CloseButton onClick={handleCloseFullscreen}>
            ✕ Close
          </CloseButton>
          
          <ZoomInfo>
            Zoom: {(imageScale * 100).toFixed(0)}% | Wheel Zoom | ESC Close
          </ZoomInfo>
          
          <FullscreenImage 
            ref={imageRef}
            src={fullscreenImage.src} 
            alt="Fullscreen View"
            style={{
              transform: `scale(${imageScale}) translate(${dragOffset.x / imageScale}px, ${dragOffset.y / imageScale}px)`,
              cursor: isDragging ? 'grabbing' : 'grab'
            }}
            onClick={(e) => e.stopPropagation()}
          />
        </FullscreenOverlay>
      )}
    </div>
  );
};

 export default ResultViewer;