import React from 'react';
import styled from 'styled-components';

const ProcessorContainer = styled.div`
  display: flex;
  flex-direction: column;
  gap: 20px;
`;

const ModelSection = styled.div`
  border: 1px solid #e9ecef;
  border-radius: 8px;
  padding: 20px;
  background: #f8f9fa;
`;

const ModelTitle = styled.h3`
  color: #333;
  margin-bottom: 12px;
  font-size: 1.2rem;
`;

const ModelDescription = styled.p`
  color: #666;
  margin-bottom: 16px;
  font-size: 0.9rem;
  line-height: 1.5;
`;

const ButtonGroup = styled.div`
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
`;

const ProcessButton = styled.button`
  background: ${props => props.variant === 'primary' ? 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)' : 'linear-gradient(135deg, #28a745 0%, #20c997 100%)'};
  color: white;
  border: none;
  padding: 12px 24px;
  border-radius: 8px;
  cursor: pointer;
  font-size: 14px;
  font-weight: 500;
  transition: all 0.3s ease;
  display: flex;
  align-items: center;
  gap: 8px;

  &:hover:not(:disabled) {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
  }

  &:disabled {
    opacity: 0.6;
    cursor: not-allowed;
    transform: none;
  }
`;

const StatusInfo = styled.div`
  margin-top: 12px;
  padding: 12px;
  background: white;
  border-radius: 6px;
  border-left: 4px solid #007bff;
  font-size: 0.9rem;
  color: #666;
`;

const SectionTitle = styled.h4`
  color: #333;
  margin-bottom: 12px;
  font-size: 1rem;
`;

const ImageProcessor = ({ uploadedImage, onProcessing, loading, resultImage, boundingBoxes }) => {
  const handleOneClick = () => {
    if (!uploadedImage) {
      alert('Please upload pictures first');
      return;
    }
    onProcessing('all');
  };

  return (
    <ProcessorContainer>
      {/* 图像处理与结果显示合并 */}
      <ModelSection>
        <ModelTitle>ICAD plaque detection and segmentation annotation</ModelTitle>
        <ModelDescription>

        </ModelDescription>
        <ButtonGroup>
          <ProcessButton 
            variant="primary"
            onClick={handleOneClick}
            disabled={!uploadedImage || loading}
          >
            {loading ? (
              <>
                <span className="loading"></span>
                Processing...
              </>
            ) : (
              'Process'
            )}
          </ProcessButton>
        </ButtonGroup>

        {uploadedImage && (
          <StatusInfo>
            <strong>Ready：</strong> Uploaded image "{uploadedImage.file.name}"
          </StatusInfo>
        )}
      </ModelSection>
    </ProcessorContainer>
  );
};

export default ImageProcessor;