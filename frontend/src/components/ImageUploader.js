import React, { useCallback, useState } from 'react';
import { useDropzone } from 'react-dropzone';
import styled from 'styled-components';
import { getApiUrl } from '../config/api';
const DropzoneContainer = styled.div`
  border: 2px dashed #667eea;
  border-radius: 12px;
  padding: 40px;
  text-align: center;
  background: ${props => props.isDragActive ? '#f0f4ff' : '#fafbff'};
  transition: all 0.3s ease;
  cursor: pointer;
  margin-bottom: 20px;

  &:hover {
    border-color: #764ba2;
    background: #f0f4ff;
  }
`;

const DropzoneText = styled.p`
  font-size: 1.1rem;
  color: #666;
  margin-bottom: 10px;
`;

const DropzoneSubtext = styled.p`
  font-size: 0.9rem;
  color: #999;
`;

const ImagePreview = styled.div`
  margin-top: 20px;
  text-align: center;
`;

const PreviewImage = styled.img`
  max-width: 300px;
  max-height: 300px;
  border-radius: 8px;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
`;

const FileInfo = styled.div`
  margin-top: 10px;
  padding: 12px;
  background: #f8f9fa;
  border-radius: 8px;
  font-size: 0.9rem;
  color: #666;
`;

const ImageUploader = ({ onImageUpload }) => {
  const [uploadedFile, setUploadedFile] = useState(null);

  const onDrop = useCallback((acceptedFiles) => {
    const file = acceptedFiles[0];
    if (file) {
      // 创建文件预览URL
      const previewUrl = URL.createObjectURL(file);
      
      // 上传文件到后端
      uploadFile(file, previewUrl);
    }
  }, []);

  const uploadFile = async (file, previewUrl) => {
    const formData = new FormData();
    formData.append('image', file);

    try {
      const response = await fetch(getApiUrl('/api/upload-image'), {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();
      
      if (data.success) {
        const imageData = {
          file: file,
          filename: data.filename,
          previewUrl: previewUrl,
          size: file.size,
          type: file.type
        };
        
        setUploadedFile(imageData);
        onImageUpload(imageData);
      } else {
        alert(data.error || '上传失败');
      }
    } catch (error) {
      alert('上传失败，请检查网络连接');
    }
  };

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/*': ['.jpeg', '.jpg', '.png', '.gif', '.bmp']
    },
    multiple: false
  });

  return (
    <div>
      <DropzoneContainer {...getRootProps()} isDragActive={isDragActive}>
        <input {...getInputProps()} />
        {isDragActive ? (
          <DropzoneText>Drag and drop the image here...</DropzoneText>
        ) : (
          <>
            <DropzoneText>Drag and drop the image here, or click to select the file</DropzoneText>
            <DropzoneSubtext>Supported formats: JPG, PNG, GIF, BMP</DropzoneSubtext>
          </>
        )}
      </DropzoneContainer>

      {uploadedFile && (
        <ImagePreview>
          <PreviewImage src={uploadedFile.previewUrl} alt="预览" />
          <FileInfo>
            <div><strong>filename：</strong>{uploadedFile.filename}</div>
            <div><strong>size：</strong>{(uploadedFile.size / 1024 / 1024).toFixed(2)} MB</div>
            <div><strong>type：</strong>{uploadedFile.type}</div>
          </FileInfo>
        </ImagePreview>
      )}
    </div>
  );
};

export default ImageUploader; 