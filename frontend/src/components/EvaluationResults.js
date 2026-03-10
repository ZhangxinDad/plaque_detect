// // frontend/src/components/EvaluationResults.js
// import React, { useState, useEffect } from 'react';
// import styled from 'styled-components';
// import { getApiUrl } from '../config/api';
// const Container = styled.div`
//   padding: 20px;
//   background: white;
//   border-radius: 16px;
//   box-shadow: 0 10px 40px rgba(0, 0, 0, 0.1);
//   margin-bottom: 30px;
// `;

// const Table = styled.table`
//   width: 100%;
//   border-collapse: collapse;
//   margin-top: 20px;
  
//   th, td {
//     padding: 12px;
//     text-align: left;
//     border-bottom: 1px solid #ddd;
//   }
  
//   th {
//     background-color: #f2f2f2;
//     font-weight: bold;
//   }
  
//   tr:hover {
//     background-color: #f5f5f5;
//   }
// `;

// const Title = styled.h2`
//   color: #2c3e50;
//   margin-bottom: 20px;
//   font-size: 1.8rem;
//   font-weight: 600;
// `;

// function EvaluationResults() {
//   const [metrics, setMetrics] = useState(null);
//   const [loading, setLoading] = useState(false);
//   const [error, setError] = useState(null);


//     const fetchEvaluationResults = async () => {
//     try {
//       setLoading(true);
//       setError(null);
      
//       const response = await fetch(getApiUrl('/api/evaluate-model'), {
//         method: 'GET',
//         headers: {
//           'Content-Type': 'application/json',
//         },
//       });

//       if (!response.ok) {
//         throw new Error(`HTTP error! status: ${response.status}`);
//       }

//       const data = await response.json();
//       setMetrics(data.metrics);
      
//       // 通知父组件评估完成
//       if (onEvaluationComplete) {
//         onEvaluationComplete(data.metrics);
//       }
//     } catch (err) {
//       console.error('获取评估结果失败:', err);
//       setError('无法获取评估结果，请稍后重试');
//     } finally {
//       setLoading(false);
//     }
//   };
//   // 获取评估结果的API调用
//   useEffect(() => {
//     fetchEvaluationResults();
//   }, []);
  
//   if (loading) return <div>正在加载评估结果...</div>;
//   if (error) return <div style={{ color: 'red' }}>{error}</div>;
//   return (
//     <Container>
//       <Title>模型评估结果</Title>
//       {metrics ? (
//         <Table>
//           <thead>
//             <tr>
//               <th>指标</th>
//               <th>平均值</th>
//               <th>标准差</th>
//             </tr>
//           </thead>
//           <tbody>
//             {Object.entries(metrics).map(([metric, values]) => (
//               <tr key={metric}>
//                 <td>{metric.toUpperCase()}</td>
//                 <td>{typeof values.mean === 'number' ? values.mean.toFixed(4) : values.mean}</td>
//                 <td>{typeof values.std === 'number' ? values.std.toFixed(4) : values.std}</td>
//               </tr>
//             ))}
//           </tbody>
//         </Table>
//       ) : (
//         <p>暂无评估数据</p>
//       )}
//     </Container>
//   );
// }

// export default EvaluationResults;