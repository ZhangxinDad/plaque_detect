// src/config/api.js
export const API_CONFIG = {
    baseURL: process.env.NODE_ENV === 'development'
        ? ''
        : 'http://127.0.0.1:5000'
};

export const getApiUrl = (endpoint) => {
    return `${API_CONFIG.baseURL}${endpoint}`;
};