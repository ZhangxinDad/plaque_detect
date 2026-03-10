const { app, BrowserWindow, ipcMain } = require('electron');
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');

// 判断是否开发环境
const isDev =
    process.env.NODE_ENV === 'development' ||
    process.defaultApp ||
    /electron/.test(process.argv[0]) ||
    process.env.ELECTRON_IS_DEV === '1';

let mainWindow;
let backendProcess;

// 启动后端服务
function startBackend() {
  const backendPath = isDev
      ? path.join(__dirname, '..', '..', 'backend') // 开发模式
      : path.join(process.resourcesPath, 'backend'); // 打包模式

  console.log('[Backend] Path:', backendPath);
  console.log('[Backend] Exists:', fs.existsSync(backendPath));

  if (fs.existsSync(backendPath)) {
    console.log('[Backend] Dir contents:', fs.readdirSync(backendPath));
  }

  // 在打包模式下运行exe文件
  if (!isDev) {
    const backendExePath = path.join(backendPath, 'plaque-detect-backend.exe');
    console.log('[Backend] exe path:', backendExePath);
    console.log('[Backend] exe exists:', fs.existsSync(backendExePath));
    
    if (fs.existsSync(backendExePath)) {
      backendProcess = spawn(backendExePath, [], {
        cwd: backendPath,
        stdio: 'pipe'
      });
    } else {
      console.error('[Backend] Backend executable not found!');
      return Promise.resolve();
    }
  } else {
  const appPyPath = path.join(backendPath, 'app.py');
  console.log('[Backend] app.py exists:', fs.existsSync(appPyPath));

  // 查找合适的Python解释器
  const pythonPaths = [
    // 打包环境下的Python路径
    path.join(process.resourcesPath, 'python', 'python.exe'),
    path.join(process.resourcesPath, 'python', 'python3.exe'),
    // Windows系统常见Python路径
    path.join("D:", "Anaconda3", "envs", "pytorch2.3.1", "python.exe"),
    "python",
    "python3",
    // 系统PATH中的Python
    "py"
  ];

  let pythonPath = null;
  for (const p of pythonPaths) {
    if (fs.existsSync(p) || p === "python" || p === "python3" || p === "py") {
      pythonPath = p;
      break;
    }
  }

  if (!pythonPath) {
    console.error('[Backend] No valid Python interpreter found!');
    return Promise.resolve();
  }

  console.log('[Backend] Using Python path:', pythonPath);

  // 检查Python是否可用
  const pythonCheck = spawn(pythonPath, ['--version'], { stdio: 'pipe' });
  pythonCheck.on('error', (error) => {
    console.error('[Backend] Python check failed:', error);
  });
  pythonCheck.on('close', (code) => {
    console.log('[Backend] Python check exited with code:', code);
  });

  backendProcess = spawn(pythonPath, [appPyPath], {
    cwd: backendPath,
    stdio: 'pipe'
  });
  }
  // 添加错误事件监听
  backendProcess.on('error', (error) => {
    console.error('[Backend] Failed to start process:', error);
    // console.error('[Backend] Python path:', pythonPath);
    console.error('[Backend] Python exists:', fs.existsSync(pythonPath));
  });

  backendProcess.stdout.on('data', (data) => {
    console.log('[Backend stdout]:', data.toString());
  });

  backendProcess.stderr.on('data', (data) => {
    console.error('[Backend stderr]:', data.toString());
  });

  backendProcess.on('close', (code) => {
    console.log('[Backend] exited with code:', code);
  });

  // 等待后端启动
  return new Promise((resolve) => {
    setTimeout(resolve, 3000); // 等待3秒给Flask启动
  });
}

// 创建主窗口
function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1200,
    height: 800,
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
      enableRemoteModule: false,
      preload: path.join(__dirname, 'preload.js')
    },
    icon: path.join(__dirname, 'icon.ico'),
    title: 'Intracranial atherosclerotic plaque segmentation system'
  });

  if (isDev) {
    mainWindow.loadURL('http://localhost:3000');
    mainWindow.webContents.openDevTools();
  } else {
    mainWindow.loadFile(path.join(__dirname, '..', 'build', 'index.html'));
  }

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

// 应用准备就绪
app.whenReady().then(async () => {
  try {
    await startBackend();
    createWindow();
  } catch (error) {
    console.error('[Backend] Failed to start:', error);
    createWindow();
  }
});

// 所有窗口关闭时退出应用
app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app.on('activate', () => {
  if (BrowserWindow.getAllWindows().length === 0) {
    createWindow();
  }
});

// 应用退出时清理后端进程
app.on('before-quit', () => {
  if (backendProcess) {
    backendProcess.kill();
  }
});

// IPC 通信
ipcMain.handle('get-backend-status', async () => {
  return backendProcess && !backendProcess.killed;
});