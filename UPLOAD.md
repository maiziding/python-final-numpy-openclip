# 本地运行与之后上传

项目完整目录：D:\codex的内容\python-final-openclip

## 在 PowerShell 运行参考检查

```powershell
Set-Location -LiteralPath 'D:\codex的内容\python-final-openclip'
$env:OPENBLAS_CORETYPE = 'Haswell'
$env:OPENBLAS_NUM_THREADS = '1'
& 'D:\Anaconda\python.exe' test.py --check
```

## 交互检索

在同一个终端中执行：

```powershell
& 'D:\Anaconda\python.exe' test.py --interactive
```

输入英文描述可检索图片；粘贴本地图片完整路径可检索说明文字；输入 q 退出。

## 重新生成实测结果

```powershell
& 'D:\Anaconda\python.exe' collect_results.py
```

会重新计算特征并覆盖 results 内的检查记录、指标、图库和检索样例。

## 之后上传 GitHub

本地已初始化 Git，已有 main 分支和提交，origin 已指向：
https://github.com/maiziding/python-final-numpy-openclip.git

```powershell
Set-Location -LiteralPath 'D:\codex的内容\python-final-openclip'
git status
git push -u origin main
```

如再次出现 schannel / SEC_E_NO_CREDENTIALS，可在该次命令使用 Git 的 OpenSSL 后端：

```powershell
git -c http.sslBackend=openssl push -u origin main
```

如 Git 弹出登录页面，使用自己的 GitHub 账号完成登录。上传成功后可比较以下命令的提交 SHA：

```powershell
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

两者相同才说明远端与本地当前提交一致。当前远端尚未上传，本说明不宣称已经同步。

openclip.npz 与完整源 data.csv 均保留在本机，并被忽略规则排除。模型权重不在任何本地提交中。代码使用课程权重进行前向推理，没有重新训练模型；10 个精选示例通过不代表完整数据集准确率。
