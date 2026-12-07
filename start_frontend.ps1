$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectRoot
& "$ProjectRoot\.venv\Scripts\python.exe" -m streamlit run app\ui.py --server.port 8502
