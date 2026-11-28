# 一键复现入口：先跑验收测试，再提示后续可接入完整实验流水线。
$ErrorActionPreference = "Stop"

python -m pytest tests/ -q
if ($LASTEXITCODE -ne 0) {
    throw "验收测试未通过，请修复后重试。"
}

Write-Output "OK: 验收测试全部通过（基线实验接入后此脚本会串联完整流水线）。"
