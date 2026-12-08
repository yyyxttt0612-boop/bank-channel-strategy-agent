# 部署指南

## 本地运行

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

Windows PowerShell:

    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    streamlit run app.py

## Streamlit Community Cloud（公开演示）

1. 登录 Streamlit Community Cloud 并授权 GitHub。
2. 选择本仓库、分支 main、入口文件 app.py。
3. 部署后仅使用仓库内虚构演示数据，或使用明确获准公开的匿名样例。
4. 不要在公开应用中上传真实银行销售数据、客户信息或商业秘密。
5. 若未来接入模型 API，使用平台 Secrets 管理密钥，不要把密钥提交到 Git。

## Docker

    docker build -t bank-channel-agent .
    docker run --rm -p 8501:8501 bank-channel-agent

打开 http://localhost:8501。

## 企业内部部署建议

- 先完成安全评估、数据分级、隐私影响评估和合规审批。
- 使用企业身份认证与授权；不得仅依赖 Streamlit 页面筛选实现数据隔离。
- 将数据访问控制落实在数据库/服务端，实施行列级权限和审计。
- 关闭不必要的外部网络访问；日志不得记录敏感字段。
- 使用内部密钥管理服务；定期轮换凭证。
- 生产环境应由企业 IT/信息安全团队管理部署、备份、监控和变更。
