# 银行渠道战略经营 Agent（MVP 原型）

面向公募基金公司银行渠道团队的经营分析与战略决策支持原型。重点覆盖：

1. 银行 / 分支行 / 省份 / 产品 / 产品类型多维经营分析；
2. 历史经营特征标签（透明规则）；
3. 增长机会排序（内部同组相对评分）；
4. 未来 2—3 年谨慎、基准、乐观情景推演；
5. CSV / Excel 导入、字段校验、CSV 分析结果导出。

> **重要：** 当前版本是可运行的分析型 MVP，不是已经连接公司内部系统的生产级自主 Agent。核心分析由可解释的数据分析函数完成，尚未连接企业 LLM、CRM、数据仓库、银行外部情报或权限中台。所有内置演示数据均为虚构数据。

## 在线部署（首次需要授权）

希望直接在浏览器中使用，可通过 Streamlit Community Cloud 将本仓库发布为网页应用：

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=yyyxttt0612-boop%2Fbank-channel-strategy-agent&branch=main&mainModule=app.py)

1. 点击上方 **Deploy** 按钮，使用 Streamlit 账号登录并授权访问 GitHub 仓库。
2. 确认 Repository 为 `yyyxttt0612-boop/bank-channel-strategy-agent`、Branch 为 `main`、Main file path 为 `app.py`。
3. 点击 **Deploy**，等待首次构建完成。
4. 发布成功后，Streamlit 会提供一个专属网页地址；以后可直接打开该地址使用。仓库更新后通常也会触发应用重新部署。

**数据安全提醒：** 当前是演示型 MVP。请只使用虚构或经公司批准、充分脱敏的数据。不要把客户个人信息、银行未公开资料或内部销售数据上传到未经公司批准的云端环境。若公司不允许使用 Streamlit Cloud，应改为公司批准的内网部署。

## 本地快速开始

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

Windows 用户请使用 .venv\\Scripts\\activate 激活环境。

## 功能模块

- 经营驾驶舱：核心指标、月度销售与净流入趋势、总行贡献排名、产品结构。
- 组织架构下钻：按“总行 → 省份 → 分支行”查看组织贡献树、分支行排名和完整归属路径；支持选择单一总行、省份或分支行。
- 产品经营：产品/产品类型表现、总行 × 产品类型销售矩阵。
- 数据质量：字段完整性、重复记录提示、分支行名称跨总行/省份重名检查。
- 历史画像：用透明规则生成经营特征标签。
- 机会识别：结合规模差距、增长动能、净流入质量和网点覆盖形成相对评分。
- 战略情景：调整未来三年的销售和净流入假设。
- 数据治理：导入校验、指标口径提示及 Excel 分析结果导出。

## 上传数据建议

请优先上传按月或按日汇总的渠道经营明细，至少包含：日期、总行、分支行、省份、产品、产品类型、销售额、赎回额、净流入、期末保有。系统按“总行 + 省份 + 分支行”保留机构归属，不会仅按分支行名称合并。若有稳定机构编码，建议同时提供 bank_id、branch_id；历史机构更名、撤并和层级变化仍需使用带生效日期的机构维表处理。

## 项目边界与使用原则

- **事实、推断、建议分层：** 数值必须可复算；推断需列明假设；建议需展示依据、约束和待核实事项。
- **相对评分不冒充市场潜力：** 机会评分只使用上传数据内部对标，不能替代区域财富管理市场规模、银行代销规模、产品准入和资源成本分析。
- **销售不等于保有增长：** 销售额、赎回额、净流入和期末保有分别分析。
- **情景分析不等于预测：** 情景增长率用于策略讨论，不构成销售业绩或投资收益承诺。
- **人工负责决策：** 系统不自主决定销售资源、产品准入、基金推荐或对外营销。
- 真实客户个人信息、银行未公开资料、内部销售数据不得上传至未经公司批准的环境。

## 生产化前待建设

企业 SSO、RBAC、行列级权限、审计日志、数据仓库与 CRM 接口、时态组织维表、产品准入状态、授权外部情报采集、LLM/Agent 编排、引用溯源、预测回测与模型监控，以及合规和信息安全评估。

## 项目结构

    app.py                    Streamlit 工作台
    src/analytics.py          KPI、趋势、标签、机会评分、情景推演
    src/demo_data.py          虚构演示数据
    src/data_io.py             字段映射、清洗和校验
    tests/                     自动化测试
    docs/architecture.md       生产化架构建议
    docs/data_dictionary.md    字段与口径字典
    docs/agent_charter.md      Agent 角色及输出规范
    sql/schema.sql             PostgreSQL 参考数据模型
    data/sample_template.csv   数据导入模板

运行测试：

    pytest -q

当前仓库将持续按 MVP → 数据接入 → Agent 编排 → 生产治理的路径迭代。所有真实业务接入均需先完成公司授权、脱敏和权限评估。