# 数据接入向导

本文件对应工作台“数据质量”页的四类模板。每个模板首行数据是虚构示例，正式使用前应删除示例行并替换为经授权的业务汇总数据。

| 模板 | 业务粒度 | 主键 / 必填字段 | 校验重点 |
|---|---|---|---|
| `channel_resource_roi_template.csv` | 总行 × 月份 × 费用记录 | `period_end`、`bank`、`cost_record_id`、收入及成本项、`allocation_method`、`allocation_basis` | 费用记录ID全文件唯一；金额为数值且非负；银行名称/编码与销售经营主表映射；收入归因和费用分摊依据可追溯 |
| `bank_product_shelf_template.csv` | 银行 × 产品 × 有效期 | `bank`、`product`、`admission_status`、`shelf_status`、`effective_start_date` | 日期可解析且起始日不晚于终止日；准入状态与在售状态分开；额度为非负数 |
| `customer_segment_template.csv` | 月份 × 组织 × 客群 | `period_end`、`bank`、`customer_segment`、`customer_count` | 客户数、活跃客户数、新增客户数和客群资产均为非负聚合值；同一快照键不得重复；不得包含客户直接身份信息 |
| `branch_coverage_template.csv` | 生效日 × 银行 × 分支机构 | `as_of_date`、`bank`、`province`、`branch`、`branch_status`、`available_for_sale` | 机构编码与组织主数据关联；可售状态用统一枚举；同一快照机构键不得重复 |

## 字段类型与处理建议

- 日期字段统一使用 ISO 日期格式 `YYYY-MM-DD`。月度快照建议统一使用月末日期。
- 金额与费用字段使用源系统原值的十进制金额；工作台只改变显示格式，不修改原始计算精度。
- 人数、网点数、产品额度等计数使用非负整数；比例字段按模板列头说明使用小数或百分数，导入前统一。
- `bank_id`、`branch_id`、`product_id` 优先使用稳定编码。名称仅用于展示，不能作为跨期机构合并的唯一依据。
- 客群表仅接收分层聚合值；不得上传姓名、证件号、手机号、银行卡号、客户账号等直接身份信息。
- 费用表中的总行级费用不会自动复制到分支行或产品；只有财务确认分摊方法和分摊依据后才能下沉分析。

## 当前接入状态

渠道费用与收入归属表已可在数据质量页上传、校验，并计算总行级渠道 ROI。产品准入、客群分层和网点覆盖目前支持模板下载、字段/日期/数值/重复键预校验，并暂存于当前浏览会话；尚未并入机会评分、画像或情景推演。接入前仍需完成数据责任人、主数据映射、口径审批和权限审批。

脏数据压力样本位于 `data/quality_stress_sales_sample.csv` 与 `data/quality_stress_roi_sample.csv`，刻意包含金额缺失、整行重复、机构重名和重复费用ID，用来验证校验路径，不代表真实分布。
