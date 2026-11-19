# Agent 综合核验流程

核验目标是判断单视角粗白模是否保留了有用的拍摄方案。Agent综合看源视频、白模和prompt，判断主要主体、尺度、前后关系、遮挡、构图/镜头、轨迹及关键道具状态。人体允许球头盒身、膝/腰弯曲及省略细肢体；自然动作交给下游文本。小的轮廓、尺寸或角度偏差，只要不改变事件含义、不误导下游控制，就可以接受。

IoU、面积、动作角度、遮挡比例等保留为定位线索。它们不决定通过或拒绝，不再串成多层质量门禁。Agent需要先看图像和时间序列，再结合诊断解释问题；不能把某项passed当作自己的观察。没有证据的隐藏几何保持不确定，不以精确三维重建为目标。

## 实际运行方式

`run_pipeline.py`和`runner.py`默认使用`--review-policy agent`。旧流程保留为显式`--review-policy metric_legacy`，只用于历史复现，已有结论不被改写。

新流程为：源视频→观测→粗代理初始化→一次160步、64高拟合→同步预览与白模视频→Agent综合核验。取消原400步校准再1000步拟合的默认串联。已有显式joint_visibility初始化策略在此流程记录为shared_surface候选求解，不按局部遮挡阈值先删候选。初始化所需的真实数据、身份候选或几何缺失时，生成交接包供Agent分析，不伪造白模。源生成仍使用正常schedule；160步指几何拟合，不是Wan采样步数。

`agent_review_packet.json`包含源/代理预览和视频、prompt、参考资产定义、观测manifest、诊断、构建问题及文件绑定。Agent输出三种决定：

- `accept`：当前粗代理足以用于下游控制测试，记录容忍的偏差和实际对应的control prompt。
- `revise`：存在实质错误，提出一个有源帧依据、针对通用原因的修正。
- `skip`：当前样本证据不足、结构无法可靠解释或修正不划算，跳过并保留原因。

默认首次候选加最多一次修正；修正继续复用同一源视频，不通过换seed重试。第二轮仍有实质问题就跳过。此预算用于控制成本，不是视觉质量阈值。修正应涉及身份、观测、语义结构或通用求解机制，不填写单例位置、权重或放宽单例门限。

人工/当前Codex Agent查看证据后，将真实核验结果写成JSON，再记录：

```bash
python tools/scene_data/agent_review.py --run RUN_DIRECTORY --decision REVIEW_JSON
```

示例格式（不是已作出的审核）：

```json
{
  "reviewer": "actual-reviewer",
  "decision": "accept",
  "inspected": ["comparison", "render/comparison.mp4"],
  "analysis": "结合源与代理逐段说明其控制用途和实质偏差。",
  "source_prompt_assessment": "原始指令哪些部分实现；不能用重标注覆盖原指令的失败。",
  "observations": ["附源帧或时间范围的关键观察"],
  "uncertainties": ["不影响当前控制用途的未知项"],
  "control_prompt": "只描述实际源/代理支持的动作、镜头和空间安排。"
}
```

这是当前Agent的执行交接和记录接口，尚未接入独立VLM服务，不能声称脚本会自动调用Agent、自动完成语义修改或无人值守运行。记录器校验已声明查看的文件及其绑定，无法证明模型确实观看；核验者必须实际检查这些媒体。

修正运行增加`--revision-parent PARENT_RUN --reuse-source SOURCE_DIRECTORY`。主入口会检查父决定、源身份与剩余修正预算。实际语义修正仍由Agent作出并记录，执行代码不自动猜测。

## 下游与保留的执行检查

Agent接受后，package入口使用其control prompt及原recipe外观资产。v18包和提交器读取Agent决定，不重新要求动作/遮挡/部件数值门禁通过；`acceptance.json`只表示可做下游控制实验，不自动代表训练合格。下游输出也应由Agent比较源、代理和结果的空间/外观/事件含义，指标继续作为辅助证据。

仍检查文件可读、源/scene/prompt/media身份一致、实际导出视频对应已核验代理，以及已有请求不会重复提交。这些检查处理执行错误或用错资产，不判断画面是否足够好。初始化内部仍有求解所需最小数据及表示能力边界；无法形成候选时交给Agent分析，不包装成质量拒绝。

control prompt可按简短的场景描述组织：先写实际事件及结尾状态，再说明各代理对应什么主体、保留哪些空间关系，接着说明各图片提供的真实外形/材质，最后补自然细动作和镜头要求。占位盒表达空间体积，物体轮廓和车轮、手等细节由外观与动作文字恢复。Agent依据已查看的源/代理编写；源指令未实现的部分仍记录在source_prompt_assessment。071新case使用此写法，未做同源旧/新prompt对照，不能把结果归因于某个词句。

069代码改动本身没有新增真实生成；其后的070/071验证记录分别保存在reviews对应目录。历史068等报告保留为诊断，不用旧阈值替代新Agent的结论。

072起恢复语义着色：Agent为每个实体声明semantic_style.role（primary/key_prop/support/background）与粗material；代码用稳定identity色相、角色饱和度／明度和粗高光一致渲染，不再按动／静决定颜色。材质提示不等于真实纹理或PBR恢复，真实外观由图片和文字提供。实际条件为identity.mp4，white.mp4仅用于几何诊断；核验及交付对照必须包含实际有色条件，包携带semantic_legend.json。新旧包保持兼容；未声明风格的历史场景沿用旧渲染。
