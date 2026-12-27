# 演示案例

| 案例 | 语言 | 说话人 | 性别 | 余弦相似度 | 嵌入层级 | 文件 |
|---|---|---|---|---|---|---|
| en_case1_spk_908 | en | spk_908 | f（标记, 候选cos=-0.23） | -0.2250 | spk-level | `en_case1_spk_908/` |
| en_case2_spk_1089 | en | spk_1089 | f（标记, 候选cos=-0.16） | -0.1595 | spk-level | `en_case2_spk_1089/` |
| de_case_f_spk_96839 | de | spk_96839 | f | 0.1866 | spk-level | `de_case_f_spk_96839/` |
| de_case_m_spk_124837 | de | spk_124837 | m | 0.2082 | spk-level | `de_case_m_spk_124837/` |

## 文本

- **en_case1_spk_908**（908-157963-0010）：SHE CEASD AND SMILD IN TEARS THEN SAT DOWN IN HER SILVER SHRINE
- **en_case2_spk_1089**（1089-134686-0008）：THE CHAOS IN WHICH HIS ARDOUR EXTINGUISHED ITSELF WAS A COLD INDIFFERENT KNOWLEDGE OF HIMSELF
- **de_case_f_spk_96839**（20170612-0900-PLENARY-13-de_20170612-18-56-49_13）：die strukturpolitik ist nicht nur wachstumsmotor.
- **de_case_m_spk_124837**（20170517-0900-PLENARY-20-de_20170517-20-30-57_11）：wir haben immer gesagt handel ist für uns nicht nur eine ökonomische frage.

> 文本来自流水线的 Whisper 识别结果，不是人工标注，可能含识别错误。
>
> 匿名化只保留 spk-level 嵌入，因此这里计算的是说话人级余弦（该说话人所有测试句的平均嵌入）。Web demo 对单条音频实时提取，显示的是 utt-level 值，两者会有小幅差异。
