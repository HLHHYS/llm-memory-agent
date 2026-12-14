# 错误分析：15 个实例上的答题结果

## 1. 各实验的答题情况

| 实验 | 答对 | 答错 | 答 "unknown" |
|---|---|---|---|
| exp0 贪心固化（基线） | 6 | 9 | 7 |
| exp1 触发式 | 4 | 11 | 7 |
| exp2 批量 K=5 | 5 | 10 | 7 |
| exp2 批量 K=10 | 5 | 10 | 5 |
| exp3 压缩式 | 3 | 12 | 8 |
| exp4 检索式 | 5 | 10 | 5 |

答错的 9 题里，"unknown" 7 题、给出了错误答案 2 题。

## 2. 基线失败的归类（9 题）

| 失败类型 | 题数 | 具体题目 |
|---|---|---|
| 知识更新冲突（新旧值并存） | 2 | 6a1eabeb（27:12 vs 25:50）、830ce83f（Chicago vs 郊区，兼有指代丢失） |
| 事件-属性拆散 | 1 | 51a45a95（"兑换优惠券"与"Target"分家） |
| 检索未命中 / 信息未召回 | 5 | 0a995998、6d550036、7161e7e2、89527b6b、75832dbd |
| 偏好类信息不完整 | 1 | 8a2466db |

结论：精度损失主要来自"检索没召回"（5 题）和"抽取把信息记错/记丢"（4 题），而不是模型不会回答。

## 3. 15 题 × 6 实验的状态矩阵

OK = 答对；WRONG = 答错；UNK = 回答 unknown。

| 题目 | 题型 | exp0 | exp1 | exp2 K5 | exp2 K10 | exp3 | exp4 |
|---|---|---|---|---|---|---|---|
| 6a1eabeb | knowledge-update | WRONG | WRONG | WRONG | WRONG | WRONG | WRONG |
| 6aeb4375 | knowledge-update | OK | OK | OK | OK | OK | UNK |
| 830ce83f | knowledge-update | WRONG | UNK | WRONG | WRONG | WRONG | WRONG |
| 0a995998 | multi-session | UNK | UNK | UNK | UNK | UNK | WRONG |
| 6d550036 | multi-session | UNK | UNK | UNK | UNK | UNK | UNK |
| gpt4_59c863d7 | multi-session | OK | OK | WRONG | WRONG | WRONG | WRONG |
| 7161e7e2 | single-session-assistant | UNK | UNK | UNK | UNK | UNK | OK |
| c4f10528 | single-session-assistant | OK | UNK | UNK | UNK | UNK | UNK |
| 89527b6b | single-session-assistant | UNK | UNK | UNK | UNK | UNK | OK |
| 8a2466db | single-session-preference | UNK | UNK | OK | OK | WRONG | OK |
| 06878be2 | single-session-preference | OK | WRONG | OK | OK | UNK | UNK |
| 75832dbd | single-session-preference | UNK | WRONG | UNK | WRONG | UNK | UNK |
| e47becba | single-session-user | OK | OK | OK | OK | OK | OK |
| 118b2229 | single-session-user | OK | OK | OK | OK | OK | OK |
| 51a45a95 | single-session-user | UNK | WRONG | WRONG | WRONG | UNK | WRONG |

## 4. 从矩阵能直接读出的结论

1. **抽取确实丢信息**：7161e7e2、89527b6b 只有 exp4（直接检索原文）答对，事实版全部 miss；
2. **批内去重会过度合并**：gpt4_59c863d7 基线答对，批量/压缩/检索式都答错（5 个模型套件被数成 3 个）；
3. **属性拆散是持续性失败**：51a45a95 在 6 个实验里全错，换抽取策略也修不好；
4. **原文会暴露冲突**：6aeb4375 基线/批量答对，检索式却因"four vs three"并存答 unknown；
5. **单次结果有波动**：c4f10528 只有基线答对，其它实验都 miss，说明 15 题下单题翻转会明显影响精度。

## 5. 对报告的用途

- 把"精度低"从主观判断变成可计数的事实：9 个失败里 7 个是 unknown（检索/召回问题），2 个是答错（冲突问题）；
- 为后续优化提供依据：优先修检索（5 题 unknown），再做冲突消解（2 题答错）；
- 说明 15 题的局限：单题翻转就是 6.7 个百分点，精度只作方向性参考。
