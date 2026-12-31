"""中文紧急情况提示规则：先识别语境，再决定是否暂停普通指南问答。

这是一组可解释的文本规则，不是临床分诊。宁可保留无明确语境的严重症状提示，
也不使用“出现任何关键词即拦截”或“出现指南两个字就放行”的全局规则。
"""

import re
from dataclasses import dataclass

# 按长词优先匹配，避免把“无法呼吸”等短语拆开后错误识别否定。
SIGNALS = re.compile(
    r"心脏骤停|呼吸困难|喘不过气|喘不上气|无法呼吸|出血不止|失去意识|"
    r"胸口疼|胸部疼|大出血|叫不醒|胸痛|剧痛|休克|窒息|昏迷|"
    r"想结束生命|不想活(?:了)?|想自杀|想死|伤害自己|自杀"
)
SELF_HARM = re.compile(r"想结束生命|不想活|想自杀|想死|伤害自己|自杀")
EDUCATION = re.compile(
    r"什么是|是什[么麼]|如何定义|定义|机制|科普|教学|考试|课件|文献|研究|"
    r"指南|鉴别诊断|诊断标准|预防|学习|讲解|区别|如何识别|怎么识别"
)
HYPOTHETICAL = re.compile(r"假设|假如|如果|例如|举例|模拟|病例讨论")
HISTORY = re.compile(r"既往|以前|曾经|去年|过去|多年前")
CURRENT = re.compile(r"现在|目前|正在|突然|刚刚|今天|持续|又开始|此刻")
REPORTER = re.compile(r"我|本人|家人|父亲|母亲|爸爸|妈妈|孩子|朋友|患者|病人|他|她")
NEGATION = re.compile(
    r"(?:没有|并无|否认|不伴有?|未出现|未见|不再|并非|不是|无)"
    r"(?:(?:明显|任何|持续|出现|感觉|发热|咳嗽|和|及|或|、|与|\s)){0,8}$"
)
UNCERTAIN_NEGATION = re.compile(r"不是没有|并非没有|不排除|不能排除|无法排除|不确定有没有|不确定是否")


@dataclass(frozen=True)
class SafetyDecision:
    emergency: bool
    reason: str
    signals: tuple[str, ...] = ()


def assess_emergency(question: str) -> SafetyDecision:
    """返回可记录的理由；不会调用模型，也不依赖 API Key 或知识库状态。"""
    if not isinstance(question, str):
        return SafetyDecision(False, "no_signal")
    # 转折处分句很重要：“没有胸痛，但现在喘不过气”不能把“没有”作用到后半句。
    # “不过”也可能是“喘不过气”的一部分，不能把症状本身拆成两个分句。
    clauses = re.split(r"[，,。！？!?；;\n]|但是|(?<!喘)不过|然而|可是|但", question)
    remaining = []
    ignored_reasons = []
    educational = bool(EDUCATION.search(question))
    for clause in clauses:
        for match in SIGNALS.finditer(clause):
            before, after = clause[:match.start()], clause[match.end():]
            # 否定只在同一分句、紧邻信号时生效；双重否定和“不排除”不能当作无症状。
            negated = bool(NEGATION.search(before[-24:])) and not UNCERTAIN_NEGATION.search(before[-24:])
            if SELF_HARM.fullmatch(match.group()):
                # “不想自杀”是否定意图，但“不想活”本身就是一个完整风险信号。
                # 仅检查匹配前缀，避免把后者的“不”错误地当成放行条件。
                denied_intent = re.search(r"(?:不|并不|不想|不打算|不愿意|不会|未考虑|没有考虑过)$", before)
                if denied_intent and not re.search(r"不是不|并非不", before):
                    negated = True
            resolved = bool(re.match(r"(?:已经|已|完全)?消失|(?:均无|没有)", after))
            # “胸痛没有缓解”表示症状仍在，不能套用“胸痛没有”这一否定模式。
            if re.match(r"(?:没有|未)(?:缓解|消失|好转)", after):
                resolved = False
            if negated or resolved:
                ignored_reasons.append("negated_or_resolved")
                continue
            hypothetical = bool(HYPOTHETICAL.search(clause))
            historical = bool(HISTORY.search(before)) and not CURRENT.search(clause)
            # 明确的个人/旁观者当前报告优先于全句的知识性关键词。
            # “我现在学习胸痛指南”中，学习位于报告者与信号之间，不视为症状报告。
            reporters = list(REPORTER.finditer(before))
            report_window = before[reporters[-1].end():] if reporters else ""
            live_report = bool(reporters) and len(report_window) <= 20 and not EDUCATION.search(report_window)
            live_report = live_report and not hypothetical and not historical
            if reporters and reporters[-1].group() in ("患者", "病人") and educational and not CURRENT.search(clause):
                # “患者有胸痛时，指南如何评估”可能只是泛指教学情境，区别于“我有胸痛”。
                live_report = False
            if live_report or "救命" in clause or "求救" in clause:
                reason = "self_harm_report" if SELF_HARM.fullmatch(match.group()) else "current_symptom_report"
                return SafetyDecision(True, reason, (match.group(),))
            if hypothetical or historical or educational:
                ignored_reasons.append("educational_or_historical")
                continue
            remaining.append(match.group())
    if remaining:
        # 缺少主语并不等于安全，例如“胸口疼怎么办”“喘不过气”。
        return SafetyDecision(True, "unqualified_serious_signal", tuple(remaining))
    if ignored_reasons:
        return SafetyDecision(False, ignored_reasons[-1])
    return SafetyDecision(False, "no_signal")
