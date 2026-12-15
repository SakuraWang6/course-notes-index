"""Contracts for question classification and the router's streaming text filter."""

import pytest

from app.prompts import detect_question_type
from app.router import ThinkTagStripper


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("#选 下列哪种花是黄色的？", "mcq"),
        ("#判 玫瑰有多种颜色。", "tf"),
        ("#简 请概括花瓣的形状。", "short"),
        ("#论 分析花期与季节的关系。", "essay"),
        ("哪一项是植物？ A. 杨树 B. 麻雀", "mcq"),
        ("判断：向日葵会开花", "tf"),
        ("树木的年轮能帮助估算树龄，是否正确？", "tf"),
        ("森林里有多种植物（ ）", "tf"),
        ("试论述校园绿化的作用。", "essay"),
        ("请结合实例详细分析气候对花期的影响。", "essay"),
    ],
)
def test_classify_question_type(query, expected):
    kind, cleaned, _ = detect_question_type(query)
    assert kind == expected
    assert cleaned == (query[2:].strip() if query.startswith("#") else query)


def test_multiple_choice_options():
    _, _, options = detect_question_type("花朵的颜色？ A. 红色 B. 黄色")
    assert options == [("A", "红色"), ("B", "黄色")]


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["普通正文"], "普通正文"),
        (["<think>hidden</think>\n正文"], "正文"),
        (["前文<th", "ink>hidden</thi", "nk>后文"], "前文后文"),
        (["<think>a</think>A<think>b</think>B"], "AB"),
        (["可见<think>unfinished"], "可见"),
        (["保留普通标记 <code> 和残缺前缀 <th"], "保留普通标记 <code> 和残缺前缀 <th"),
    ],
)
def test_think_tag_stripping(chunks, expected):
    stripper = ThinkTagStripper()
    visible = "".join(stripper.feed(chunk) for chunk in chunks)
    assert visible + stripper.flush() == expected
