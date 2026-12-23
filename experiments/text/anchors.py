"""Original controlled anchors written by the editor, not taken from the benchmarks."""

EN = [
    ("movie", "wonderful", "horrible"),
    ("script", "clever", "stupid"),
    ("cast", "outstanding", "terrible"),
    ("story", "engaging", "boring"),
    ("ending", "satisfying", "disappointing"),
    ("concert", "excellent", "awful"),
    ("film", "beautiful", "ugly"),
    ("design", "brilliant", "clumsy"),
    ("food", "delicious", "disgusting"),
    ("trip", "delightful", "miserable"),
    ("service", "friendly", "rude"),
    ("performance", "impressive", "weak"),
    ("comedy", "funny", "dull"),
    ("acting", "convincing", "unconvincing"),
    ("book", "fascinating", "tedious"),
    ("dialogue", "enjoyable", "painful"),
    ("drama", "moving", "empty"),
    ("experience", "pleasant", "unpleasant"),
    ("game", "exciting", "annoying"),
    ("music", "amazing", "irritating"),
    ("meal", "great", "poor"),
    ("play", "charming", "absurd"),
    ("sequel", "fantastic", "lousy"),
    ("show", "fun", "tiresome"),
]
ZH = [
    ("电影", "精彩", "乏味"),
    ("餐馆", "干净", "脏乱"),
    ("小区", "安静", "嘈杂"),
    ("表演", "出色", "糟糕"),
    ("同事", "友善", "刻薄"),
    ("旅行", "愉快", "痛苦"),
    ("设计", "美观", "难看"),
    ("演员", "专业", "业余"),
    ("饭菜", "可口", "难吃"),
    ("产品", "精致", "粗糙"),
    ("员工", "勤快", "懒惰"),
    ("旅店", "舒适", "简陋"),
    ("配乐", "动人", "刺耳"),
    ("故事", "有趣", "无聊"),
    ("结局", "感人", "荒唐"),
    ("画面", "清晰", "模糊"),
    ("服务", "周到", "敷衍"),
    ("导游", "热情", "冷淡"),
    ("队友", "可靠", "自私"),
    ("比赛", "激烈", "沉闷"),
    ("孩子", "可爱", "讨厌"),
    ("旅程", "顺利", "坎坷"),
    ("司机", "耐心", "粗鲁"),
    ("小说", "生动", "枯燥"),
]


def pairs(lang):
    return [
        ("The " + s + " was " + v + ".") if lang == "en" else (s + "很" + v)
        for s, p, n in (EN if lang == "en" else ZH)
        for v in (p, n)
    ]
