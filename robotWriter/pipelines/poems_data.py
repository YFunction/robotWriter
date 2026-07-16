"""
poems_data.py — 经典名句数据库（短句版）

每条只收录最出名的那一两句，适合书法书写。
"""

POEMS = [
    # ═══ 四字成语/吉语 ═══
    {"title": "天道酬勤", "author": "《周易》", "dynasty": "先秦", "content": "天道酬勤", "category": "四字吉语"},
    {"title": "厚德载物", "author": "《周易》", "dynasty": "先秦", "content": "厚德载物", "category": "四字吉语"},
    {"title": "上善若水", "author": "《老子》", "dynasty": "先秦", "content": "上善若水", "category": "四字吉语"},
    {"title": "宁静致远", "author": "诸葛亮", "dynasty": "三国", "content": "宁静致远", "category": "四字吉语"},
    {"title": "海纳百川", "author": "林则徐", "dynasty": "清", "content": "海纳百川\n有容乃大", "category": "四字吉语"},
    {"title": "大展宏图", "author": "韩愈", "dynasty": "唐", "content": "大展宏图", "category": "四字吉语"},
    {"title": "马到成功", "author": "俗语", "dynasty": "—", "content": "马到成功", "category": "四字吉语"},
    {"title": "万事如意", "author": "俗语", "dynasty": "—", "content": "万事如意", "category": "四字吉语"},
    {"title": "知行合一", "author": "王阳明", "dynasty": "明", "content": "知行合一", "category": "四字吉语"},
    {"title": "大器晚成", "author": "《老子》", "dynasty": "先秦", "content": "大器晚成", "category": "四字吉语"},

    # ═══ 五言名句 ═══
    {"title": "欲穷千里目", "author": "王之涣", "dynasty": "唐", "content": "欲穷千里目\n更上一层楼", "category": "五言名句"},
    {"title": "举头望明月", "author": "李白", "dynasty": "唐", "content": "举头望明月\n低头思故乡", "category": "五言名句"},
    {"title": "海内存知己", "author": "王勃", "dynasty": "唐", "content": "海内存知己\n天涯若比邻", "category": "五言名句"},
    {"title": "会当凌绝顶", "author": "杜甫", "dynasty": "唐", "content": "会当凌绝顶\n一览众山小", "category": "五言名句"},
    {"title": "采菊东篱下", "author": "陶渊明", "dynasty": "东晋", "content": "采菊东篱下\n悠然见南山", "category": "五言名句"},
    {"title": "大漠孤烟直", "author": "王维", "dynasty": "唐", "content": "大漠孤烟直\n长河落日圆", "category": "五言名句"},
    {"title": "明月松间照", "author": "王维", "dynasty": "唐", "content": "明月松间照\n清泉石上流", "category": "五言名句"},
    {"title": "野火烧不尽", "author": "白居易", "dynasty": "唐", "content": "野火烧不尽\n春风吹又生", "category": "五言名句"},
    {"title": "谁知盘中餐", "author": "李绅", "dynasty": "唐", "content": "谁知盘中餐\n粒粒皆辛苦", "category": "五言名句"},
    {"title": "夕阳无限好", "author": "李商隐", "dynasty": "唐", "content": "夕阳无限好\n只是近黄昏", "category": "五言名句"},
    {"title": "千山鸟飞绝", "author": "柳宗元", "dynasty": "唐", "content": "千山鸟飞绝\n万径人踪灭", "category": "五言名句"},
    {"title": "春眠不觉晓", "author": "孟浩然", "dynasty": "唐", "content": "春眠不觉晓\n处处闻啼鸟", "category": "五言名句"},

    # ═══ 七言名句 ═══
    {"title": "天生我材必有用", "author": "李白", "dynasty": "唐", "content": "天生我材必有用\n千金散尽还复来", "category": "七言名句"},
    {"title": "长风破浪会有时", "author": "李白", "dynasty": "唐", "content": "长风破浪会有时\n直挂云帆济沧海", "category": "七言名句"},
    {"title": "飞流直下三千尺", "author": "李白", "dynasty": "唐", "content": "飞流直下三千尺\n疑是银河落九天", "category": "七言名句"},
    {"title": "两岸猿声啼不住", "author": "李白", "dynasty": "唐", "content": "两岸猿声啼不住\n轻舟已过万重山", "category": "七言名句"},
    {"title": "抽刀断水水更流", "author": "李白", "dynasty": "唐", "content": "抽刀断水水更流\n举杯消愁愁更愁", "category": "七言名句"},
    {"title": "两个黄鹂鸣翠柳", "author": "杜甫", "dynasty": "唐", "content": "两个黄鹂鸣翠柳\n一行白鹭上青天", "category": "七言名句"},
    {"title": "无边落木萧萧下", "author": "杜甫", "dynasty": "唐", "content": "无边落木萧萧下\n不尽长江滚滚来", "category": "七言名句"},
    {"title": "出师未捷身先死", "author": "杜甫", "dynasty": "唐", "content": "出师未捷身先死\n长使英雄泪满襟", "category": "七言名句"},
    {"title": "沉舟侧畔千帆过", "author": "刘禹锡", "dynasty": "唐", "content": "沉舟侧畔千帆过\n病树前头万木春", "category": "七言名句"},
    {"title": "旧时王谢堂前燕", "author": "刘禹锡", "dynasty": "唐", "content": "旧时王谢堂前燕\n飞入寻常百姓家", "category": "七言名句"},
    {"title": "商女不知亡国恨", "author": "杜牧", "dynasty": "唐", "content": "商女不知亡国恨\n隔江犹唱后庭花", "category": "七言名句"},
    {"title": "春蚕到死丝方尽", "author": "李商隐", "dynasty": "唐", "content": "春蚕到死丝方尽\n蜡炬成灰泪始干", "category": "七言名句"},
    {"title": "身无彩凤双飞翼", "author": "李商隐", "dynasty": "唐", "content": "身无彩凤双飞翼\n心有灵犀一点通", "category": "七言名句"},
    {"title": "此情可待成追忆", "author": "李商隐", "dynasty": "唐", "content": "此情可待成追忆\n只是当时已惘然", "category": "七言名句"},
    {"title": "忽如一夜春风来", "author": "岑参", "dynasty": "唐", "content": "忽如一夜春风来\n千树万树梨花开", "category": "七言名句"},
    {"title": "同是天涯沦落人", "author": "白居易", "dynasty": "唐", "content": "同是天涯沦落人\n相逢何必曾相识", "category": "七言名句"},
    {"title": "曾经沧海难为水", "author": "元稹", "dynasty": "唐", "content": "曾经沧海难为水\n除却巫山不是云", "category": "七言名句"},
    {"title": "春风得意马蹄疾", "author": "孟郊", "dynasty": "唐", "content": "春风得意马蹄疾\n一日看尽长安花", "category": "七言名句"},

    # ═══ 宋词名句 ═══
    {"title": "但愿人长久", "author": "苏轼", "dynasty": "宋", "content": "但愿人长久\n千里共婵娟", "category": "宋词名句"},
    {"title": "大江东去", "author": "苏轼", "dynasty": "宋", "content": "大江东去\n浪淘尽千古风流人物", "category": "宋词名句"},
    {"title": "人生如梦", "author": "苏轼", "dynasty": "宋", "content": "人生如梦\n一尊还酹江月", "category": "宋词名句"},
    {"title": "回首向来萧瑟处", "author": "苏轼", "dynasty": "宋", "content": "回首向来萧瑟处\n也无风雨也无晴", "category": "宋词名句"},
    {"title": "不识庐山真面目", "author": "苏轼", "dynasty": "宋", "content": "不识庐山真面目\n只缘身在此山中", "category": "宋词名句"},
    {"title": "天涯何处无芳草", "author": "苏轼", "dynasty": "宋", "content": "天涯何处无芳草\n多情却被无情恼", "category": "宋词名句"},
    {"title": "衣带渐宽终不悔", "author": "柳永", "dynasty": "宋", "content": "衣带渐宽终不悔\n为伊消得人憔悴", "category": "宋词名句"},
    {"title": "多情自古伤离别", "author": "柳永", "dynasty": "宋", "content": "多情自古伤离别\n杨柳岸晓风残月", "category": "宋词名句"},
    {"title": "众里寻他千百度", "author": "辛弃疾", "dynasty": "宋", "content": "众里寻他千百度\n蓦然回首那人却在灯火阑珊处", "category": "宋词名句"},
    {"title": "醉里挑灯看剑", "author": "辛弃疾", "dynasty": "宋", "content": "醉里挑灯看剑\n梦回吹角连营", "category": "宋词名句"},
    {"title": "才下眉头却上心头", "author": "李清照", "dynasty": "宋", "content": "此情无计可消除\n才下眉头却上心头", "category": "宋词名句"},
    {"title": "知否知否", "author": "李清照", "dynasty": "宋", "content": "知否知否\n应是绿肥红瘦", "category": "宋词名句"},
    {"title": "寻寻觅觅", "author": "李清照", "dynasty": "宋", "content": "寻寻觅觅冷冷清清\n凄凄惨惨戚戚", "category": "宋词名句"},
    {"title": "莫等闲", "author": "岳飞", "dynasty": "宋", "content": "莫等闲白了少年头\n空悲切", "category": "宋词名句"},
    {"title": "两情若是久长时", "author": "秦观", "dynasty": "宋", "content": "两情若是久长时\n又岂在朝朝暮暮", "category": "宋词名句"},
    {"title": "无可奈何花落去", "author": "晏殊", "dynasty": "宋", "content": "无可奈何花落去\n似曾相识燕归来", "category": "宋词名句"},

    # ═══ 李煜名词 ═══
    {"title": "问君能有几多愁", "author": "李煜", "dynasty": "南唐", "content": "问君能有几多愁\n恰似一江春水向东流", "category": "李煜名词"},
    {"title": "剪不断理还乱", "author": "李煜", "dynasty": "南唐", "content": "剪不断理还乱\n是离愁", "category": "李煜名词"},
    {"title": "别时容易见时难", "author": "李煜", "dynasty": "南唐", "content": "别时容易见时难\n流水落花春去也", "category": "李煜名词"},

    # ═══ 名言警句 ═══
    {"title": "先天下之忧而忧", "author": "范仲淹", "dynasty": "宋", "content": "先天下之忧而忧\n后天下之乐而乐", "category": "名言警句"},
    {"title": "出淤泥而不染", "author": "周敦颐", "dynasty": "宋", "content": "出淤泥而不染\n濯清涟而不妖", "category": "名言警句"},
    {"title": "山不在高", "author": "刘禹锡", "dynasty": "唐", "content": "山不在高有仙则名\n水不在深有龙则灵", "category": "名言警句"},
    {"title": "落红不是无情物", "author": "龚自珍", "dynasty": "清", "content": "落红不是无情物\n化作春泥更护花", "category": "名言警句"},
    {"title": "宝剑锋从磨砺出", "author": "俗语", "dynasty": "—", "content": "宝剑锋从磨砺出\n梅花香自苦寒来", "category": "名言警句"},
    {"title": "书山有路勤为径", "author": "韩愈", "dynasty": "唐", "content": "书山有路勤为径\n学海无涯苦作舟", "category": "名言警句"},
    {"title": "人生自古谁无死", "author": "文天祥", "dynasty": "宋", "content": "人生自古谁无死\n留取丹心照汗青", "category": "名言警句"},
    {"title": "天行健", "author": "《周易》", "dynasty": "先秦", "content": "天行健\n君子以自强不息", "category": "名言警句"},
    {"title": "路漫漫其修远兮", "author": "屈原", "dynasty": "先秦", "content": "路漫漫其修远兮\n吾将上下而求索", "category": "名言警句"},
    {"title": "老骥伏枥", "author": "曹操", "dynasty": "东汉", "content": "老骥伏枥志在千里\n烈士暮年壮心不已", "category": "名言警句"},
    {"title": "天下兴亡", "author": "顾炎武", "dynasty": "明末清初", "content": "天下兴亡\n匹夫有责", "category": "名言警句"},
    {"title": "不经一番寒彻骨", "author": "黄檗禅师", "dynasty": "唐", "content": "不经一番寒彻骨\n怎得梅花扑鼻香", "category": "名言警句"},
    {"title": "近水楼台先得月", "author": "苏麟", "dynasty": "宋", "content": "近水楼台先得月\n向阳花木易为春", "category": "名言警句"},
    {"title": "纸上得来终觉浅", "author": "陆游", "dynasty": "宋", "content": "纸上得来终觉浅\n绝知此事要躬行", "category": "名言警句"},
    {"title": "问渠那得清如许", "author": "朱熹", "dynasty": "宋", "content": "问渠那得清如许\n为有源头活水来", "category": "名言警句"},
    {"title": "等闲识得东风面", "author": "朱熹", "dynasty": "宋", "content": "等闲识得东风面\n万紫千红总是春", "category": "名言警句"},
    {"title": "春色满园关不住", "author": "叶绍翁", "dynasty": "宋", "content": "春色满园关不住\n一枝红杏出墙来", "category": "名言警句"},
    {"title": "接天莲叶无穷碧", "author": "杨万里", "dynasty": "宋", "content": "接天莲叶无穷碧\n映日荷花别样红", "category": "名言警句"},
    {"title": "羌笛何须怨杨柳", "author": "王之涣", "dynasty": "唐", "content": "羌笛何须怨杨柳\n春风不度玉门关", "category": "名言警句"},
    {"title": "葡萄美酒夜光杯", "author": "王翰", "dynasty": "唐", "content": "葡萄美酒夜光杯\n欲饮琵琶马上催", "category": "名言警句"},
    {"title": "滚滚长江东逝水", "author": "杨慎", "dynasty": "明", "content": "滚滚长江东逝水\n浪花淘尽英雄", "category": "名言警句"},
    {"title": "千磨万击还坚劲", "author": "郑燮", "dynasty": "清", "content": "千磨万击还坚劲\n任尔东西南北风", "category": "名言警句"},
    {"title": "为天地立心", "author": "张载", "dynasty": "宋", "content": "为天地立心\n为生民立命", "category": "名言警句"},

    # ═══ 对联 ═══
    {"title": "春风大雅能容物", "author": "对联", "dynasty": "—", "content": "春风大雅能容物\n秋水文章不染尘", "category": "对联"},
    {"title": "有关家国书常读", "author": "对联", "dynasty": "—", "content": "有关家国书常读\n无益身心事莫为", "category": "对联"},
    {"title": "苟利国家生死以", "author": "林则徐", "dynasty": "清", "content": "苟利国家生死以\n岂因祸福避趋之", "category": "对联"},
    {"title": "铁肩担道义", "author": "李大钊", "dynasty": "近代", "content": "铁肩担道义\n妙手著文章", "category": "对联"},
    {"title": "风声雨声读书声", "author": "顾宪成", "dynasty": "明", "content": "风声雨声读书声声声入耳\n家事国事天下事事事关心", "category": "对联"},
]


def get_poems_by_category(category: str = None):
    """按分类筛选名句"""
    if category is None or category == "全部":
        return POEMS
    return [p for p in POEMS if p.get("category") == category]


def get_categories():
    """获取所有分类"""
    seen = set()
    cats = []
    for p in POEMS:
        c = p.get("category", "其他")
        if c not in seen:
            seen.add(c)
            cats.append(c)
    return sorted(cats)


def search_poems(query: str):
    """搜索名句（标题、出处、内容）"""
    q = query.lower()
    return [p for p in POEMS
            if q in p["title"].lower()
            or q in p["author"].lower()
            or q in p["content"].lower()]


def get_poem_by_index(idx: int):
    """按索引获取名句"""
    if 0 <= idx < len(POEMS):
        return POEMS[idx]
    return None


def get_poems_by_category(category: str = None):
    """按分类筛选诗词"""
    if category is None or category == "全部":
        return POEMS
    return [p for p in POEMS if p.get("category") == category]


def get_categories():
    """获取所有分类"""
    seen = set()
    cats = []
    for p in POEMS:
        c = p.get("category", "其他")
        if c not in seen:
            seen.add(c)
            cats.append(c)
    return sorted(cats)


def search_poems(query: str):
    """搜索诗词（标题、作者、内容）"""
    q = query.lower()
    return [p for p in POEMS
            if q in p["title"].lower()
            or q in p["author"].lower()
            or q in p["content"].lower()]


def get_poem_by_index(idx: int):
    """按索引获取诗词"""
    if 0 <= idx < len(POEMS):
        return POEMS[idx]
    return None
