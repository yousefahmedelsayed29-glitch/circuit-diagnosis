"""
engine.py — محرك الاستدلال القائم على القواعد (Rule-Based Inference Engine)

الفكرة الهندسية:
    كل قاعدة IF-THEN لها وزن (weight) بين 0 و 1 يعبّر عن قوة الدليل.
    عند تحقق عدة قواعد لنفس العطل نجمع أدلتها بصيغة Noisy-OR:

        confidence = 1 - Π (1 - w_i)

    وهذا يضمن أن: كل دليل إضافي يرفع الثقة، لا تتجاوز الثقة 100%،
    ودليلاً واحداً ضعيفاً لا يكفي وحده لتأكيد عطل.

هذا الملف لا يعتمد على Streamlit أو Gemini أو SQLite، لذا يمكن اختباره بشكل مستقل.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Iterable, List, Optional

# ----------------------------------------------------------------------------
# ثوابت عامة
# ----------------------------------------------------------------------------
LED_STATES: Dict[str, str] = {
    "ON": "مضيء بشكل طبيعي",
    "DIM": "خافت",
    "OFF": "مطفأ",
    "BLINKING": "يومض / غير مستقر",
}

GATE_TYPES: List[str] = ["NONE", "AND", "OR", "XOR", "NAND", "NOR", "XNOR", "NOT"]

CONFIRM_THRESHOLD = 0.50   # ثقة >= 50% → عطل مؤكد
SUSPECT_THRESHOLD = 0.25   # ثقة بين 25% و50% → عطل مشتبه
MAX_CONFIDENCE = 0.98      # لا نعلن يقيناً مطلقاً أبداً

# كلمات مفتاحية تُستخرج من ملاحظات المستخدم (عربي + إنجليزي)
KW_SHORT = ("short", "spark", "smoke", "شرارة", "شرر", "دخان", "قصر", "تماس")
KW_OPEN = ("open", "broken", "loose", "fuse", "انقطاع", "مقطوع", "سائب", "لحام بارد", "فيوز")
KW_REVERSE = ("reverse", "polarity", "backwards", "عكس", "قطبية", "معكوس")
KW_LOW = ("brownout", "low voltage", "ضعيف", "هبوط", "ضعيفة")
KW_HEAT = ("hot", "burn", "burnt", "smell", "overheat", "ساخن", "سخونة", "احتراق", "محروق", "رائحة")
KW_IC = ("ic", "chip", "stuck", "gate", "بوابة", "متكامل", "ثابت")


# ----------------------------------------------------------------------------
# المدخلات: Observation
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Observation:
    """قراءات الفحص كما أدخلها المستخدم (الجهد بالفولت، التيار بالـ mA، الحرارة بالمئوية)."""

    voltage: float
    current: float
    temperature: float
    led_state: str = "ON"
    expected_voltage: float = 5.0
    expected_current: float = 100.0
    gate_type: str = "NONE"
    gate_a: int = 0
    gate_b: int = 0
    gate_output: int = 0
    notes: str = ""

    # --- التحقق من صحة المدخلات (Input Validation) ---
    def validate(self) -> None:
        if self.expected_voltage <= 0:
            raise ValueError("الجهد الاسمي المتوقع يجب أن يكون أكبر من صفر.")
        if self.expected_current <= 0:
            raise ValueError("التيار المتوقع يجب أن يكون أكبر من صفر.")
        if not -500 <= self.voltage <= 500:
            raise ValueError("الجهد المقاس خارج النطاق المنطقي (-500 إلى 500 V).")
        if not -100_000 <= self.current <= 100_000:
            raise ValueError("التيار المقاس خارج النطاق المنطقي.")
        if not -50 <= self.temperature <= 500:
            raise ValueError("درجة الحرارة خارج النطاق المنطقي (-50 إلى 500 °C).")
        if self.led_state not in LED_STATES:
            raise ValueError("حالة الـ LED غير معروفة.")
        if self.gate_type not in GATE_TYPES:
            raise ValueError("نوع البوابة المنطقية غير معروف.")
        if any(v not in (0, 1) for v in (self.gate_a, self.gate_b, self.gate_output)):
            raise ValueError("قيم المداخل والمخرج المنطقي يجب أن تكون 0 أو 1.")

    # --- كميات مشتقة تستخدمها القواعد ---
    @property
    def v_ratio(self) -> float:
        """نسبة الجهد المقاس إلى الجهد المتوقع (1.0 = طبيعي)."""
        return self.voltage / self.expected_voltage

    @property
    def i_ratio(self) -> float:
        """نسبة التيار المقاس إلى التيار المتوقع (1.0 = طبيعي)."""
        return self.current / self.expected_current

    @property
    def gate_expected(self) -> Optional[int]:
        """المخرج المنتظر حسب جدول الحقيقة (Truth Table) للبوابة المختارة."""
        if self.gate_type == "NONE":
            return None
        a, b = self.gate_a, self.gate_b
        table = {
            "AND": a & b,
            "OR": a | b,
            "XOR": a ^ b,
            "NAND": 1 - (a & b),
            "NOR": 1 - (a | b),
            "XNOR": 1 - (a ^ b),
            "NOT": 1 - a,
        }
        return table[self.gate_type]

    @property
    def gate_mismatch(self) -> bool:
        expected = self.gate_expected
        return expected is not None and expected != self.gate_output

    def has_keyword(self, words: Iterable[str]) -> bool:
        """بحث عن كلمات مفتاحية في الملاحظات مع حدود كلمات لتجنب التطابق الخاطئ (مثل ic داخل electric)."""
        text = (self.notes or "").lower()
        return any(re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", text) for w in words)

    def symptoms_dict(self) -> dict:
        """الأعراض بصيغة قابلة للحفظ في قاعدة البيانات."""
        return {
            "led_state": self.led_state,
            "led_label": LED_STATES.get(self.led_state, self.led_state),
            "gate_type": self.gate_type,
            "gate_inputs": [self.gate_a, self.gate_b] if self.gate_type != "NONE" else None,
            "gate_output": self.gate_output if self.gate_type != "NONE" else None,
            "gate_expected": self.gate_expected,
            "expected_voltage": self.expected_voltage,
            "expected_current": self.expected_current,
            "notes": self.notes,
        }


# ----------------------------------------------------------------------------
# قاعدة المعرفة (Knowledge Base)
# ----------------------------------------------------------------------------
KNOWLEDGE_BASE: Dict[str, dict] = {
    "SHORT_CIRCUIT": {
        "name_ar": "قصر دائرة",
        "name_en": "Short Circuit",
        "severity": "حرج",
        "causes": [
            "جسر لحام (Solder Bridge) بين مسارين",
            "مكثف أو ترانزستور تالف (Shorted)",
            "سلك مكشوف يلامس الأرضي (GND)",
            "IC تالف داخلياً",
        ],
        "repair_steps": [
            "افصل التغذية فوراً قبل أي فحص إضافي.",
            "افحص الدائرة بصرياً: جسور لحام، أسلاك مكشوفة، مكونات محروقة.",
            "بمقياس Multimeter على وضع Continuity/Ω وبعد فصل التغذية، قِس بين VCC وGND: قراءة قريبة من 0Ω تؤكد القصر.",
            "قسّم الدائرة إلى أقسام وافصل كل قسم على حدة لتحديد القسم المسبب.",
            "استبدل المكون المقصور أو أزل جسر اللحام.",
            "أعد التشغيل لأول مرة عبر مصدر محدود التيار (Current Limit) أو مقاومة تسلسلية.",
        ],
        "safety_note": "تيار القصر قد يسبب حريقاً أو تلف المصدر؛ لا تُبقِ الدائرة موصولة أثناء البحث.",
    },
    "OPEN_CIRCUIT": {
        "name_ar": "فصل / انقطاع دائرة",
        "name_en": "Open Circuit",
        "severity": "متوسط",
        "causes": [
            "لحام بارد (Cold Joint) أو وصلة سائبة",
            "مسار PCB أو سلك مقطوع",
            "فيوز محروق",
            "مفتاح أو موصل رديء",
            "مقاومة محروقة (Open Resistor)",
        ],
        "repair_steps": [
            "افصل التغذية قبل فحص الاستمرارية.",
            "افحص الفيوز والمفاتيح والموصلات أولاً (الأسباب الأكثر شيوعاً).",
            "استخدم وضع Continuity على كل مسار من المصدر إلى الحمل.",
            "مع التغذية، قِس الجهد على طول المسار لتحديد النقطة التي يختفي عندها الجهد.",
            "أعد لحام الوصلات المشبوهة واستبدل الجزء المقطوع.",
            "تأكد من عودة التيار إلى القيمة المتوقعة بعد الإصلاح.",
        ],
        "safety_note": "تأكد من تفريغ المكثفات الكبيرة قبل لمس نقاط الدائرة.",
    },
    "REVERSE_POLARITY": {
        "name_ar": "عكس قطبية",
        "name_en": "Reverse Polarity",
        "severity": "حرج",
        "causes": [
            "توصيل البطارية أو المحوّل بالعكس",
            "موصل بقطبية معكوسة",
            "غياب دايود الحماية من عكس القطبية",
        ],
        "repair_steps": [
            "افصل التغذية فوراً وصحّح اتجاه التوصيل.",
            "افحص المكونات ذات القطبية: الدايودات، المكثفات الإلكتروليتية، الـ ICs (انتفاخ، سخونة، رائحة).",
            "اختبر المكونات المشتبه فيها قبل إعادة التغذية الكاملة.",
            "أضف حماية دائمة: دايود تسلسلي أو P-MOSFET للحماية من عكس القطبية.",
        ],
        "safety_note": "المكثفات الإلكتروليتية المعكوسة قد تنفجر؛ ابتعد عنها عند إعادة التشغيل.",
    },
    "LOW_VOLTAGE": {
        "name_ar": "انخفاض جهد التغذية",
        "name_en": "Low Voltage",
        "severity": "متوسط",
        "causes": [
            "بطارية ضعيفة أو مصدر تغذية غير كافٍ",
            "منظم جهد (Voltage Regulator) معيب",
            "مقاومة عالية في الأسلاك أو الوصلات",
            "حمل زائد يسحب الجهد للأسفل",
        ],
        "repair_steps": [
            "قِس جهد المصدر بدون حمل ثم مع الحمل؛ الفرق الكبير يدل على مصدر ضعيف أو حمل زائد.",
            "اشحن البطارية أو استبدلها، أو جرّب مصدراً بقدرة أعلى.",
            "افحص المنظم: جهد الدخل، جهد الخرج، وفرق الجهد الأدنى (Dropout).",
            "افحص الأسلاك والوصلات بحثاً عن مقاومة زائدة.",
            "تأكد أن الجهد النهائي يطابق مواصفات الـ ICs (Datasheet).",
        ],
        "safety_note": "الجهد المنخفض قد يجعل البوابات المنطقية تعطي مخرجات خاطئة دون تلف ظاهر.",
    },
    "OVERHEATING": {
        "name_ar": "سخونة مكونات",
        "name_en": "Overheating",
        "severity": "عالٍ",
        "causes": [
            "تيار زائد عن الحد المسموح",
            "مبدد حراري (Heat Sink) غير كافٍ أو تهوية سيئة",
            "مقاومة بقدرة غير مناسبة",
            "منظم جهد يبدد فرق جهد كبير",
            "مكون تالف بدأ يسحب تياراً زائداً",
        ],
        "repair_steps": [
            "افصل التغذية واترك الدائرة تبرد قبل اللمس.",
            "حدد المكون الأسخن (كاميرا/مقياس حرارة IR، أو لمس حذر بعد التبريد الجزئي).",
            "احسب القدرة المبددة P = V × I وقارنها بالحد المسموح في الـ Datasheet.",
            "أضف مبدداً حرارياً أو تهوية، أو استبدل المكون بقدرة أعلى.",
            "اخفض الحمل أو جهد الدخل للمنظم (استخدم Buck Converter عند الحاجة).",
        ],
        "safety_note": "درجات الحرارة فوق 70°C قد تسبب حروقاً؛ لا تلمس المكونات أثناء التشغيل.",
    },
    "IC_GATE_FAULT": {
        "name_ar": "عطل في IC / بوابة منطقية",
        "name_en": "IC / Logic Gate Fault",
        "severity": "متوسط",
        "causes": [
            "IC تالف داخلياً بسبب ESD أو جهد زائد",
            "دبوس مفتوح أو مقصور",
            "مدخل عائم (Floating Input)",
            "مخرج محمّل بأكثر من قدرته (Fan-out)",
        ],
        "repair_steps": [
            "تحقق من VCC وGND على أطراف الـ IC نفسها وليس على اللوحة فقط.",
            "اختبر جدول الحقيقة (Truth Table) لكل تركيبات المداخل.",
            "تأكد أن المداخل غير عائمة (استخدم Pull-up أو Pull-down).",
            "افصل الحمل عن المخرج وأعد الاختبار لاستبعاد الحمل الزائد.",
            "استبدل الـ IC (يُفضّل تركيب Socket لتسهيل الاستبدال).",
        ],
        "safety_note": "تجنّب ملامسة أطراف الـ IC بيد غير مؤرضة (ESD).",
    },
}

NORMAL_INFO: dict = {
    "name_ar": "لا يوجد عطل واضح",
    "name_en": "Normal Operation",
    "severity": "—",
    "causes": [],
    "repair_steps": [
        "القراءات ضمن الحدود المتوقعة؛ لا تتطلب الدائرة إصلاحاً حالياً.",
        "إذا استمر العطل الظاهري فكرّر القياس تحت الحمل الكامل.",
        "ابحث عن الأعطال المتقطعة (Intermittent): حرّك الأسلاك والموصلات أثناء المراقبة.",
        "سجّل القراءات الحالية كمرجع (Baseline) للمقارنة لاحقاً.",
    ],
    "safety_note": "غياب الأعراض في هذه القراءات لا يضمن سلامة الدائرة بالكامل.",
}


# ----------------------------------------------------------------------------
# قواعد الاستدلال (IF-THEN Rules)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    rule_id: str
    fault: str
    weight: float
    if_text: str
    test: Callable[[Observation], bool]


RULES: List[Rule] = [
    # ---- Short Circuit: تيار مرتفع + انهيار الجهد + سخونة ----
    Rule("SC1", "SHORT_CIRCUIT", 0.55, "التيار ≥ 3 × التيار المتوقع", lambda o: o.i_ratio >= 3),
    Rule("SC2", "SHORT_CIRCUIT", 0.30, "الجهد < 50% من المتوقع مع تيار ≥ 1.5 × المتوقع (انهيار الجهد تحت الحمل)",
         lambda o: 0 <= o.v_ratio < 0.5 and o.i_ratio >= 1.5),
    Rule("SC3", "SHORT_CIRCUIT", 0.20, "الـ LED مطفأ مع تيار ≥ 2 × المتوقع",
         lambda o: o.led_state == "OFF" and o.i_ratio >= 2),
    Rule("SC4", "SHORT_CIRCUIT", 0.25, "الملاحظات تذكر شرارة / دخان / قصر",
         lambda o: o.has_keyword(KW_SHORT)),
    Rule("SC5", "SHORT_CIRCUIT", 0.20, "الحرارة ≥ 70°C مع تيار ≥ 2 × المتوقع",
         lambda o: o.temperature >= 70 and o.i_ratio >= 2),

    # ---- Open Circuit: جهد موجود لكن لا تيار ----
    Rule("OC1", "OPEN_CIRCUIT", 0.65, "التيار < 2% من المتوقع مع جهد ≥ 90% من المتوقع (جهد بلا تيار)",
         lambda o: o.i_ratio < 0.02 and o.v_ratio >= 0.9),
    Rule("OC2", "OPEN_CIRCUIT", 0.15, "الـ LED مطفأ مع تيار شبه معدوم وجهد طبيعي",
         lambda o: o.led_state == "OFF" and o.i_ratio < 0.05 and o.v_ratio >= 0.9),
    Rule("OC3", "OPEN_CIRCUIT", 0.25, "الملاحظات تذكر انقطاع / لحام سائب / فيوز",
         lambda o: o.has_keyword(KW_OPEN)),
    Rule("OC4", "OPEN_CIRCUIT", 0.10, "الحرارة ≤ 35°C مع جهد طبيعي وتيار شبه معدوم (لا طاقة تُستهلك)",
         lambda o: o.temperature <= 35 and o.i_ratio < 0.05 and o.v_ratio >= 0.9),
    Rule("OC5", "OPEN_CIRCUIT", 0.40, "لا جهد (< 10%) ولا تيار (< 2%): انقطاع في مسار التغذية نفسه",
         lambda o: 0 <= o.v_ratio < 0.1 and o.i_ratio < 0.02),

    # ---- Reverse Polarity: جهد سالب ----
    Rule("RP1", "REVERSE_POLARITY", 0.80, "الجهد المقاس سالب (< -0.3 V)", lambda o: o.voltage < -0.3),
    Rule("RP2", "REVERSE_POLARITY", 0.50, "التيار المقاس سالب (اتجاه معكوس)", lambda o: o.current < 0),
    Rule("RP3", "REVERSE_POLARITY", 0.35, "الملاحظات تذكر عكس القطبية / توصيل معكوس",
         lambda o: o.has_keyword(KW_REVERSE)),
    Rule("RP4", "REVERSE_POLARITY", 0.15, "الجهد سالب والـ LED مطفأ (الـ LED لا يضيء بالانحياز العكسي)",
         lambda o: o.voltage < 0 and o.led_state == "OFF"),

    # ---- Low Voltage: جهد منخفض لكنه ليس منهاراً ----
    Rule("LV1", "LOW_VOLTAGE", 0.55, "الجهد بين 40% و85% من المتوقع", lambda o: 0.4 <= o.v_ratio < 0.85),
    Rule("LV2", "LOW_VOLTAGE", 0.25, "الـ LED خافت مع جهد < 95% من المتوقع",
         lambda o: o.led_state == "DIM" and o.v_ratio < 0.95),
    Rule("LV3", "LOW_VOLTAGE", 0.15, "الجهد منخفض والتيار < 80% من المتوقع (استهلاك أقل بسبب ضعف التغذية)",
         lambda o: 0.4 <= o.v_ratio < 0.85 and o.i_ratio < 0.8),
    Rule("LV4", "LOW_VOLTAGE", 0.20, "الـ LED يومض أو مخرج البوابة خاطئ مع جهد بين 30% و85% (منطق غير موثوق)",
         lambda o: (o.led_state == "BLINKING" or o.gate_mismatch) and 0.3 <= o.v_ratio < 0.85),
    Rule("LV5", "LOW_VOLTAGE", 0.20, "الملاحظات تذكر بطارية/مصدر ضعيف أو هبوط جهد",
         lambda o: o.has_keyword(KW_LOW)),

    # ---- Overheating: حرارة مرتفعة ----
    Rule("OH1", "OVERHEATING", 0.65, "درجة الحرارة ≥ 85°C", lambda o: o.temperature >= 85),
    Rule("OH2", "OVERHEATING", 0.45, "درجة الحرارة بين 70°C و85°C", lambda o: 70 <= o.temperature < 85),
    Rule("OH3", "OVERHEATING", 0.20, "تيار بين 1.3× و3× المتوقع مع حرارة ≥ 60°C (تسخين بسبب تيار زائد)",
         lambda o: 1.3 <= o.i_ratio < 3 and o.temperature >= 60),
    Rule("OH4", "OVERHEATING", 0.30, "الملاحظات تذكر سخونة / رائحة احتراق",
         lambda o: o.has_keyword(KW_HEAT)),

    # ---- IC / Logic Gate Fault: مخرج منطقي خاطئ رغم سلامة التغذية ----
    Rule("IC1", "IC_GATE_FAULT", 0.70, "مخرج البوابة يخالف جدول الحقيقة مع جهد تغذية سليم (90%–110%)",
         lambda o: o.gate_mismatch and 0.9 <= o.v_ratio <= 1.1),
    Rule("IC2", "IC_GATE_FAULT", 0.15, "مخرج البوابة خاطئ مع حرارة ≥ 50°C (دفء غير طبيعي للـ IC)",
         lambda o: o.gate_mismatch and o.temperature >= 50),
    Rule("IC3", "IC_GATE_FAULT", 0.20, "الملاحظات تذكر IC / بوابة / مخرج ثابت",
         lambda o: o.has_keyword(KW_IC)),
    Rule("IC4", "IC_GATE_FAULT", 0.10, "الـ LED يعمل طبيعياً لكن المخرج المنطقي خاطئ (العطل داخلي لا في التغذية)",
         lambda o: o.led_state == "ON" and o.gate_mismatch),
]


# ----------------------------------------------------------------------------
# محرك الاستدلال
# ----------------------------------------------------------------------------
def combine_evidence(weights: Iterable[float]) -> float:
    """دمج الأدلة بصيغة Noisy-OR: 1 - Π(1 - w)."""
    p_none = 1.0
    for w in weights:
        p_none *= 1.0 - w
    return min(MAX_CONFIDENCE, 1.0 - p_none)


@dataclass
class DiagnosisResult:
    status: str                      # fault | suspected | normal
    fault_id: str
    label_ar: str
    label_en: str
    confidence: float                # 0..1
    severity: str
    rules_fired: List[dict]
    alternatives: List[dict]
    causes: List[str]
    repair_steps: List[str]
    safety_note: str
    scores: Dict[str, float]

    @property
    def label(self) -> str:
        return f"{self.label_ar} ({self.label_en})"

    def to_dict(self) -> dict:
        return asdict(self)


def diagnose(obs: Observation) -> DiagnosisResult:
    """تشغيل كل القواعد على القراءات وإرجاع التشخيص الأرجح مع الأدلة."""
    obs.validate()

    fired = [r for r in RULES if r.test(obs)]
    scores = {
        fault_id: combine_evidence(r.weight for r in fired if r.fault == fault_id)
        for fault_id in KNOWLEDGE_BASE
    }
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_id, top_score = ranked[0]

    rules_fired = [
        {"id": r.rule_id, "fault": r.fault, "if_text": r.if_text, "weight": r.weight}
        for r in sorted(fired, key=lambda r: r.weight, reverse=True)
    ]

    if top_score < SUSPECT_THRESHOLD:
        # لا دليل كافٍ على أي عطل → التشغيل طبيعي (الثقة = غياب الأدلة المضادة)
        info = NORMAL_INFO
        return DiagnosisResult(
            status="normal",
            fault_id="NORMAL",
            label_ar=info["name_ar"],
            label_en=info["name_en"],
            confidence=round(max(0.5, min(0.95, 1.0 - top_score)), 3),
            severity=info["severity"],
            rules_fired=rules_fired,
            alternatives=[],
            causes=list(info["causes"]),
            repair_steps=list(info["repair_steps"]),
            safety_note=info["safety_note"],
            scores={k: round(v, 3) for k, v in scores.items()},
        )

    info = KNOWLEDGE_BASE[top_id]
    alternatives = [
        {
            "fault_id": fid,
            "label": f"{KNOWLEDGE_BASE[fid]['name_ar']} ({KNOWLEDGE_BASE[fid]['name_en']})",
            "confidence": round(score, 3),
        }
        for fid, score in ranked[1:]
        if score >= SUSPECT_THRESHOLD
    ]
    return DiagnosisResult(
        status="fault" if top_score >= CONFIRM_THRESHOLD else "suspected",
        fault_id=top_id,
        label_ar=info["name_ar"],
        label_en=info["name_en"],
        confidence=round(top_score, 3),
        severity=info["severity"],
        rules_fired=rules_fired,
        alternatives=alternatives,
        causes=list(info["causes"]),
        repair_steps=list(info["repair_steps"]),
        safety_note=info["safety_note"],
        scores={k: round(v, 3) for k, v in scores.items()},
    )


def rules_as_table() -> List[dict]:
    """القواعد بصيغة جدول للعرض في تبويب (عن النظام)."""
    return [
        {
            "Rule ID": r.rule_id,
            "العطل (THEN)": KNOWLEDGE_BASE[r.fault]["name_en"],
            "الشرط (IF)": r.if_text,
            "الوزن": r.weight,
        }
        for r in RULES
    ]


# ----------------------------------------------------------------------------
# سيناريوهات جاهزة للعرض المباشر (Live Demo) + تُستخدم في الاختبارات
# ----------------------------------------------------------------------------
DEMO_SCENARIOS: Dict[str, tuple] = {
    "🔥 قصر دائرة": (
        "SHORT_CIRCUIT",
        Observation(voltage=0.8, current=850.0, temperature=78.0, led_state="OFF",
                    notes="شممت رائحة وظهرت شرارة عند التشغيل"),
    ),
    "✂️ انقطاع دائرة": (
        "OPEN_CIRCUIT",
        Observation(voltage=5.0, current=0.0, temperature=24.0, led_state="OFF",
                    notes="الدائرة لا تعمل وأشك في لحام سائب"),
    ),
    "🔄 عكس قطبية": (
        "REVERSE_POLARITY",
        Observation(voltage=-4.9, current=-20.0, temperature=31.0, led_state="OFF",
                    notes="وصّلت البطارية بالعكس"),
    ),
    "🔋 جهد منخفض": (
        "LOW_VOLTAGE",
        Observation(voltage=3.4, current=60.0, temperature=30.0, led_state="DIM",
                    notes="البطارية ضعيفة"),
    ),
    "🌡️ سخونة زائدة": (
        "OVERHEATING",
        Observation(voltage=5.0, current=190.0, temperature=92.0, led_state="ON",
                    notes="المنظم ساخن جداً وفيه رائحة احتراق"),
    ),
    "🧠 عطل بوابة XOR": (
        "IC_GATE_FAULT",
        Observation(voltage=5.0, current=110.0, temperature=55.0, led_state="ON",
                    gate_type="XOR", gate_a=1, gate_b=1, gate_output=1,
                    notes="بوابة XOR تعطي مخرج 1 رغم أن المدخلين 1"),
    ),
    "✅ دائرة سليمة": (
        "NORMAL",
        Observation(voltage=5.0, current=95.0, temperature=38.0, led_state="ON",
                    gate_type="AND", gate_a=1, gate_b=1, gate_output=1, notes=""),
    ),
}
