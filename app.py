"""
app.py — واجهة Streamlit لنظام Electronic Circuit Diagnosis.

التشغيل:  streamlit run app.py
التبويبات: التشخيص الذكي | سجل الفحوصات | لوحة الإحصائيات | عن النظام
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

import ai_helper
import db
import engine
from engine import DEMO_SCENARIOS, GATE_TYPES, LED_STATES, Observation

st.set_page_config(page_title="Electronic Circuit Diagnosis", page_icon="🔌", layout="wide")
db.init_db()

# ----------------------------------------------------------------------------
# التنسيق (Dark theme أساسه .streamlit/config.toml) + اتجاه RTL للنصوص العربية
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
.block-container {padding-top: 1.2rem; max-width: 1250px;}
.stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
.stMarkdown h4, .stAlert p, label p {direction: rtl; text-align: right;}
.hero {background: linear-gradient(135deg,#0ea5e9 0%,#6366f1 100%); padding: 1.3rem 1.6rem;
       border-radius: 16px; margin-bottom: 1rem; direction: rtl; text-align: right;}
.hero h1 {margin: 0; color: #fff; font-size: 1.9rem;}
.hero p {margin: .3rem 0 0 0; color: #e0f2fe; font-size: 1rem;}
div[data-testid="stMetric"] {background: #111a2e; border: 1px solid #1f2d4d; padding: .8rem 1rem;
       border-radius: 12px; direction: rtl; text-align: right;}
</style>
<div class="hero">
  <h1>🔌 Electronic Circuit Diagnosis</h1>
  <p>نظام خبير هجين لتشخيص أعطال الدوائر الإلكترونية — Rule-Based Engine + Gemini AI</p>
</div>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# حالة النموذج (Session State) والسيناريوهات الجاهزة
# ----------------------------------------------------------------------------
DEFAULTS: Dict[str, Any] = {
    "f_exp_v": 5.0,
    "f_v": 5.0,
    "f_exp_i": 100.0,
    "f_i": 100.0,
    "f_temp": 30.0,
    "f_led": "ON",
    "f_gate": "NONE",
    "f_a": 0,
    "f_b": 0,
    "f_out": 0,
    "f_notes": "",
}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def state_from_obs(o: Observation) -> Dict[str, Any]:
    return {
        "f_exp_v": float(o.expected_voltage),
        "f_v": float(o.voltage),
        "f_exp_i": float(o.expected_current),
        "f_i": float(o.current),
        "f_temp": float(o.temperature),
        "f_led": o.led_state,
        "f_gate": o.gate_type,
        "f_a": int(o.gate_a),
        "f_b": int(o.gate_b),
        "f_out": int(o.gate_output),
        "f_notes": o.notes,
    }


def obs_from_state(s: Dict[str, Any]) -> Observation:
    return Observation(
        voltage=float(s["f_v"]),
        current=float(s["f_i"]),
        temperature=float(s["f_temp"]),
        led_state=s["f_led"],
        expected_voltage=float(s["f_exp_v"]),
        expected_current=float(s["f_exp_i"]),
        gate_type=s["f_gate"],
        gate_a=int(s["f_a"]),
        gate_b=int(s["f_b"]),
        gate_output=int(s["f_out"]),
        notes=(s["f_notes"] or "").strip(),
    )


def load_scenario() -> None:
    """Callback: تعبئة النموذج بسيناريو جاهز قبل إعادة الرسم."""
    name = st.session_state.get("scenario_choice")
    if name in DEMO_SCENARIOS:
        st.session_state.update(state_from_obs(DEMO_SCENARIOS[name][1]))


def save_record(obs: Observation, res: engine.DiagnosisResult, explanation_text: str) -> int:
    return db.add_diagnosis(
        voltage=obs.voltage,
        current=obs.current,
        temperature=obs.temperature,
        symptoms=obs.symptoms_dict(),
        diagnosis=res.label,
        confidence=res.confidence,
        rules_fired=[{"id": r["id"], "text": r["if_text"], "weight": r["weight"]} for r in res.rules_fired],
        ai_explanation=explanation_text,
    )


def seed_demo_data() -> int:
    """إدخال فحوصات تجريبية (Offline) لملء السجل واللوحة قبل العرض."""
    for _, (_, obs) in DEMO_SCENARIOS.items():
        res = engine.diagnose(obs)
        save_record(obs, res, ai_helper.offline_explanation(res))
    return len(DEMO_SCENARIOS)


def safe_json(text: Optional[str], fallback: Any) -> Any:
    try:
        return json.loads(text) if text else fallback
    except (TypeError, ValueError):
        return fallback


# ----------------------------------------------------------------------------
# الشريط الجانبي
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ الإعدادات")
    api_key_input = st.text_input(
        "Gemini API Key (اختياري)",
        type="password",
        help="لا يُحفظ في أي ملف. الأفضل ضبطه كمتغير بيئة GEMINI_API_KEY قبل التشغيل.",
    )
    api_key = api_key_input.strip() or None
    use_ai = st.toggle("استخدام Gemini AI للشرح", value=True)

    if use_ai and ai_helper.is_configured(api_key):
        st.success("✨ Gemini جاهز")
    elif use_ai:
        st.info("📘 لا يوجد مفتاح — سيعمل وضع Offline تلقائياً")
    else:
        st.info("📘 وضع Offline (Rule-only)")

    st.divider()
    st.subheader("🎬 سيناريوهات العرض")
    st.selectbox("اختر سيناريو جاهز", list(DEMO_SCENARIOS.keys()), key="scenario_choice")
    st.button("تحميل في النموذج", on_click=load_scenario, width="stretch")
    st.caption("يملأ نموذج التشخيص تلقائياً — مناسب للـ Live Demo.")

# ----------------------------------------------------------------------------
# عرض نتيجة التشخيص
# ----------------------------------------------------------------------------
def render_result(res: Dict[str, Any], exp: Dict[str, Any], record_id: int) -> None:
    label = f"{res['label_ar']} ({res['label_en']})"
    if res["status"] == "fault":
        st.error(f"🔴 تم تشخيص عطل: **{label}**")
    elif res["status"] == "suspected":
        st.warning(f"🟠 عطل مشتبه (ثقة متوسطة، يحتاج تأكيداً بالقياس): **{label}**")
    else:
        st.success(f"🟢 {label}")

    c1, c2, c3 = st.columns(3)
    c1.metric("التشخيص", res["label_en"])
    c2.metric("نسبة الثقة", f"{res['confidence'] * 100:.0f}%")
    c3.metric("درجة الخطورة", res["severity"])
    st.progress(min(max(res["confidence"], 0.0), 1.0))

    if res["alternatives"]:
        alt = "، ".join(f"{a['label']} — {a['confidence'] * 100:.0f}%" for a in res["alternatives"])
        st.caption(f"احتمالات بديلة: {alt}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### 🧩 القواعد التي تحققت (Rules Fired)")
        if res["rules_fired"]:
            st.dataframe(
                pd.DataFrame(
                    [{"Rule": r["id"], "الشرط (IF)": r["if_text"], "الوزن": r["weight"]} for r in res["rules_fired"]]
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.write("لم تتحقق أي قاعدة عطل — القراءات ضمن الحدود المتوقعة.")
    with right:
        st.markdown("#### 🛠️ خطوات الإصلاح")
        for i, step in enumerate(res["repair_steps"], 1):
            st.markdown(f"{i}. {step}")
        st.caption(f"⚠️ {res['safety_note']}")

    st.markdown("#### 🤖 الشرح الهندسي")
    if exp["source"] == "gemini":
        st.caption("المصدر: ✨ Gemini AI")
    else:
        st.caption("المصدر: 📘 Offline (Rule-only)" + (f" — {exp['note']}" if exp.get("note") else ""))
    st.markdown(exp["text"])
    st.caption(f"تم حفظ الفحص في السجل برقم #{record_id}")


# ----------------------------------------------------------------------------
# التبويبات
# ----------------------------------------------------------------------------
tab_diag, tab_hist, tab_stats, tab_about = st.tabs(
    ["🔍 التشخيص الذكي", "📜 سجل الفحوصات", "📊 لوحة الإحصائيات", "🏗️ عن النظام"]
)

# ---------------------------- 1) التشخيص الذكي ------------------------------
with tab_diag:
    st.subheader("New Diagnosis — أدخل قراءات الدائرة")
    with st.form("diag_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.number_input("الجهد الاسمي المتوقع (V)", 0.1, 100.0, step=0.1, key="f_exp_v")
            st.number_input("الجهد المقاس (V)", -100.0, 100.0, step=0.1, key="f_v",
                            help="أدخل قيمة سالبة إن قرأ الجهاز جهداً معكوساً.")
        with col2:
            st.number_input("التيار المتوقع (mA)", 0.1, 100000.0, step=1.0, key="f_exp_i")
            st.number_input("التيار المقاس (mA)", -100000.0, 100000.0, step=1.0, key="f_i")
        with col3:
            st.number_input("درجة الحرارة (°C)", -50.0, 500.0, step=1.0, key="f_temp")
            st.selectbox("حالة الـ LED", list(LED_STATES.keys()), format_func=lambda k: LED_STATES[k], key="f_led")

        st.markdown("**اختبار البوابة المنطقية / IC** (اختر «NONE» لتجاهله)")
        g1, g2, g3, g4 = st.columns(4)
        g1.selectbox("نوع البوابة", GATE_TYPES, key="f_gate")
        g2.selectbox("المدخل A", [0, 1], key="f_a")
        g3.selectbox("المدخل B (يُتجاهل مع NOT)", [0, 1], key="f_b")
        g4.selectbox("المخرج المقاس", [0, 1], key="f_out")

        st.text_area("ملاحظات المستخدم", key="f_notes", height=90,
                     placeholder="مثال: الدائرة تسخن بسرعة ورائحة احتراق خفيفة...")
        submitted = st.form_submit_button("🔍 شخّص العطل", type="primary", width="stretch")

    if submitted:
        try:
            obs = obs_from_state(st.session_state)
            result = engine.diagnose(obs)
        except ValueError as exc:
            st.error(f"مدخلات غير صالحة: {exc}")
        else:
            with st.spinner("جارٍ التحليل..."):
                explanation = ai_helper.explain(obs, result, use_ai=use_ai, api_key=api_key)
            rid = save_record(obs, result, explanation.text)
            st.session_state["last"] = {
                "res": result.to_dict(),
                "exp": {"text": explanation.text, "source": explanation.source, "note": explanation.note},
                "rid": rid,
            }

    last = st.session_state.get("last")
    if last:
        st.divider()
        render_result(last["res"], last["exp"], last["rid"])
    else:
        st.info("اختر سيناريو من الشريط الجانبي أو أدخل قراءاتك ثم اضغط «شخّص العطل».")

# ---------------------------- 2) سجل الفحوصات ------------------------------
with tab_hist:
    st.subheader("Diagnosis History — كل الفحوصات السابقة")
    rows = db.get_all()
    if not rows:
        st.info("السجل فارغ. أجرِ تشخيصاً أو أضف بيانات تجريبية من تبويب الإحصائيات.")
    else:
        df = pd.DataFrame(rows)
        df["confidence_pct"] = (df["confidence"] * 100).round(1)
        df["rules"] = df["rules_fired"].apply(
            lambda t: ", ".join(r.get("id", "") for r in safe_json(t, []))
        )

        f1, f2, f3 = st.columns([2, 2, 2])
        query = f1.text_input("🔎 بحث (تشخيص، أعراض، شرح...)")
        fault_options = ["الكل"] + sorted(df["diagnosis"].unique().tolist())
        fault_sel = f2.selectbox("تصفية حسب العطل", fault_options)
        min_conf = f3.slider("أدنى نسبة ثقة %", 0, 100, 0)

        view = df
        if query:
            haystack = view[["diagnosis", "symptoms", "ai_explanation"]].fillna("").astype(str)
            mask = haystack.apply(lambda c: c.str.contains(query, case=False, regex=False)).any(axis=1)
            view = view[mask]
        if fault_sel != "الكل":
            view = view[view["diagnosis"] == fault_sel]
        view = view[view["confidence_pct"] >= min_conf]

        st.caption(f"عدد النتائج: {len(view)} من {len(df)}")
        st.dataframe(
            view[["id", "created_at", "voltage", "current", "temperature", "diagnosis", "confidence_pct", "rules"]],
            hide_index=True,
            width="stretch",
            column_config={
                "id": "#",
                "created_at": "التاريخ",
                "voltage": st.column_config.NumberColumn("الجهد (V)", format="%.2f"),
                "current": st.column_config.NumberColumn("التيار (mA)", format="%.1f"),
                "temperature": st.column_config.NumberColumn("الحرارة (°C)", format="%.1f"),
                "diagnosis": "التشخيص",
                "confidence_pct": st.column_config.ProgressColumn("الثقة %", min_value=0, max_value=100, format="%.0f%%"),
                "rules": "القواعد",
            },
        )

        a1, a2 = st.columns([1, 1])
        a1.download_button(
            "⬇️ تصدير CSV",
            data=view.drop(columns=["confidence_pct", "rules"]).to_csv(index=False).encode("utf-8-sig"),
            file_name="diagnoses.csv",
            mime="text/csv",
            width="stretch",
        )
        with a2.popover("🗑️ حذف كل السجل", width="stretch"):
            st.warning("سيتم حذف كل الفحوصات نهائياً.")
            if st.button("تأكيد الحذف", type="primary"):
                st.success(f"تم حذف {db.delete_all()} سجل.")
                st.session_state.pop("last", None)
                st.rerun()

        if not view.empty:
            st.markdown("##### تفاصيل فحص محدد")
            chosen = st.selectbox("رقم الفحص", view["id"].tolist())
            rec = db.get_by_id(int(chosen))
            if rec:
                st.markdown(f"**التشخيص:** {rec['diagnosis']} — **الثقة:** {rec['confidence'] * 100:.0f}% — **التاريخ:** {rec['created_at']}")
                st.json(safe_json(rec["symptoms"], {}), expanded=False)
                st.markdown(rec["ai_explanation"] or "—")

# ---------------------------- 3) لوحة الإحصائيات ---------------------------
with tab_stats:
    st.subheader("Analytics Dashboard")
    stats = db.get_stats()
    if stats["total"] == 0:
        st.info("لا توجد بيانات بعد.")
        if st.button("➕ إضافة بيانات تجريبية للعرض"):
            seed_demo_data()
            st.rerun()
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("إجمالي الفحوصات", stats["total"])
        m2.metric("متوسط نسبة الثقة", f"{stats['avg_confidence'] * 100:.0f}%")
        m3.metric("أكثر تشخيص تكراراً", stats["by_fault"][0]["diagnosis"].split("(")[-1].rstrip(")"))

        fdf = pd.DataFrame(stats["by_fault"])
        fdf["avg_confidence"] = (fdf["avg_confidence"] * 100).round(1)
        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("##### أكثر الأعطال تكراراً")
            st.bar_chart(fdf.set_index("diagnosis")["count"])
        with ch2:
            st.markdown("##### متوسط الثقة لكل عطل (%)")
            st.bar_chart(fdf.set_index("diagnosis")["avg_confidence"])

        if len(stats["per_day"]) >= 2:
            st.markdown("##### عدد الفحوصات يومياً")
            st.line_chart(pd.DataFrame(stats["per_day"]).set_index("day")["count"])

        if st.button("➕ إضافة بيانات تجريبية للعرض"):
            seed_demo_data()
            st.rerun()

# ---------------------------- 4) عن النظام ---------------------------------
with tab_about:
    st.subheader("Architecture / Rules — كيف يعمل النظام؟")

    st.markdown("#### 1) مخطط التدفق (System Flow)")
    st.graphviz_chart(
        """
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#111a2e", fontcolor="white", color="#38bdf8", fontname="Helvetica"];
  edge [color="#94a3b8"];
  User  [label="User Input\\n(V, I, Temp, LED, Gate)"];
  UI    [label="Streamlit UI\\napp.py"];
  Eng   [label="Inference Engine\\nengine.py\\n(KB + IF-THEN Rules)"];
  AI    [label="AI Helper\\nai_helper.py\\nGemini / Offline"];
  DB    [label="SQLite\\ndb.py"];
  User -> UI -> Eng;
  Eng -> AI [label=" diagnosis"];
  Eng -> DB [label=" save"];
  AI -> DB;
  DB -> UI [label=" history / stats"];
}
"""
    )

    st.markdown("#### 2) حساب نسبة الثقة (Confidence Scoring)")
    st.markdown("كل قاعدة تتحقق تضيف دليلاً بوزن `w`، وتُدمج أدلة العطل الواحد بصيغة Noisy-OR:")
    st.latex(r"C = 1 - \prod_{i}(1 - w_i)")
    st.markdown(
        f"- ثقة ≥ **{int(engine.CONFIRM_THRESHOLD * 100)}%** ⇒ عطل مؤكد.\n"
        f"- بين **{int(engine.SUSPECT_THRESHOLD * 100)}%** و**{int(engine.CONFIRM_THRESHOLD * 100)}%** ⇒ عطل مشتبه.\n"
        f"- أقل من ذلك ⇒ لا يوجد عطل واضح.\n"
        f"- سقف الثقة **{int(engine.MAX_CONFIDENCE * 100)}%** لأن اليقين المطلق غير واقعي."
    )

    st.markdown("#### 3) قاعدة المعرفة (Knowledge Base)")
    for fid, info in engine.KNOWLEDGE_BASE.items():
        with st.expander(f"{info['name_ar']} — {info['name_en']}  |  الخطورة: {info['severity']}"):
            st.markdown("**الأسباب المحتملة:**")
            for c in info["causes"]:
                st.markdown(f"- {c}")
            st.markdown("**خطوات الإصلاح:**")
            for i, s in enumerate(info["repair_steps"], 1):
                st.markdown(f"{i}. {s}")

    st.markdown("#### 4) قواعد الاستدلال (IF-THEN Rules)")
    st.caption(f"عدد القواعد: {len(engine.RULES)} — الشرط IF يُقيَّم على القراءات، والنتيجة THEN ترفع ثقة العطل بمقدار الوزن.")
    st.dataframe(pd.DataFrame(engine.rules_as_table()), hide_index=True, width="stretch")

    st.markdown("#### 5) الوضع الهجين وآلية الأمان (Fallback)")
    st.markdown(
        "- **التشخيص دائماً من محرك القواعد** (قابل للتفسير ويعمل بدون إنترنت).\n"
        "- **Gemini للشرح فقط**، وإن غاب المفتاح أو فشل الاتصال يتحول النظام تلقائياً إلى شرح Offline.\n"
        "- لا يوجد أي مفتاح داخل الكود؛ يُقرأ من متغير البيئة `GEMINI_API_KEY`."
    )
    st.warning("⚠️ نظام تعليمي: لا يغني عن الفحص الفعلي بالأجهزة، وراعِ احتياطات السلامة عند التعامل مع الكهرباء.")
