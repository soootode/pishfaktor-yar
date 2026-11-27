import html
import io
import json
import os
import re
from datetime import date

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

load_dotenv()

st.set_page_config(page_title="پیش‌فاکتوریار هوشمند", page_icon="🧾", layout="wide")

DEFAULT_MODEL = "openai/gpt-oss-120b"
COL_NAME, COL_UNIT, COL_QTY, COL_PRICE = "کالا", "واحد", "تعداد", "قیمت واحد (تومان)"

DEFAULT_CATALOG = pd.DataFrame(
    {
        "id": [1, 2, 3, 4, 5],
        "name": [
            "پیچ‌گوشتی چهارسو سایز ۶",
            "دریل شارژی ۱۸ ولت بوش",
            "انبردست عایق‌دار ۸ اینچ",
            "متر لیزری ۴۰ متری",
            "جعبه پیچ و مهره ۱۰۰ تایی",
        ],
        "unit": ["عدد", "دستگاه", "عدد", "عدد", "جعبه"],
        "price": [45000, 4850000, 320000, 2100000, 185000],
    }
)

SAMPLE_MESSAGE = (
    "سلام وقت بخیر. ۴۰ تا پیچ‌گوشتی چهارسو، ۲ تا دریل شارژی بوش، "
    "۱۰ تا انبردست عایق دار و ۳ جعبه پیچ مهره ۱۰۰تایی میخوام. "
    "یه متر لیزری هم قیمتش رو بدید. راستی کمپرسور هوا هم دارید؟"
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;600;700&display=swap');
html, body, .stApp, .stApp *:not(code):not(pre):not([data-testid="stIconMaterial"]):not(.material-symbols-rounded) {
    font-family: 'Vazirmatn', sans-serif;
}
span[data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons {
    font-family: 'Material Symbols Rounded' !important;
}
div[data-testid="stButton"] button { width: 100%; border-radius: 8px; font-weight: 700; }
header[data-testid="stHeader"] { direction: ltr; flex-direction: row-reverse; }
[data-testid="stToolbar"], [data-testid="stAppToolbar"] { right: auto !important; left: 0.75rem !important; }
section[data-testid="stFileUploaderDropzone"] { height: 5rem !important; min-height: 5rem !important; padding-top: 0 !important; padding-bottom: 0 !important; align-items: center !important; box-sizing: border-box; }
div[data-testid="stExpander"] div[data-testid="stDownloadButton"] button { height: 5rem !important; min-height: 5rem !important; width: 100%; box-sizing: border-box; }
.stApp, section[data-testid="stSidebar"] { direction: rtl; text-align: right; }
div[data-testid="stDataFrame"], div[data-testid="stDataEditor"] { direction: ltr; }
div[data-testid="stMetric"] { text-align: right; }
textarea, input { direction: rtl; text-align: right; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------- ابزارهای کمکی ----------
def get_secret(name: str, default: str = "") -> str:
    val = os.getenv(name)
    if val:
        return val
    try:
        return str(st.secrets[name])
    except Exception:
        return default


def fa_to_en_digits(s: str) -> str:
    return str(s).translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))


def to_jalali(gy: int, gm: int, gd: int):
    g_d_m = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    gy2 = gy + 1 if gm > 2 else gy
    days = 355666 + 365 * gy + (gy2 + 3) // 4 - (gy2 + 99) // 100 + (gy2 + 399) // 400 + gd + g_d_m[gm - 1]
    jy = -1595 + 33 * (days // 12053)
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    if days < 186:
        jm, jd = 1 + days // 31, 1 + days % 31
    else:
        jm, jd = 7 + (days - 186) // 30, 1 + (days - 186) % 30
    return jy, jm, jd


def today_jalali() -> str:
    t = date.today()
    return "%04d/%02d/%02d" % to_jalali(t.year, t.month, t.day)


def fmt(n) -> str:
    try:
        return f"{int(round(float(n))):,}"
    except (TypeError, ValueError):
        return "0"


def load_catalog(uploaded) -> pd.DataFrame:
    if uploaded is None:
        return DEFAULT_CATALOG.copy()
    if uploaded.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded, encoding="utf-8-sig")
    else:
        df = pd.read_excel(uploaded)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = {"name", "unit", "price"} - set(df.columns)
    if missing:
        raise ValueError(f"ستون‌های لازم یافت نشد: {', '.join(sorted(missing))}")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["name", "price"]).reset_index(drop=True)
    df["unit"] = df["unit"].fillna("عدد").astype(str)
    df["name"] = df["name"].astype(str)
    if "id" in df.columns:
        ids = pd.to_numeric(df["id"], errors="coerce")
        if ids.notna().all() and ids.is_unique:
            df["id"] = ids.astype(int)
        else:
            df["id"] = range(1, len(df) + 1)
    else:
        df["id"] = range(1, len(df) + 1)
    if df.empty:
        raise ValueError("فایل هیچ ردیف معتبری ندارد.")
    return df[["id", "name", "unit", "price"]]


def parse_llm_json(text: str):
    text = re.sub(r"```(?:json)?", "", text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def extract_items(message: str, catalog: pd.DataFrame):
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("کلید GROQ_API_KEY تنظیم نشده است.")
    llm = ChatGroq(
        model=get_secret("GROQ_MODEL", DEFAULT_MODEL),
        api_key=api_key,
        temperature=0,
        timeout=60,
        max_retries=1,
    )
    cat_text = "\n".join(f"{r.id} | {r.name} | {r.unit} | {r.price:g}" for r in catalog.itertuples())
    system = (
        "تو یک ابزار استخراج اطلاعات هستی. کاتالوگ فروشگاه با قالب «id | name | unit | price» داده می‌شود. "
        "از پیام مشتری، کالاهای درخواستی را با نزدیک‌ترین کالای کاتالوگ تطبیق بده و تعداد را استخراج کن. "
        "هیچ محاسبه‌ای انجام نده و قیمت ننویس. اعداد فارسی را به عدد انگلیسی تبدیل کن. "
        "اگر تعداد ذکر نشده بود qty برابر 1 بگذار. کالایی که در کاتالوگ نیست را در unmatched (به صورت متن فارسی) بنویس. "
        "خروجی فقط JSON خالص و بدون هیچ توضیح یا بک‌تیک با این قالب باشد: "
        '{"items": [{"id": 1, "qty": 40}], "unmatched": ["کالای ناموجود"]}'
    )
    user = f"کاتالوگ:\n{cat_text}\n\nپیام مشتری:\n{message}"
    resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    content = resp.content if isinstance(resp.content, str) else str(resp.content)
    return parse_llm_json(content)


def build_table(data: dict, catalog: pd.DataFrame):
    by_id = catalog.set_index("id")
    qty_by_id: dict = {}
    for it in data.get("items", []) or []:
        try:
            pid = int(fa_to_en_digits(it.get("id")))
            qty = float(fa_to_en_digits(it.get("qty", 1)))
        except (TypeError, ValueError, AttributeError):
            continue
        if pid in by_id.index and qty > 0:
            qty_by_id[pid] = qty_by_id.get(pid, 0) + qty
    rows = [
        {
            COL_NAME: by_id.loc[pid, "name"],
            COL_UNIT: by_id.loc[pid, "unit"],
            COL_QTY: q,
            COL_PRICE: float(by_id.loc[pid, "price"]),
        }
        for pid, q in qty_by_id.items()
    ]
    df = pd.DataFrame(rows, columns=[COL_NAME, COL_UNIT, COL_QTY, COL_PRICE])
    unmatched = [str(u) for u in (data.get("unmatched") or []) if str(u).strip()]
    return df, unmatched


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d[COL_NAME] = d[COL_NAME].fillna("").astype(str)
    d[COL_UNIT] = d[COL_UNIT].fillna("").astype(str)
    d[COL_QTY] = pd.to_numeric(d[COL_QTY], errors="coerce").fillna(0)
    d[COL_PRICE] = pd.to_numeric(d[COL_PRICE], errors="coerce").fillna(0)
    d = d[(d[COL_NAME].str.strip() != "") | (d[COL_QTY] > 0)].reset_index(drop=True)
    d["جمع"] = d[COL_QTY] * d[COL_PRICE]
    return d


def build_invoice_html(df: pd.DataFrame, shop: str, customer: str, inv_date: str, total: float) -> str:
    e = lambda x: html.escape(str(x))
    rows = "".join(
        f"<tr><td>{i}</td><td class='r'>{e(r[COL_NAME])}</td><td>{e(r[COL_UNIT])}</td>"
        f"<td>{e(fmt(r[COL_QTY]))}</td><td>{e(fmt(r[COL_PRICE]))}</td><td>{e(fmt(r['جمع']))}</td></tr>"
        for i, (_, r) in enumerate(df.iterrows(), 1)
    )
    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl"><head><meta charset="utf-8"><title>پیش‌فاکتور</title>
<link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;700&display=swap" rel="stylesheet">
<style>
body{{font-family:'Vazirmatn',Tahoma,sans-serif;margin:32px;color:#222;background:#fff}}
.box{{max-width:820px;margin:auto;border:1px solid #ccc;padding:28px;border-radius:8px}}
h1{{text-align:center;margin:0 0 4px}} .meta{{display:flex;justify-content:space-between;margin:18px 0}}
table{{width:100%;border-collapse:collapse}} th,td{{border:1px solid #bbb;padding:8px;text-align:center}}
th{{background:#f0f0f0}} td.r{{text-align:right}}
.total{{margin-top:16px;text-align:left;font-size:1.2em;font-weight:700}}
@media print{{body{{margin:0}}.box{{border:none}}.no-print{{display:none}}}}
</style></head><body><div class="box">
<div class="no-print" style="text-align:center;margin-bottom:12px"><button onclick="window.print()" style="font-family:inherit;padding:6px 16px;cursor:pointer">🖨️ چاپ / ذخیره PDF</button></div>
<h1>پیش‌فاکتور</h1><div style="text-align:center">{e(shop)}</div>
<div class="meta"><div>مشتری: {e(customer)}</div><div>تاریخ: {e(inv_date)}</div></div>
<table><thead><tr><th>ردیف</th><th>شرح کالا</th><th>واحد</th><th>تعداد</th><th>قیمت واحد (تومان)</th><th>جمع (تومان)</th></tr></thead>
<tbody>{rows}</tbody></table>
<div class="total">مبلغ قابل پرداخت: {e(fmt(total))} تومان</div>
</div></body></html>"""


def build_invoice_xlsx(df: pd.DataFrame, shop: str, customer: str, inv_date: str, total: float) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font

    def put(ws, ref, value):
        c = ws[ref]
        c.value = value
        if isinstance(value, str) and value[:1] in "=+-@":
            c.data_type = "s"  # جلوگیری از اجرای فرمول
        return c

    wb = Workbook()
    ws = wb.active
    ws.title = "پیش‌فاکتور"
    ws.sheet_view.rightToLeft = True
    put(ws, "A1", f"پیش‌فاکتور - {shop}").font = Font(bold=True, size=14)
    put(ws, "A2", f"مشتری: {customer}")
    put(ws, "A3", f"تاریخ: {inv_date}")
    heads = ["ردیف", "شرح کالا", "واحد", "تعداد", "قیمت واحد (تومان)", "جمع (تومان)"]
    for j, h in enumerate(heads, 1):
        c = ws.cell(row=5, column=j, value=h)
        c.font = Font(bold=True)
        c.alignment = Alignment(horizontal="center")
    r = 6
    for i, (_, row) in enumerate(df.iterrows(), 1):
        vals = [i, row[COL_NAME], row[COL_UNIT], float(row[COL_QTY]), float(row[COL_PRICE]), float(row["جمع"])]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=r, column=j, value=v)
            if isinstance(v, str) and v[:1] in "=+-@":
                c.data_type = "s"
            if j >= 4:
                c.number_format = "#,##0"
        r += 1
    ws.cell(row=r + 1, column=5, value="مبلغ قابل پرداخت").font = Font(bold=True)
    t = ws.cell(row=r + 1, column=6, value=float(total))
    t.font = Font(bold=True)
    t.number_format = "#,##0"
    for col, w in zip("ABCDEF", [8, 38, 10, 10, 20, 20]):
        ws.column_dimensions[col].width = w
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---------- صفحه اصلی ----------
st.markdown(
    "<h1 style='text-align:right; direction:rtl; font-size:1.9rem; line-height:1.5; padding:0; margin:0;'>🧾 پیش‌فاکتوریار هوشمند</h1>"
    "<p style='text-align:right; direction:rtl; color:#a1a1aa; font-size:0.9rem; margin:4px 0 16px;'>"
    "پیام مشتری را وارد کنید؛ پیش‌فاکتور دقیق بر اساس لیست قیمت شما ساخته می‌شود.</p>",
    unsafe_allow_html=True,
)

with st.expander("📦 لیست قیمت (آپلود فایل یا کاتالوگ پیش‌فرض)"):
    up_col, info_col = st.columns([3, 1], vertical_alignment="bottom")
    uploaded = up_col.file_uploader("آپلود فایل Excel یا CSV", type=["xlsx", "csv"])
    info_col.download_button(
        "دانلود فایل نمونه لیست قیمت (CSV)",
        DEFAULT_CATALOG.to_csv(index=False).encode("utf-8-sig"),
        "price_list_sample.csv",
        "text/csv",
        use_container_width=True,
    )
    st.caption("ستون‌های لازم: name, unit, price (و id اختیاری)")
    try:
        catalog = load_catalog(uploaded)
    except Exception as exc:
        st.error(f"خطا در خواندن فایل: {exc}")
        catalog = DEFAULT_CATALOG.copy()
    st.caption(f"تعداد کالاها: {len(catalog)}")
    st.dataframe(catalog, hide_index=True, use_container_width=True)

c1, c2, c3 = st.columns(3)
shop_name = c1.text_input("نام فروشگاه", "فروشگاه ابزار نمونه")
customer_name = c2.text_input("نام مشتری", "آقای احمدی")
inv_date = c3.text_input("تاریخ", today_jalali())

message = st.text_area("پیام مشتری", SAMPLE_MESSAGE, height=140)

if "table" not in st.session_state:
    st.session_state.table = None
    st.session_state.unmatched = []
    st.session_state.editor_ver = 0

if st.button("استخراج پیش‌فاکتور", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("لطفاً پیام مشتری را وارد کنید.")
    else:
        try:
            with st.spinner("در حال تحلیل پیام..."):
                data = extract_items(message, catalog)
            if data is None:
                st.error("پاسخ مدل قابل خواندن نبود. دوباره تلاش کنید.")
            else:
                df, unmatched = build_table(data, catalog)
                st.session_state.table = df
                st.session_state.unmatched = unmatched
                st.session_state.editor_ver += 1
        except RuntimeError as exc:
            st.error(str(exc))
        except Exception as exc:
            msg = str(exc).lower()
            if "429" in msg or "rate" in msg:
                st.error("سقف تعداد درخواست‌ها پر شده است. چند لحظه بعد دوباره تلاش کنید.")
            else:
                st.error("ارتباط با سرویس هوش مصنوعی برقرار نشد. اتصال اینترنت و کلید API را بررسی کنید.")

if st.session_state.table is not None:
    if st.session_state.unmatched:
        st.warning("کالاهای یافت‌نشده در لیست قیمت: " + "، ".join(st.session_state.unmatched))
    if st.session_state.table.empty:
        st.info("هیچ کالای منطبقی پیدا نشد؛ می‌توانید ردیف‌ها را دستی اضافه کنید.")

    st.markdown("<h3 style='text-align:right; direction:rtl; font-size:1.3rem;'>✏️ بررسی و ویرایش</h3>", unsafe_allow_html=True)
    edited_df = st.data_editor(
        st.session_state.table,
        num_rows="dynamic",
        use_container_width=True,
        column_order=[COL_PRICE, COL_QTY, COL_UNIT, COL_NAME],
        key=f"editor_{st.session_state.editor_ver}",
        column_config={
            COL_NAME: st.column_config.TextColumn(COL_NAME),
            COL_UNIT: st.column_config.TextColumn(COL_UNIT),
            COL_QTY: st.column_config.NumberColumn(COL_QTY, min_value=0, step=1),
            COL_PRICE: st.column_config.NumberColumn(COL_PRICE, min_value=0, step=1000),
        },
    )
    final_df = clean_df(edited_df)
    total = float(final_df["جمع"].sum())
    invoice = build_invoice_html(final_df, shop_name, customer_name, inv_date, total)
    xlsx_bytes = build_invoice_xlsx(final_df, shop_name, customer_name, inv_date, total)

    with st.expander("پیش‌نمایش پیش‌فاکتور"):
        components.html(invoice, height=600, scrolling=True)

    btn_col, total_col = st.columns([2, 1], vertical_alignment="center")
    with btn_col:
        d1, d2 = st.columns(2)
        d1.download_button(
            "⬇️ دانلود HTML (پرینت/PDF)",
            invoice.encode("utf-8"),
            "proforma.html",
            "text/html",
            disabled=final_df.empty,
            use_container_width=True,
        )
        d2.download_button(
            "📊 دانلود Excel",
            xlsx_bytes,
            "proforma.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            disabled=final_df.empty,
            use_container_width=True,
        )
    total_col.metric("جمع کل پیش‌فاکتور (تومان)", fmt(total))
