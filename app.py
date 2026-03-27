import json
import sqlite3
from datetime import date, datetime

import pandas as pd
import streamlit as st
from openai import OpenAI

DB_PATH = "logistics_journal.db"


# =========================
# DB初期化
# =========================
def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS accounts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        account_name TEXT NOT NULL UNIQUE
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS journal_entries (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        entry_date TEXT NOT NULL,
        description TEXT,
        ai_suggestion TEXT,
        created_at TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS journal_lines (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        entry_id INTEGER NOT NULL,
        side TEXT NOT NULL CHECK(side IN ('debit', 'credit')),
        account_name TEXT NOT NULL,
        sub_account TEXT,
        department TEXT,
        amount REAL NOT NULL,
        note TEXT,
        FOREIGN KEY(entry_id) REFERENCES journal_entries(id)
    )
    """)

    conn.commit()

    default_accounts = [
        "現金", "普通預金", "売掛金", "買掛金", "未払金", "仮払金", "仮受金",
        "売上高", "荷造運賃", "外注費", "消耗品費", "雑費", "立替金",
        "車両費", "通信費", "旅費交通費", "支払手数料", "租税公課"
    ]

    for account in default_accounts:
        cur.execute(
            "INSERT OR IGNORE INTO accounts (account_name) VALUES (?)",
            (account,)
        )

    conn.commit()
    conn.close()


def get_accounts():
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT account_name FROM accounts ORDER BY account_name",
        conn
    )
    conn.close()
    return df["account_name"].tolist()


# =========================
# ルールベースAI（フォールバック用）
# =========================
def suggest_journal_rule_based(description: str):
    text = (description or "").strip()

    if not text:
        return {
            "message": "摘要を入れるとAI候補を出します。",
            "debit": [],
            "credit": []
        }

    rules = [
        {
            "keywords": ["送料", "運賃", "配送費", "宅配"],
            "message": "荷造運賃の可能性があります。",
            "debit": [{"account_name": "荷造運賃", "amount": 0, "sub_account": "", "department": "物流部", "note": ""}],
            "credit": [{"account_name": "普通預金", "amount": 0, "sub_account": "", "department": "", "note": ""}]
        },
        {
            "keywords": ["梱包材", "段ボール", "ガムテープ", "備品"],
            "message": "消耗品費の可能性があります。",
            "debit": [{"account_name": "消耗品費", "amount": 0, "sub_account": "", "department": "物流部", "note": ""}],
            "credit": [{"account_name": "普通預金", "amount": 0, "sub_account": "", "department": "", "note": ""}]
        },
        {
            "keywords": ["外注", "委託", "派遣"],
            "message": "外注費の可能性があります。",
            "debit": [{"account_name": "外注費", "amount": 0, "sub_account": "", "department": "物流部", "note": ""}],
            "credit": [{"account_name": "未払金", "amount": 0, "sub_account": "", "department": "", "note": ""}]
        },
        {
            "keywords": ["売上", "請求", "配送売上"],
            "message": "売上計上の可能性があります。",
            "debit": [{"account_name": "売掛金", "amount": 0, "sub_account": "", "department": "営業部", "note": ""}],
            "credit": [{"account_name": "売上高", "amount": 0, "sub_account": "", "department": "", "note": ""}]
        }
    ]

    for rule in rules:
        if any(keyword in text for keyword in rule["keywords"]):
            return rule

    return {
        "message": "該当ルールがないため、手入力してください。",
        "debit": [],
        "credit": []
    }


# =========================
# SecretsからAPI設定を取得
# =========================
def get_openai_client():
    api_key = st.secrets.get("OPENAI_API_KEY", "")
    if not api_key:
        return None
    return OpenAI(api_key=api_key)


def get_openai_model():
    return st.secrets.get("OPENAI_MODEL", "gpt-4o-mini")


# =========================
# OpenAI提案
# =========================
def suggest_journal_with_openai(description: str, accounts: list[str]):
    text = (description or "").strip()

    if not text:
        return {
            "message": "摘要を入れるとAI候補を出します。",
            "debit": [],
            "credit": []
        }

    client = get_openai_client()
    if client is None:
        return suggest_journal_rule_based(description)

    model = get_openai_model()

    prompt = f"""
あなたは日本の物流企業向けの経理アシスタントです。
初心者にも分かるように、摘要から仕訳候補を提案してください。

利用可能な勘定科目:
{", ".join(accounts)}

制約:
- JSONのみ返してください
- 借方は debit、貸方は credit
- 金額が摘要に含まれない場合 amount は 0
- 不明な部分は空文字
- 多対多に対応可能な配列形式にする
- 存在しない勘定科目は使わず、上記候補からなるべく選ぶ
- message には初心者向けの簡単な説明を書く

返却形式:
{{
  "message": "説明",
  "debit": [
    {{
      "account_name": "科目名",
      "amount": 0,
      "sub_account": "",
      "department": "",
      "note": ""
    }}
  ],
  "credit": [
    {{
      "account_name": "科目名",
      "amount": 0,
      "sub_account": "",
      "department": "",
      "note": ""
    }}
  ]
}}

摘要:
{text}
"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "あなたは経理初心者向けの仕訳補助AIです。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0
        )

        content = response.choices[0].message.content.strip()

        # ```json ... ``` 対策
        if content.startswith("```"):
            content = content.replace("```json", "").replace("```", "").strip()

        data = json.loads(content)

        if "message" not in data:
            data["message"] = "AIが候補を提案しました。"
        if "debit" not in data:
            data["debit"] = []
        if "credit" not in data:
            data["credit"] = []

        return data

    except Exception as e:
        return {
            "message": f"OpenAI提案に失敗したため、簡易候補に切り替えました。詳細: {e}",
            **suggest_journal_rule_based(description)
        }


# =========================
# 保存処理
# =========================
def validate_lines(lines, side_name):
    cleaned = []
    errors = []

    for i, row in enumerate(lines, start=1):
        account_name = str(row.get("account_name", "")).strip()
        sub_account = str(row.get("sub_account", "")).strip()
        department = str(row.get("department", "")).strip()
        note = str(row.get("note", "")).strip()

        amount_raw = row.get("amount", 0)

        try:
            amount = float(amount_raw) if amount_raw not in [None, ""] else 0
        except ValueError:
            errors.append(f"{side_name}{i}行目の金額が数値ではありません。")
            continue

        if not account_name and amount == 0:
            continue

        if not account_name:
            errors.append(f"{side_name}{i}行目の科目が未入力です。")
            continue

        if amount <= 0:
            errors.append(f"{side_name}{i}行目の金額は0より大きくしてください。")
            continue

        cleaned.append({
            "account_name": account_name,
            "sub_account": sub_account,
            "department": department,
            "amount": amount,
            "note": note
        })

    return cleaned, errors


def save_journal(entry_date, description, ai_suggestion, debit_lines, credit_lines):
    debit_clean, debit_errors = validate_lines(debit_lines, "借方")
    credit_clean, credit_errors = validate_lines(credit_lines, "貸方")
    errors = debit_errors + credit_errors

    if not debit_clean:
        errors.append("借方明細が1行以上必要です。")
    if not credit_clean:
        errors.append("貸方明細が1行以上必要です。")

    debit_total = sum(row["amount"] for row in debit_clean)
    credit_total = sum(row["amount"] for row in credit_clean)

    if debit_total != credit_total:
        errors.append(f"貸借不一致です。借方合計: {debit_total:,.0f} / 貸方合計: {credit_total:,.0f}")

    if errors:
        return False, errors

    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO journal_entries (entry_date, description, ai_suggestion, created_at)
        VALUES (?, ?, ?, ?)
    """, (
        str(entry_date),
        description,
        ai_suggestion,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    entry_id = cur.lastrowid

    for row in debit_clean:
        cur.execute("""
            INSERT INTO journal_lines
            (entry_id, side, account_name, sub_account, department, amount, note)
            VALUES (?, 'debit', ?, ?, ?, ?, ?)
        """, (
            entry_id,
            row["account_name"],
            row["sub_account"],
            row["department"],
            row["amount"],
            row["note"]
        ))

    for row in credit_clean:
        cur.execute("""
            INSERT INTO journal_lines
            (entry_id, side, account_name, sub_account, department, amount, note)
            VALUES (?, 'credit', ?, ?, ?, ?, ?)
        """, (
            entry_id,
            row["account_name"],
            row["sub_account"],
            row["department"],
            row["amount"],
            row["note"]
        ))

    conn.commit()
    conn.close()
    return True, ["保存しました。"]


# =========================
# 表示用
# =========================
def get_journal_list():
    conn = get_connection()
    df = pd.read_sql_query("""
        SELECT
            e.id,
            e.entry_date,
            e.description,
            SUM(CASE WHEN l.side = 'debit' THEN l.amount ELSE 0 END) AS debit_total,
            SUM(CASE WHEN l.side = 'credit' THEN l.amount ELSE 0 END) AS credit_total
        FROM journal_entries e
        LEFT JOIN journal_lines l ON e.id = l.entry_id
        GROUP BY e.id, e.entry_date, e.description
        ORDER BY e.entry_date DESC, e.id DESC
    """, conn)
    conn.close()
    return df


def get_journal_detail(entry_id):
    conn = get_connection()
    header = pd.read_sql_query(
        "SELECT * FROM journal_entries WHERE id = ?",
        conn,
        params=(entry_id,)
    )
    lines = pd.read_sql_query(
        "SELECT * FROM journal_lines WHERE entry_id = ? ORDER BY side, id",
        conn,
        params=(entry_id,)
    )
    conn.close()
    return header, lines


def build_preview_table(debit_df, credit_df):
    max_len = max(len(debit_df), len(credit_df), 1)

    debit_rows = debit_df.to_dict("records") if len(debit_df) > 0 else []
    credit_rows = credit_df.to_dict("records") if len(credit_df) > 0 else []

    rows = []
    for i in range(max_len):
        d = debit_rows[i] if i < len(debit_rows) else {}
        c = credit_rows[i] if i < len(credit_rows) else {}

        rows.append({
            "借方科目": d.get("account_name", ""),
            "借方補助": d.get("sub_account", ""),
            "借方部門": d.get("department", ""),
            "借方金額": d.get("amount", ""),
            "貸方科目": c.get("account_name", ""),
            "貸方補助": c.get("sub_account", ""),
            "貸方部門": c.get("department", ""),
            "貸方金額": c.get("amount", "")
        })

    return pd.DataFrame(rows)


# =========================
# UI
# =========================
st.set_page_config(page_title="AI搭載物流企業用仕訳アプリ", layout="wide")
init_db()

st.title("AI搭載 物流企業用 仕訳アプリ")
st.caption("初心者向け / 貸借左右表示 / 多対多対応")

menu = st.sidebar.radio("メニュー", ["仕訳入力", "仕訳一覧", "科目マスタ確認"])

accounts = get_accounts()

if menu == "仕訳入力":
    st.subheader("仕訳入力")

    with st.expander("API接続状態", expanded=False):
        has_api = bool(st.secrets.get("OPENAI_API_KEY", ""))
        st.write("OPENAI_API_KEY 登録済み:", "はい" if has_api else "いいえ")
        st.write("使用モデル:", st.secrets.get("OPENAI_MODEL", "gpt-4o-mini"))

    col1, col2 = st.columns([1, 2])

    with col1:
        entry_date = st.date_input("日付", value=date.today())
    with col2:
        description = st.text_input("摘要", placeholder="例：梱包材購入、配送売上計上、外注費計上 など")

    if "ai_message" not in st.session_state:
        st.session_state.ai_message = ""
    if "debit_data" not in st.session_state:
        st.session_state.debit_data = pd.DataFrame([
            {"account_name": "", "sub_account": "", "department": "", "amount": 0, "note": ""}
        ])
    if "credit_data" not in st.session_state:
        st.session_state.credit_data = pd.DataFrame([
            {"account_name": "", "sub_account": "", "department": "", "amount": 0, "note": ""}
        ])

    if st.button("AI候補を提案"):
        result = suggest_journal_with_openai(description, accounts)
        st.session_state.ai_message = result["message"]

        if result["debit"]:
            st.session_state.debit_data = pd.DataFrame(result["debit"])
        if result["credit"]:
            st.session_state.credit_data = pd.DataFrame(result["credit"])

    if st.session_state.ai_message:
        st.info(f"AI提案: {st.session_state.ai_message}")

    st.markdown("### 借方")
    debit_df = st.data_editor(
        st.session_state.debit_data,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "account_name": st.column_config.SelectboxColumn("科目", options=accounts, required=False),
            "sub_account": st.column_config.TextColumn("補助科目"),
            "department": st.column_config.TextColumn("部門"),
            "amount": st.column_config.NumberColumn("金額", min_value=0, step=1),
            "note": st.column_config.TextColumn("メモ")
        },
        key="debit_editor"
    )

    st.markdown("### 貸方")
    credit_df = st.data_editor(
        st.session_state.credit_data,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "account_name": st.column_config.SelectboxColumn("科目", options=accounts, required=False),
            "sub_account": st.column_config.TextColumn("補助科目"),
            "department": st.column_config.TextColumn("部門"),
            "amount": st.column_config.NumberColumn("金額", min_value=0, step=1),
            "note": st.column_config.TextColumn("メモ")
        },
        key="credit_editor"
    )

    debit_total = pd.to_numeric(debit_df["amount"], errors="coerce").fillna(0).sum() if "amount" in debit_df.columns else 0
    credit_total = pd.to_numeric(credit_df["amount"], errors="coerce").fillna(0).sum() if "amount" in credit_df.columns else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("借方合計", f"{debit_total:,.0f}")
    c2.metric("貸方合計", f"{credit_total:,.0f}")
    c3.metric("差額", f"{(debit_total - credit_total):,.0f}")

    st.markdown("### 仕訳プレビュー（左右表示）")
    preview_df = build_preview_table(debit_df, credit_df)
    st.dataframe(preview_df, use_container_width=True)

    if debit_total == credit_total and debit_total > 0:
        st.success("貸借一致しています。")
    else:
        st.warning("貸借が一致していません。")

    if st.button("保存", type="primary"):
        success, messages = save_journal(
            entry_date=entry_date,
            description=description,
            ai_suggestion=st.session_state.ai_message,
            debit_lines=debit_df.to_dict("records"),
            credit_lines=credit_df.to_dict("records")
        )

        if success:
            st.success(messages[0])
            st.session_state.debit_data = pd.DataFrame([
                {"account_name": "", "sub_account": "", "department": "", "amount": 0, "note": ""}
            ])
            st.session_state.credit_data = pd.DataFrame([
                {"account_name": "", "sub_account": "", "department": "", "amount": 0, "note": ""}
            ])
            st.session_state.ai_message = ""
        else:
            for msg in messages:
                st.error(msg)

elif menu == "仕訳一覧":
    st.subheader("仕訳一覧")
    journal_df = get_journal_list()

    if journal_df.empty:
        st.info("まだ仕訳が登録されていません。")
    else:
        st.dataframe(journal_df, use_container_width=True)

        entry_id = st.number_input("詳細を見たい仕訳ID", min_value=1, step=1)

        if st.button("詳細表示"):
            header_df, lines_df = get_journal_detail(entry_id)

            if header_df.empty:
                st.error("該当する仕訳がありません。")
            else:
                st.markdown("### ヘッダ")
                st.dataframe(header_df, use_container_width=True)

                st.markdown("### 明細")
                st.dataframe(lines_df, use_container_width=True)

                debit_df = lines_df[lines_df["side"] == "debit"][["account_name", "sub_account", "department", "amount"]]
                credit_df = lines_df[lines_df["side"] == "credit"][["account_name", "sub_account", "department", "amount"]]

                st.markdown("### 左右表示")
                preview_df = build_preview_table(debit_df, credit_df)
                st.dataframe(preview_df, use_container_width=True)

elif menu == "科目マスタ確認":
    st.subheader("科目マスタ確認")
    st.write(pd.DataFrame({"科目": accounts}))