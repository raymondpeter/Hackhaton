# app.py
import os, json, random, string, tempfile
import numpy as np
import pandas as pd
import streamlit as st
from pyvis.network import Network

# AGraph (native Streamlit renderer)
from streamlit_agraph import agraph, TripleStore, Config as AConfig, Node as ANode, Edge as AEdge

# ---------------- Page setup ----------------
st.set_page_config(page_title="Graph Builder", layout="wide")
st.title("🕸️ Graph Builder — Multi-Table • Composite Joins • Levels • Mock Snowflake")

# ---------------- Session state ----------------
if "tables" not in st.session_state:
    st.session_state.tables = {}          # {table_name: DataFrame}
if "node_cfg" not in st.session_state:
    st.session_state.node_cfg = {}        # {table_name: {'id_col','label_col','level','color'}}
if "edge_rules" not in st.session_state:
    st.session_state.edge_rules = []      # list of dicts (join/intra)
if "sf_connected" not in st.session_state:
    st.session_state.sf_connected = False
if "sf_datasets" not in st.session_state:
    st.session_state.sf_datasets = {}
if "focus_ids" not in st.session_state:
    st.session_state.focus_ids = set()
if "last_graph_stats" not in st.session_state:
    st.session_state.last_graph_stats = {}

# ---------------- Fake data helpers ----------------
def _fake_id(prefix="ID", k=6):
    return f"{prefix}{''.join(random.choices(string.digits, k=k))}"

def _fake_phone():
    return f"+1-{random.randint(200,999)}-{random.randint(200,999)}-{random.randint(1000,9999)}"

def _fake_address():
    streets = ["Main St", "2nd Ave", "Broadway", "Market St", "Park Ave", "Elm St", "Cedar Rd"]
    return f"{random.randint(100,999)} {random.choice(streets)}, City {random.randint(1,99)}"

def _fake_tin():
    return ''.join(random.choices(string.digits, k=9))

def _gen_col(col_def, n):
    ctype = col_def["type"]
    prefix = (col_def.get("prefix") or "").strip()
    if ctype == "ID":
        width = int(col_def.get("width", 6))
        return pd.Series([_fake_id(prefix or "ID", width) for _ in range(n)])
    if ctype == "Name":
        return pd.Series([f"Name_{i+1}" for i in range(n)])
    if ctype == "Address":
        return pd.Series([_fake_address() for _ in range(n)])
    if ctype == "Phone":
        return pd.Series([_fake_phone() for _ in range(n)])
    if ctype == "TokenizedTIN":
        return pd.Series([f"TOK{_fake_tin()}" for _ in range(n)])
    if ctype == "Amount":
        lo, hi = col_def.get("range", (100.0, 10000.0))
        return pd.Series(np.round(np.random.uniform(lo, hi, n), 2))
    if ctype == "Date":
        days = np.random.randint(0, 730, n)  # last ~2 years
        base = pd.Timestamp.today().normalize()
        return pd.Series([base - pd.Timedelta(int(d), "D") for d in days]).dt.date
    if ctype == "Int":
        lo, hi = col_def.get("range", (0, 1000))
        return pd.Series(np.random.randint(int(lo), int(hi) + 1, n))
    if ctype == "Category":
        choices = col_def.get("choices", ["A", "B", "C"])
        return pd.Series(np.random.choice(choices, n))
    return pd.Series([f"{col_def['name']}_{i+1}" for i in range(n)])

def generate_fake_tables(table_configs):
    """
    Multi-table generator with auto-linking.
    Auto-link priority:
      1) explicit link_to -> pull from previously created table.column
      2) implicit if same column name as a previously registered master id column
      3) else generate synthetic values
    """
    tables = {}
    master_registry = {}        # {(table, col): [values]}
    colname_master_values = {}  # {'customer_id': [values], ...}

    for cfg in table_configs:
        tname = cfg["name"]
        n = int(cfg["rows"])
        cols = cfg["columns"]
        df = pd.DataFrame(index=range(n))

        for c in cols:
            colname = c["name"]
            link = c.get("link_to")
            if link and (link["table"], link["column"]) in master_registry:
                df[colname] = pd.Series(np.random.choice(master_registry[(link["table"], link["column"])], n, replace=True))
            elif colname in colname_master_values:
                df[colname] = pd.Series(np.random.choice(colname_master_values[colname], n, replace=True))
            else:
                df[colname] = _gen_col(c, n)

        for c in cols:
            if c.get("is_master_id"):
                key = (tname, c["name"])
                vals = df[c["name"]].astype(str).tolist()
                master_registry[key] = vals
                colname_master_values.setdefault(c["name"], vals)

        tables[tname] = df

    return tables

# ---------------- Explore helpers ----------------
def _auto_detect_amount_cols(tables):
    hits = []
    for t, df in tables.items():
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]) and any(k in c.lower() for k in ["amount", "amt", "value", "sum"]):
                hits.append((t, c))
    return hits

def _auto_detect_date_cols(tables):
    hits = []
    for t, df in tables.items():
        for c in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[c]) or any(k in c.lower() for k in ["date", "time", "timestamp"]):
                hits.append((t, c))
    return hits

# ---------- Build a generic node/edge universe (no hard-coding) ----------
def materialize_edges(tables, node_cfg, edge_rules, amount_filter=None, date_filter=None):
    edges = []
    nodes = {}

    def ensure_node(nid, table=None, row=None):
        if nid not in nodes:
            nodes[nid] = {'table': table, 'row': row}

    def _row_passes_value_filters(tname, row):
        ok = True
        if amount_filter:
            t, c, mn, mx = amount_filter
            if t == tname and c in row:
                try:
                    val = float(row[c]); ok = ok and (mn <= val <= mx)
                except Exception:
                    pass
        if date_filter:
            t, c, start, end = date_filter
            if t == tname and c in row:
                try:
                    val = pd.to_datetime(row[c]).date(); ok = ok and (start <= val <= end)
                except Exception:
                    pass
        return ok

    # Nodes from mapped tables
    for tname, df in tables.items():
        cfg = node_cfg.get(tname, {})
        id_col = cfg.get("id_col")
        if not id_col or id_col not in df.columns:
            continue
        for _, r in df.iterrows():
            ensure_node(str(r[id_col]), table=tname, row=r)

    # Edges from rules
    for rule in edge_rules:
        if rule.get("type") == "join":
            lt, rt = rule["left_table"], rule["right_table"]
            left_on, right_on = rule["left_on"], rule["right_on"]
            direction = rule.get("direction", "left->right")
            label = rule.get("label", "")

            if lt not in tables or rt not in tables:
                continue
            l_idcol = node_cfg.get(lt, {}).get("id_col")
            r_idcol = node_cfg.get(rt, {}).get("id_col")
            if not l_idcol or not r_idcol:
                continue

            L, R = tables[lt], tables[rt]
            if any(c not in L.columns for c in left_on+[l_idcol]):  continue
            if any(c not in R.columns for c in right_on+[r_idcol]): continue

            l_sub = L[left_on+[l_idcol]].copy().rename(columns={l_idcol:"__LID__"})
            r_sub = R[right_on+[r_idcol]].copy().rename(columns={r_idcol:"__RID__"})
            # before merge:
            for col in left_on:
                l_sub[col] = l_sub[col].astype(str)
            for col in right_on:
                r_sub[col] = r_sub[col].astype(str)

            try:
                merged = pd.merge(l_sub, r_sub, left_on=left_on, right_on=right_on, how="inner")
            except Exception:
                merged = pd.DataFrame()

            for _, row in merged.iterrows():
                src = str(row["__LID__"]) if direction=="left->right" else str(row["__RID__"])
                dst = str(row["__RID__"]) if direction=="left->right" else str(row["__LID__"])
                ensure_node(src); ensure_node(dst)
                edges.append((src, dst, {"label": label, "type": "join", "rule": rule}))

        elif rule.get("type") == "intra":
            t = rule["table"]; src_col = rule["src_col"]; dst_col = rule["dst_col"]
            label = rule.get("label", "")
            if t not in tables: continue
            df = tables[t]
            if src_col not in df.columns or dst_col not in df.columns: continue
            for _, row in df.iterrows():
                if not _row_passes_value_filters(t, row): continue
                s = row[src_col]; d = row[dst_col]
                if pd.isna(s) or pd.isna(d): continue
                s, d = str(s), str(d)
                payload = {
                    "label": label, "type": "intra", "table": t,
                    "row": {k: (None if pd.isna(row[k]) else row[k]) for k in df.columns if k not in [src_col, dst_col]}
                }
                ensure_node(s); ensure_node(d)
                edges.append((s, d, payload))

    return edges, nodes

# ---------- Subgraph filter (search/focus + N hops) ----------
def compute_filtered_subgraph(tables, node_cfg, edge_rules, search_text=None, focus_ids=None, hops=2,
                              amount_filter=None, date_filter=None):
    edges_all, nodes_all = materialize_edges(tables, node_cfg, edge_rules, amount_filter, date_filter)
    # Seeds
    seeds = set(focus_ids or [])
    if search_text:
        q = search_text.strip().lower()
        for tname, cfg in node_cfg.items():
            id_col = cfg.get("id_col"); lbl_col = cfg.get("label_col")
            if tname not in tables or not id_col or id_col not in tables[tname].columns:
                continue
            df = tables[tname]
            ids = df[id_col].astype(str)
            m = ids.str.lower().str.contains(q)
            if lbl_col and lbl_col in df.columns:
                m = m | df[lbl_col].astype(str).str.lower().str.contains(q)
            seeds.update(ids[m].astype(str).tolist())
    if not seeds:
        seeds = set(nodes_all.keys())

    # BFS
    adj = {}
    for s, d, _ in edges_all:
        adj.setdefault(s, set()).add(d)
        adj.setdefault(d, set()).add(s)
    keep = set(seeds)
    frontier = set(seeds)
    for _ in range(max(0, int(hops))):
        nxt = set()
        for n in frontier:
            for nb in adj.get(n, []):
                if nb not in keep:
                    keep.add(nb); nxt.add(nb)
        frontier = nxt
        if not frontier: break

    sub_nodes = {nid: nodes_all[nid] for nid in keep if nid in nodes_all}
    sub_edges = [(s, d, p) for (s, d, p) in edges_all if s in keep and d in keep]
    return sub_nodes, sub_edges

# ---------- AGraph renderer (fills width; no iframe; no preview) ----------
def render_with_agraph(nodes_map, edges_list, node_cfg, allowed_tables=None, height_px=1000, physics=True, label_edges=True):
    nodes, edges = [], []
    allowed = set(allowed_tables) if allowed_tables else None

    for nid, payload in nodes_map.items():
        tname = payload.get("table")
        if allowed and tname and tname not in allowed:
            continue
        cfg = node_cfg.get(tname or "", {})
        color = cfg.get("color", "#97C2FC")
        row = payload.get("row")
        if row is not None:
            id_col = cfg.get("id_col"); lbl_col = cfg.get("label_col")
            label = str(row[lbl_col]) if (lbl_col and lbl_col in row) else str(row[id_col]) if (id_col and id_col in row) else str(nid)
            title = "<br>".join([f"<b>{tname}</b>"] + [f"{k}: {v}" for k, v in row.items() if pd.notna(v)])
        else:
            label = str(nid); title = str(nid)
        nodes.append(ANode(id=str(nid), label=label, title=title, color=color))

    for s, d, p in edges_list:
        lbl = p.get("label") if label_edges else None
        tip = p.get("label","")
        if p.get("type") == "intra" and p.get("row"):
            meta = "<br>".join([f"{k}: {v}" for k, v in p["row"].items() if v is not None])
            tip = f"<b>{p.get('table','')}</b><br>{meta}"
        edges.append(AEdge(source=str(s), target=str(d), label=lbl, title=tip, physics=physics, smooth=True, arrows="to"))

    config = AConfig(
        width="100%", height=height_px,
        directed=True, physics=physics, hierarchical=False,
        nodeHighlightBehavior=True, highlightColor="#ffd166",
        collapsible=False, **{"linkDistance": 120, "nodeSpacing": 150}
    )
    agraph(nodes=nodes, edges=edges, config=config)

# ---------- Semantic helpers (general; no hard-coding) ----------
def infer_shape_for_table(tname: str) -> str:
    """Heuristic: accounts=square, transactions=diamond, else=circle."""
    low = (tname or "").lower()
    if "account" in low:
        return "square"
    if "txn" in low or "transact" in low:
        return "diamond"
    return "circle"

def build_node_label(row: pd.Series, id_col: str | None, label_col: str | None, table: str) -> str:
    if label_col and label_col in row:
        return str(row[label_col])
    if id_col and id_col in row:
        return str(row[id_col])
    return str(row.get(id_col or "", "")) or f"{table}:{row.name}"

def build_node_title(table: str, row: pd.Series) -> str:
    parts = [f"<b>{table or 'node'}</b>"]
    for k, v in row.items():
        if pd.notna(v):
            parts.append(f"{k}: {v}")
    return "<br>".join(parts)


# Persist last rendered graph so clicks/controls don't wipe it on rerun
if "graph_nodes_ag" not in st.session_state:
    st.session_state.graph_nodes_ag = None
    st.session_state.graph_edges_ag = None
    st.session_state.graph_stats = None


# ---------------- Tabs ----------------
tab_cfg, tab_explore, tab_analyze = st.tabs(["1) Configure", "2) Explore", "3) Analyze"])

# ---------------- 1) CONFIGURE (unchanged) ----------------
with tab_cfg:
    st.subheader("Data Source")
    src = st.radio("Choose input method", ["Generate Fake Data", "Upload CSVs", "Mock Snowflake"], horizontal=True)

    # Generate Fake Data
    if src == "Generate Fake Data":
        st.markdown("#### Fake Data Generator (multi-table, auto-linking, composite-ready)")
        num_tables = st.number_input("How many tables?", 1, 10, 3)
        table_cfgs = []

        for i in range(num_tables):
            st.markdown(f"**Table {i+1}**")
            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                tname = st.text_input(f"Table {i+1} name", value=f"Table_{i+1}", key=f"tname_{i}")
            with c2:
                rows = st.number_input(f"Rows for {tname}", 10, 50000, 200, key=f"rows_{i}")
            with c3:
                ncols = st.number_input(f"Columns in {tname}", 1, 30, 5, key=f"ncols_{i}")

            cols = []
            for j in range(int(ncols)):
                st.markdown(f"- Column {j+1} for **{tname}**")
                cc1, cc2, cc3, cc4, cc5 = st.columns([2, 1.4, 1, 1.2, 1.2])
                with cc1:
                    default_name = "customer_id" if (j == 0 and i == 0) else f"col_{j+1}"
                    cname = st.text_input("Name", value=default_name, key=f"cname_{i}_{j}")
                with cc2:
                    ctype = st.selectbox(
                        "Type",
                        ["ID", "Name", "Address", "Phone", "TokenizedTIN", "Amount", "Date", "Int", "Category", "String"],
                        key=f"ctype_{i}_{j}"
                    )
                with cc3:
                    pref = st.text_input("Prefix (ID)", value=("CUST" if (ctype == "ID" and j == 0 and i == 0) else ""), key=f"pref_{i}_{j}") if ctype == "ID" else ""
                with cc4:
                    width = st.number_input("ID width", 2, 12, 6, key=f"width_{i}_{j}") if ctype == "ID" else 6
                with cc5:
                    is_master = st.checkbox("Master ID?", value=(True if (ctype == "ID" and j == 0) else False), key=f"master_{i}_{j}") if ctype == "ID" else False

                lk1, lk2 = st.columns(2)
                with lk1:
                    link_table = st.text_input("LinkTo: table", value="", key=f"linkt_{i}_{j}")
                with lk2:
                    link_col = st.text_input("LinkTo: column", value="", key=f"linkc_{i}_{j}")

                rng = None
                choices = None
                if ctype in ["Amount", "Int"]:
                    r1, r2 = st.columns(2)
                    with r1:
                        lo = st.number_input("Min", value=100.0 if ctype == "Amount" else 0.0, key=f"lo_{i}_{j}")
                    with r2:
                        hi = st.number_input("Max", value=10000.0 if ctype == "Amount" else 1000.0, key=f"hi_{i}_{j}")
                    rng = (float(lo), float(hi))
                if ctype == "Category":
                    choices = st.text_input("Choices (comma)", value="A,B,C", key=f"choices_{i}_{j}").split(",")

                col_def = {"name": cname, "type": ctype}
                if ctype == "ID":
                    col_def["prefix"] = pref
                    col_def["width"] = width
                    if is_master:
                        col_def["is_master_id"] = True
                if link_table and link_col:
                    col_def["link_to"] = {"table": link_table, "column": link_col}
                if rng:
                    col_def["range"] = rng
                if choices:
                    col_def["choices"] = [c.strip() for c in choices if c.strip()]
                cols.append(col_def)

            table_cfgs.append({"name": tname, "rows": int(rows), "columns": cols})

        if st.button("Generate Tables"):
            st.session_state.tables = generate_fake_tables(table_cfgs)
            st.success("✅ Fake tables generated.")
            for t, df in st.session_state.tables.items():
                st.write(f"**{t}** ({len(df)} rows)")
                st.dataframe(df.head())

    # Upload CSVs
    if src == "Upload CSVs":
        ups = st.file_uploader("Upload one or more CSV files", type=["csv"], accept_multiple_files=True)
        if ups:
            for f in ups:
                try:
                    df = pd.read_csv(f)
                except Exception:
                    df = pd.read_csv(f, encoding="latin1")
                st.session_state.tables[os.path.splitext(f.name)[0]] = df
            st.success(f"✅ Loaded {len(ups)} file(s).")
            for t, df in st.session_state.tables.items():
                st.write(f"**{t}** ({len(df)} rows)")
                st.dataframe(df.head())

    # Mock Snowflake
    if src == "Mock Snowflake":
        st.markdown("#### Connection (mock — any values accepted)")
        c1, c2, c3 = st.columns(3)
        with c1: _ = st.text_input("Account / Host", "demo-acc.snowflakecomputing.com")
        with c2: _ = st.text_input("User", "demo_user")
        with c3: _ = st.text_input("Password", type="password")
        c4, c5, c6 = st.columns(3)
        with c4: _ = st.text_input("Warehouse", "DEMO_WH")
        with c5: _ = st.text_input("Database", "DEMO_DB")
        with c6: _ = st.text_input("Schema", "PUBLIC")
        if st.button("Connect (mock)"):
            st.session_state.sf_connected = True
            st.success("✅ Connected (mock). Add datasets below.")

        st.markdown("#### Add Dataset (mock query output)")
        if st.session_state.sf_connected:
            d1, d2 = st.columns([2, 1])
            with d1:
                dname = st.text_input("Dataset name", value="dataset_1")
                _ = st.text_area("Mock SQL (for show only)", value="SELECT * FROM SOME_TABLE LIMIT 100;")
            with d2:
                up = st.file_uploader("Upload CSV result", type=["csv"], key=f"sf_{dname}")
                if st.button("Add Dataset"):
                    if up is not None:
                        df = pd.read_csv(up)
                    else:
                        df = pd.DataFrame({"id": [_fake_id("N", 5) for _ in range(20)], "value": np.random.randint(1, 100, 20)})
                    st.session_state.sf_datasets[dname] = df
                    st.session_state.tables[dname] = df
                    st.success(f"✅ Dataset '{dname}' added.")
            if st.session_state.sf_datasets:
                st.write("**Snowflake datasets**")
                for n, df in st.session_state.sf_datasets.items():
                    st.write(f"{n} ({len(df)} rows)")
                    st.dataframe(df.head())

    st.markdown("---")
    st.subheader("Node Mapping & Levels (per table)")
    if st.session_state.tables:
        for tname, df in st.session_state.tables.items():
            st.markdown(f"**{tname}**")
            c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
            with c1:
                id_col = st.selectbox(f"ID column for {tname}", df.columns, key=f"id_{tname}")
            with c2:
                lbl = st.selectbox(f"Label column (optional) for {tname}", ["<none>"] + list(df.columns), key=f"lbl_{tname}")
                label_col = None if lbl == "<none>" else lbl
            with c3:
                level = st.number_input("Level", 0, 10, 0, key=f"lvl_{tname}")
            with c4:
                color = st.color_picker("Color", "#97C2FC", key=f"col_{tname}")
            st.session_state.node_cfg[tname] = {"id_col": id_col, "label_col": label_col, "level": level, "color": color}

    st.markdown("---")
    st.subheader("Edge Rules")
    st.caption("Add unlimited rules. Supports **composite joins** and **intra-table from→to** edges.")
    rule_type = st.radio("Rule type", ["Join (table A ↔ table B)", "Intra-table (from → to)"], horizontal=True)

    if rule_type.startswith("Join"):
        if st.session_state.tables:
            tlist = list(st.session_state.tables.keys())
            jc1, jc2 = st.columns(2)
            with jc1:
                lt = st.selectbox("Left table", tlist, key="lt")
            with jc2:
                rt = st.selectbox("Right table", tlist, key="rt")
            left_cols = st.multiselect(f"Left key column(s) from {lt}", st.session_state.tables[lt].columns, key="lcols")
            right_cols = st.multiselect(f"Right key column(s) from {rt}", st.session_state.tables[rt].columns, key="rcols")
            jd1, jd2 = st.columns(2)
            with jd1:
                direction = st.selectbox("Edge direction", ["left->right", "right->left"])
            with jd2:
                label = st.text_input("Edge label", value="related_to")
            if st.button("Add Join Rule"):
                if lt and rt and left_cols and right_cols and len(left_cols) == len(right_cols):
                    st.session_state.edge_rules.append({
                        "type": "join",
                        "left_table": lt, "left_on": list(left_cols),
                        "right_table": rt, "right_on": list(right_cols),
                        "direction": direction, "label": label
                    })
                    st.success(f"Added JOIN: {lt}{left_cols} {direction} {rt}{right_cols} [{label}]")
                else:
                    st.error("Choose both tables and the SAME number of key columns.")
    else:
        if st.session_state.tables:
            tlist = list(st.session_state.tables.keys())
            it1, it2, it3 = st.columns(3)
            with it1:
                t = st.selectbox("Table", tlist, key="it_table")
            with it2:
                src_col = st.selectbox("Source (from) column", st.session_state.tables[t].columns, key="it_src")
            with it3:
                dst_col = st.selectbox("Target (to) column", st.session_state.tables[t].columns, key="it_dst")
            label = st.text_input("Edge label", value="flows_to", key="it_label")
            if st.button("Add Intra Rule"):
                st.session_state.edge_rules.append({
                    "type": "intra", "table": t,
                    "src_col": src_col, "dst_col": dst_col,
                    "label": label
                })
                st.success(f"Added INTRA on {t}: {src_col} → {dst_col} [{label}]")

    if st.session_state.edge_rules:
        st.write("**Current edge rules**")
        for i, r in enumerate(st.session_state.edge_rules, 1):
            if r["type"] == "join":
                st.write(f"{i}. JOIN: {r['left_table']}{r['left_on']} {r['direction']} {r['right_table']}{r['right_on']} [{r['label']}]")
            else:
                st.write(f"{i}. INTRA: {r['table']} {r['src_col']} → {r['dst_col']} [{r['label']}]")

# ---------------- 2) EXPLORE (AGraph renderer by default) ----------------
with tab_explore:
    st.subheader("Explore · Filters · Focus")

    if not st.session_state.tables or not st.session_state.node_cfg:
        st.info("Load or generate data, set node mappings in Configure, then build the graph here.")
    else:
        left, right = st.columns([1, 5])

        # ------------- LEFT: controls -------------
        with left:
            st.markdown("#### Filters")

            all_tables = list(st.session_state.tables.keys())
            allowed_tables = st.multiselect("Show nodes from tables", all_tables, default=all_tables)

            search_text = st.text_input("Search node ID / label (contains)", value="")

            amount_cols = _auto_detect_amount_cols(st.session_state.tables)
            date_cols   = _auto_detect_date_cols(st.session_state.tables)

            amount_filter = None
            if amount_cols:
                st.caption("Amount filter (applies to intra edges from that table)")
                t_amt, c_amt = st.selectbox("Amount column", amount_cols, format_func=lambda x: f"{x[0]}.{x[1]}")
                series = st.session_state.tables[t_amt][c_amt].astype(float)
                mn, mx = float(series.min()), float(series.max())
                amin, amax = st.slider("Amount range", min_value=mn, max_value=mx, value=(mn, mx))
                amount_filter = (t_amt, c_amt, amin, amax)

            date_filter = None
            if date_cols:
                st.caption("Date filter (applies to intra edges from that table)")
                t_date, c_date = st.selectbox("Date column", date_cols, format_func=lambda x: f"{x[0]}.{x[1]}")
                s = pd.to_datetime(st.session_state.tables[t_date][c_date], errors="coerce").dropna()
                if not s.empty:
                    dmin, dmax = s.min().date(), s.max().date()
                    d1, d2 = st.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
                    date_filter = (t_date, c_date, d1, d2)

            st.markdown("---")
            st.markdown("#### Focus IDs")
            focus_file = st.file_uploader("Upload CSV/TXT of IDs (one per line, or first column)", type=["csv", "txt"])
            if focus_file is not None:
                try:
                    if focus_file.name.lower().endswith(".txt"):
                        ids = [ln.strip() for ln in focus_file.getvalue().decode("utf-8").splitlines() if ln.strip()]
                    else:
                        df_focus = pd.read_csv(focus_file)
                        ids = df_focus.iloc[:, 0].dropna().astype(str).tolist()
                    st.session_state.focus_ids = set(ids)
                    st.success(f"Loaded {len(ids)} focus IDs.")
                except Exception as e:
                    st.error(f"Could not read IDs: {e}")

            # 🔁 Hop limit — default 3 to reach RP → their accounts → their flows
            ego_hops = st.slider("Ego hops (limit network expansion)", 0, 5, 3,
                                 help="0 seed only; 1 neighbors; 2 +neighbors-of-neighbors; 3–5 deeper.")

            st.markdown("---")
            st.markdown("#### Legend & Toggles")
            show_related = st.checkbox("Show related-party edges", value=True)
            show_owns    = st.checkbox("Show ownership edges", value=True)
            show_flows   = st.checkbox("Show transaction/flow edges", value=True)
            st.caption("Legend: circle=entities, square=accounts, diamond=transactions. Colors come from your Node Mapping.")

            st.markdown("---")
            st.markdown("#### Node Inspector")
            id_choices = []
            for tname, cfg in st.session_state.node_cfg.items():
                id_col = cfg.get("id_col")
                if id_col and tname in st.session_state.tables and id_col in st.session_state.tables[tname].columns:
                    id_choices.extend(st.session_state.tables[tname][id_col].astype(str).tolist())
            id_choices = sorted(set(id_choices))
            chosen = st.selectbox("Select node ID to inspect", ["<none>"] + id_choices)
            if chosen and chosen != "<none>":
                for tname, cfg in st.session_state.node_cfg.items():
                    id_col = cfg.get("id_col")
                    if not id_col or tname not in st.session_state.tables:
                        continue
                    df = st.session_state.tables[tname]
                    hit = df[df[id_col].astype(str) == chosen]
                    if not hit.empty:
                        st.write(f"**{tname}** · 1 row")
                        st.dataframe(hit)
                        break

            build = st.button("Build / Refresh Graph")

        # ------------- RIGHT: canvas -------------
        with right:
            graph_height = st.slider("Canvas height (px)", 700, 1600, 1200,
                                     help="AGraph fills width; adjust height here.")

            # Always render what's in state so clicks don't clear the canvas
            def render_state_graph():
                if st.session_state.graph_nodes_ag and st.session_state.graph_edges_ag:
                    st.markdown("<style>section.main > div{max-width:100%!important}</style>", unsafe_allow_html=True)
                    agraph(
                        nodes=st.session_state.graph_nodes_ag,
                        edges=st.session_state.graph_edges_ag,
                        config=AConfig(
                            width="100%", height=int(graph_height),
                            directed=True, physics=True, hierarchical=True,
                            nodeHighlightBehavior=True, highlightColor="#ffd166",
                            collapsible=False, **{"linkDistance": 120, "nodeSpacing": 160}
                        ),
                    )
                    n = st.session_state.graph_stats.get("nodes", 0)
                    e = st.session_state.graph_stats.get("edges", 0)
                    st.caption(f"Visible: **{n} nodes** · **{e} edges**")

            if build:
                # 1) Compute subgraph from seeds (search + focus) with hop limit
                sub_nodes, sub_edges = compute_filtered_subgraph(
                    st.session_state.tables,
                    st.session_state.node_cfg,
                    st.session_state.edge_rules,
                    search_text=(search_text or None),
                    focus_ids=(st.session_state.focus_ids if st.session_state.focus_ids else None),
                    hops=int(ego_hops),
                    amount_filter=amount_filter,
                    date_filter=date_filter
                )

                # 2) Debug panel: see what's actually in the subgraph
                from collections import Counter
                tbls = [(payload.get("table") or "∅") for payload in sub_nodes.values()]
                table_counts = Counter(tbls)
                edge_counts  = Counter([(p.get("label") or "").lower() for (_, _, p) in sub_edges])
                with st.expander("Debug: subgraph contents", expanded=False):
                    st.write("Nodes by table:", dict(table_counts))
                    st.write("Edges by label:", dict(edge_counts))

                # 3) Filter edges by label toggles (generic)
                def edge_allowed(payload):
                    label = str(payload.get("label", "")).lower()
                    if ("related" in label) and not show_related:
                        return False
                    if any(k in label for k in ["own", "owner"]) and not show_owns:
                        return False
                    if any(k in label for k in ["flow", "sent", "receive", "txn"]) and not show_flows:
                        return False
                    return True

                sub_edges = [(s, d, p) for (s, d, p) in sub_edges if edge_allowed(p)]

                # 4) Restrict nodes to allowed tables; keep placeholder nodes (table=None)
                allowed_set = set(allowed_tables) if allowed_tables else None
                if allowed_set:
                    sub_nodes = {
                        nid: payload for nid, payload in sub_nodes.items()
                        if (payload.get("table") is None) or (payload.get("table") in allowed_set)
                    }
                    kept = set(sub_nodes.keys())
                    sub_edges = [(s, d, p) for (s, d, p) in sub_edges if s in kept and d in kept]

                # 5) Build AGraph nodes/edges with clear roles & tooltips
                nodes_ag, edges_ag = [], []

                # Determine "focus" seeds for visual emphasis
                seed_ids = set(st.session_state.focus_ids or [])
                if search_text:
                    seed_ids |= {nid for nid in sub_nodes if search_text.lower() in str(nid).lower()}

                # Table-level defaults (from Configure)
                id_to_level = {}
                for nid, payload in sub_nodes.items():
                    t = payload.get("table")
                    cfg = st.session_state.node_cfg.get(t or "", {})
                    id_to_level[nid] = int(cfg.get("level", 0))

                # Pin focus seeds to level 0 when possible
                for nid in seed_ids:
                    if nid in id_to_level:
                        id_to_level[nid] = 0

                # Gentle rule-based level nudges (general, by label keywords)
                level_hints = {"related": +1, "own": +1, "flow": +2, "sent": +2, "receive": +2}
                for _ in range(2):
                    for s, d, p in sub_edges:
                        lbl = str(p.get("label", "")).lower()
                        bump = 0
                        for k, off in level_hints.items():
                            if k in lbl:
                                bump = off; break
                        if bump:
                            id_to_level[d] = min(10, max(0, id_to_level.get(s, 0) + bump))

                # Nodes with shapes, colors, sizes, tooltips
                for nid, payload in sub_nodes.items():
                    tname = payload.get("table")
                    cfg = st.session_state.node_cfg.get(tname or "", {})
                    color = cfg.get("color", "#97C2FC")
                    id_col = cfg.get("id_col"); label_col = cfg.get("label_col")
                    row = payload.get("row")

                    if row is not None:
                        label = build_node_label(row, id_col, label_col, tname or "")
                        title = build_node_title(tname or "", row)
                    else:
                        label = str(nid)
                        title = f"<b>{tname or 'node'}</b><br>ID: {nid}"

                    shape = infer_shape_for_table(tname or "")
                    size = 18 if nid in seed_ids else 12

                    nodes_ag.append(ANode(
                        id=str(nid), label=label, title=title,
                        color=color, shape=shape, size=size,
                        level=id_to_level.get(nid, 0)
                    ))

                # Edges with styling + edge tooltips (txn details)
                for s, d, p in sub_edges:
                    lbl = str(p.get("label", ""))
                    low = lbl.lower()
                    color = "#93A4B7"
                    if "related" in low:
                        color = "#b0b0b0"
                    elif "own" in low:
                        color = "#00b894"
                    elif any(k in low for k in ["flow", "sent", "receive", "txn"]):
                        color = "#e17055"

                    title = lbl
                    if p.get("type") == "intra" and p.get("row"):
                        meta = "<br>".join([f"{k}: {v}" for k, v in p["row"].items() if v is not None])
                        title = f"<b>{lbl}</b><br>{meta}"

                    # Basic width scaling if an 'amount' field is present
                    width = 2
                    if p.get("row"):
                        for k, v in p["row"].items():
                            if isinstance(v, (int, float)) and "amount" in str(k).lower():
                                width = min(8, max(2, 2 + (float(v) / (abs(float(v)) + 1)) * 4))
                                break

                    edges_ag.append(AEdge(
                        source=str(s), target=str(d),
                        label=lbl, title=title, color=color,
                        arrows="to", smooth=True, physics=True, width=width
                    ))

                # 6) Persist + render (prevents disappearance on click/rerun)
                st.session_state.graph_nodes_ag = nodes_ag
                st.session_state.graph_edges_ag = edges_ag
                st.session_state.graph_stats = {"nodes": len(nodes_ag), "edges": len(edges_ag)}
                render_state_graph()
            else:
                render_state_graph()


# ---------------- 3) ANALYZE (unchanged) ----------------
with tab_analyze:
    st.subheader("Analyze")
    st.caption("Exports for now. (Path finder, communities, and rule-highlighting can be added next).")
    if st.session_state.tables:
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Download all tables as CSV to temp folder"):
                zdir = tempfile.mkdtemp()
                for t, df in st.session_state.tables.items():
                    df.to_csv(os.path.join(zdir, f"{t}.csv"), index=False)
                st.success(f"Saved CSVs to: {zdir}")
        with c2:
            if st.button("Reset all state"):
                st.session_state.tables = {}
                st.session_state.node_cfg = {}
                st.session_state.edge_rules = []
                st.session_state.sf_connected = False
                st.session_state.sf_datasets = {}
                st.session_state.focus_ids = set()
                st.session_state.last_graph_stats = {}
                st.experimental_rerun()
