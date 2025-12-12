import pandas as pd
import numpy as np
import json
import time
import re
import random
from openai import OpenAI
from tqdm import tqdm

# --- 1. 核心參數設定 ---
TRAIN_USER_COUNT = 700   # 訓練人數
TEST_USER_COUNT = 200    # 測試人數

CF_CANDIDATE_POOL = 15   # CF 召回 30 部
K_FINAL = 10             # 最終推薦 10 部
MAX_ROUNDS = 3           # 多輪對話

# CF 參數
RATING_THRESHOLD = 4
DECAY_FACTOR = 0.72

# API 設定
API_REQUEST_INTERVAL = 0.5
NVIDIA_API_KEY = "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"

# 檔案路徑
MAPPING_PATH = 'movielens_mapping.json'
ID_TO_TITLE_PATH = 'movielens_id_to_title.json'
DATA_PATH = 'ml-100k/u.data'

print(f"🚀 執行 V4.2 KG-Prompting 泛化性測試...")

# --- 2. 類別定義 ---

class PureCFRetriever:
    """ 純 CF 檢索器 (不變) """
    def __init__(self, mapping_path, ratings_df, id_to_title):
        with open(mapping_path, "r") as f: self.mapping = json.load(f)
        self.title_to_metadata = {}
        for _, d in self.mapping.items():
            if isinstance(d, dict) and 'title' in d: self.title_to_metadata[d['title'].lower()] = d

        print(f"⏳ 計算 Turbo CF 矩陣...")
        self.id_to_title = id_to_title
        self.title_to_id = {v: k for k, v in id_to_title.items()}

        high = ratings_df[ratings_df['rating'] >= RATING_THRESHOLD]
        mat = high.pivot(index='user_id', columns='movie_id', values='rating')
        mat = mat.fillna(0).astype(int)
        mat = (mat > 0).astype(int)

        cooc = mat.T.dot(mat)
        norms = np.sqrt(mat.sum(axis=0))
        denom = np.outer(norms, norms)
        denom[denom == 0] = 1
        self.sim = cooc / pd.DataFrame(denom, index=cooc.index, columns=cooc.columns)
        np.fill_diagonal(self.sim.values, 0)
        print("✅ CF 訓練完畢。")

    def get_candidates(self, liked_titles, exclude_titles=None, k=30):
        exclude = {t.lower() for t in (exclude_titles or [])}
        liked = {t.lower() for t in liked_titles}
        scores = {}
        ids = [int(self.title_to_id[t]) for t in liked_titles if t in self.title_to_id]
        if not ids: return []

        for i, mid in enumerate(ids):
            w = DECAY_FACTOR ** (len(ids) - 1 - i)
            if mid in self.sim.index:
                for s_mid, val in self.sim.loc[mid][self.sim.loc[mid]>0].items():
                    scores[s_mid] = scores.get(s_mid, 0) + val * w

        res = []
        for mid, sc in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            sid = str(mid)
            if sid in self.id_to_title:
                t = self.id_to_title[sid]
                if t.lower() not in liked and t.lower() not in exclude:
                    m = self.title_to_metadata.get(t.lower(), {"title": t, "genres": "Unknown"})
                    if 'title' not in m: m['title'] = t
                    res.append(m)
            if len(res) >= k: break
        return res

class GraphReasoningLlmReranker:
    """ [V4.2 升級版] 引入知識圖譜推理邏輯的 Reranker """
    def __init__(self, key):
        self.client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=key)
        self.last = 0
        self.model = "mistralai/mistral-7b-instruct-v0.3"

    def _wait(self):
        diff = time.time() - self.last
        if diff < API_REQUEST_INTERVAL: time.sleep(API_REQUEST_INTERVAL - diff)
        self.last = time.time()

    def enrich_and_rerank(self, hist_str, cands, k=10, reason=""):
        if not cands: return []
        cmap = {re.sub(r'[^a-z0-9]', '', c['title'].lower()): c for c in cands}

        # 候選清單：加入 ID 方便 LLM 引用
        clist = "".join([f"{i+1}. {c['title']} ({c.get('genres','')})\n" for i,c in enumerate(cands)])

        # --- [關鍵修改] Knowledge Graph System Prompt ---
        sys_p = """You are a 'Knowledge Graph' Recommendation Engine.
Your goal is to connect User History to Candidate Movies using hidden semantic edges.

**Reasoning Process:**
1. **Node Extraction:** Analyze User History to identify core 'Interest Nodes' (e.g., Specific Directors, Visual Styles, Themes like 'Cyberpunk', 'Coming-of-age', 'Plot Twists').
2. **Edge Discovery:** Look at the Candidates. Do any of them connect to the User's 'Interest Nodes'?
   - *Strong Edge:* Same Director, Same Unique Vibe, Direct Sequel.
   - *Weak Edge:* Just same Genre (avoid relying only on this).
3. **Graph Traversal:** Select the Top movies with the strongest edges.

**Constraint:** Output ONLY the exact movie titles of the top matches, one per line. No numbering."""

        user_context = f"[User History Nodes]\n{hist_str}\n"
        if reason:
            user_context += f"\n[Graph Update]\nUser rejected previous path: '{reason}'. Explore DIFFERENT branches/nodes.\n"

        task_p = f"""
[Candidates Pool]
{clist}

[Instruction]
Perform the Graph Reasoning internally.
Then, output the Top {k} movie titles based on the strongest connection edges.
"""

        try:
            self._wait()
            # 這裡我們稍微調高一點 max_tokens，因為雖然我們只要求輸出 title，
            # 但稍微多一點的空間有助於模型內部的 Attention 機制運作 (雖然 CoT 沒印出來)
            res = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role":"system","content":sys_p},{"role":"user","content":user_context+task_p}],
                temperature=0.2, # 稍微增加一點創造力來尋找隱性關聯
                max_tokens=512
            )
            lines = res.choices[0].message.content.split('\n')

            # --- Robust Parsing ---
            recs = []
            seen = set()
            for l in lines:
                # 清理：移除編號、Markdown 符號
                clean = re.sub(r'^\d+[\.\)]\s*', '', l.strip())
                clean = re.sub(r'[\*\-]', '', clean).strip()
                norm = re.sub(r'[^a-z0-9]', '', clean.lower())

                if not norm: continue

                if norm in cmap:
                    t = cmap[norm]['title']
                else:
                    # Fuzzy match fallback
                    t = next((obj['title'] for n, obj in cmap.items() if n in norm or norm in n), None)

                if t and t not in seen:
                    recs.append(t)
                    seen.add(t)

            # 補齊 (Fall back to CF order if LLM returns < k)
            if len(recs) < k:
                for c in cands:
                    if c['title'] not in seen:
                        recs.append(c['title'])
                        seen.add(c['title'])
                    if len(recs) >= k: break
            return recs[:k]
        except Exception as e:
            # print(f"LLM Error: {e}")
            return [c['title'] for c in cands[:k]]

def calculate_metrics(rec_list, truth_list, k=10):
    hr = 0.0
    ndcg = 0.0
    rec_k = rec_list[:k]
    for i, item in enumerate(rec_k):
        if item in truth_list:
            hr = 1.0
            ndcg = 1.0 / np.log2(i + 2)
            break
    return hr, ndcg

# --- 3. 資料準備 ---
print("⏳ 載入並切分資料...")
with open(ID_TO_TITLE_PATH, "r") as f: id_to_title = json.load(f)
full_df = pd.read_csv(DATA_PATH, sep='\t', names=["user_id", "movie_id", "rating", "timestamp"])

all_user_ids = sorted(full_df['user_id'].unique())
train_user_ids = all_user_ids[:TRAIN_USER_COUNT]
test_user_ids = all_user_ids[TRAIN_USER_COUNT : TRAIN_USER_COUNT + TEST_USER_COUNT]

print(f"   Train Set: {len(train_user_ids)} users")
print(f"   Test Set:  {len(test_user_ids)} users")

train_df = full_df[full_df['user_id'].isin(train_user_ids)]

# --- 4. 初始化系統 ---
retriever = PureCFRetriever(MAPPING_PATH, train_df, id_to_title)
llm = GraphReasoningLlmReranker(NVIDIA_API_KEY)

# --- 5. 建立測試集 ---
print("⏳ 建立測試案例 (Leave-One-Out)...")
test_set = []
for uid in test_user_ids:
    u_data = full_df[full_df['user_id'] == uid].sort_values('timestamp')
    liked = u_data[u_data['rating'] >= RATING_THRESHOLD]
    if len(liked) < 5: continue
    mids = [str(m) for m in liked['movie_id'].tolist()]
    titles = [id_to_title[m] for m in mids if m in id_to_title]
    if len(titles) < 5: continue

    test_set.append({
        "hist_list": titles[:-1],
        "hist_str": ', '.join(titles[-11:-1]), # 傳入最近 10 部給 LLM 建立 User Nodes
        "truth": [titles[-1]]
    })

print(f"✅ 測試集: {len(test_set)} 筆。")

# --- 6. 執行評測 ---
results = {
    "Pure CF @ 10": {"HR": [], "NDCG": []},
    "Pure CF @ 30": {"HR": [], "NDCG": []},
    "Hybrid R1": {"HR": [], "NDCG": []},
    "Hybrid R2": {"HR": [], "NDCG": []},
    "Hybrid R3": {"HR": [], "NDCG": []},
    "Hybrid Cumulative": {"HR": []}
}

print("\n🚀 開始評測 (KG Logic)...")

for case in tqdm(test_set):
    h_list = case['hist_list']
    h_str = case['hist_str']
    truth = case['truth']

    # --- A. Pure CF ---
    cf_cands_30 = retriever.get_candidates(h_list, exclude_titles=[], k=30)
    cf_recs_30 = [c['title'] for c in cf_cands_30]

    cf_hr_10, cf_ndcg_10 = calculate_metrics(cf_recs_30, truth, 10)
    results["Pure CF @ 10"]["HR"].append(cf_hr_10)
    results["Pure CF @ 10"]["NDCG"].append(cf_ndcg_10)

    cf_hr_30, cf_ndcg_30 = calculate_metrics(cf_recs_30, truth, 30)
    results["Pure CF @ 30"]["HR"].append(cf_hr_30)
    results["Pure CF @ 30"]["NDCG"].append(cf_ndcg_30)

    # --- B. Hybrid LLM (Graph Reasoning) ---
    excluded = []
    hit = False

    r_metrics = {1: (0,0), 2: (0,0), 3: (0,0)}

    for r in range(1, MAX_ROUNDS + 1):
        candidates = retriever.get_candidates(h_list, exclude_titles=excluded, k=CF_CANDIDATE_POOL)

        # 每一輪的 Reason 稍微不同，引導不同的圖譜路徑
        reason = ""
        if r == 2: reason = "Previous matches were too obvious/mainstream. Look for deeper cuts."
        if r == 3: reason = "User might be in a different mood. Try adjacent genres."

        recs = llm.enrich_and_rerank(h_str, candidates, k=K_FINAL, reason=reason)

        h, n = calculate_metrics(recs, truth, K_FINAL)
        r_metrics[r] = (h, n)

        if h > 0:
            hit = True
            break
        else:
            excluded.extend(recs)

    results["Hybrid R1"]["HR"].append(r_metrics[1][0])
    results["Hybrid R1"]["NDCG"].append(r_metrics[1][1])
    results["Hybrid R2"]["HR"].append(r_metrics[2][0])
    results["Hybrid R2"]["NDCG"].append(r_metrics[2][1])
    results["Hybrid R3"]["HR"].append(r_metrics[3][0])
    results["Hybrid R3"]["NDCG"].append(r_metrics[3][1])
    results["Hybrid Cumulative"]["HR"].append(1.0 if hit else 0.0)

# --- 7. 報表 ---
print("\n" + "="*60)
print(f"📊 V4.2 KG-Prompting Results (Generalization Test)")
print("="*60)

summary = []
summary.append({
    "System": "Pure CF @ 10",
    "HR": np.mean(results["Pure CF @ 10"]["HR"]),
    "NDCG": np.mean(results["Pure CF @ 10"]["NDCG"]),
    "Gain": "-"
})
summary.append({
    "System": "Pure CF @ 30",
    "HR": np.mean(results["Pure CF @ 30"]["HR"]),
    "NDCG": np.mean(results["Pure CF @ 30"]["NDCG"]),
    "Gain": "-"
})

cf_hr_10 = np.mean(results["Pure CF @ 10"]["HR"])

for r in [1, 2, 3]:
    key = f"Hybrid R{r}"
    hr = np.mean(results[key]["HR"])
    ndcg = np.mean(results[key]["NDCG"])
    gain = f"{(hr - cf_hr_10)/cf_hr_10*100:+.1f}%" if r==1 and cf_hr_10 > 0 else "-"
    summary.append({
        "System": f"Hybrid (R{r}) @ 10",
        "HR": hr,
        "NDCG": ndcg,
    })

cum_hr = np.mean(results["Hybrid Cumulative"]["HR"])
lift = (cum_hr - cf_hr_10) / cf_hr_10 * 100 if cf_hr_10 > 0 else 0

summary.append({
    "System": "Hybrid (Cumulative)",
    "HR": cum_hr,
    "NDCG": "N/A",
})

df_res = pd.DataFrame(summary)
df_res = df_res[["System", "HR", "NDCG", "Gain"]]
print(df_res.to_markdown(index=False, floatfmt=".4f"))
print("="*60)