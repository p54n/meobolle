import streamlit as st
import pandas as pd
import numpy as np
import os, ast, re
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import requests

# 🔽 복사 기능에 필요한 추가 import
import json
import streamlit.components.v1 as components



#######################################################
# 0) 기본 설정
#######################################################
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY가 없습니다. .env를 확인하세요.")
    st.stop()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


#######################################################
# 1) 데이터 로드
#######################################################
@st.cache_resource
def load_data():
    try:
        df = pd.read_csv("Netflix_Embedded.csv")

        if "Embedding_Vector" not in df.columns:
            st.error("CSV에 Embedding_Vector 컬럼이 없습니다.")
            return None

        df["Embedding_Vector"] = df["Embedding_Vector"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else x
        )

        if "Release_Date" in df.columns:
            df["Year"] = df["Release_Date"].astype(str).str.extract(r"(\d{4})")[0].fillna("")
        else:
            df["Year"] = ""

        if "Category" not in df.columns:
            df["Category"] = df["Genre"] if "Genre" in df.columns else ""

        df["Country"] = df["Country"].fillna("정보 없음")
        df["Description"] = df["Description"].fillna("")

        return df
    except FileNotFoundError:
        st.error("Netflix_Embedded.csv 파일을 찾을 수 없습니다.")
        return None


#######################################################
# 2) TMDB 포스터 (정확도 상승: Type + Year 검색)
#######################################################
def get_poster_url(title, year=None, content_type=None):
    tmdb_key = os.getenv("TMDB_API_KEY")
    if not tmdb_key:
        return None

    type_map = {
        "Movie": "movie",
        "TV Show": "tv",
        "TV": "tv",
        "Series": "tv",
    }
    tmdb_type = type_map.get(content_type, None)

    try:
        # 1차: 타입 + 연도 기반 검색
        if tmdb_type:
            url = f"https://api.themoviedb.org/3/search/{tmdb_type}?api_key={tmdb_key}&query={requests.utils.quote(title)}"
            if year:
                url += f"&year={year}&first_air_date_year={year}"
            resp = requests.get(url, timeout=2).json()
            if resp.get("results"):
                for item in resp["results"]:
                    if item.get("poster_path"):
                        return f"https://image.tmdb.org/t/p/w500{item['poster_path']}"

        # 2차: fallback multi-search
        url = f"https://api.themoviedb.org/3/search/multi?api_key={tmdb_key}&query={requests.utils.quote(title)}"
        resp = requests.get(url, timeout=2).json()

        if resp.get("results"):
            for item in resp["results"]:
                if item.get("poster_path"):
                    return f"https://image.tmdb.org/t/p/w500{item['poster_path']}"

    except Exception as e:
        print("TMDB Error:", e)

    return None


#######################################################
# 3) 국가 출력 한국어화
#######################################################
def normalize_country(c):
    if not c or not isinstance(c, str):
        return "정보 없음"
    m = {
        "United States": "미국", "USA": "미국",
        "South Korea": "한국", "Korea": "한국",
        "United Kingdom": "영국", "UK": "영국",
        "Japan": "일본", "France": "프랑스", "Germany": "독일",
        "Canada": "캐나다", "China": "중국", "Spain": "스페인",
        "Italy": "이탈리아", "India": "인도", "Australia": "호주",
        "Mexico": "멕시코", "Brazil": "브라질",
    }
    parts = [m.get(x.strip(), x.strip()) for x in c.split(",") if x.strip()]
    return ", ".join(parts[:2]) + (" 외" if len(parts) > 2 else "")


#######################################################
# 4) Description 한글 요약 (데이터 기반)
#######################################################
@st.cache_data(show_spinner=False)
def translate_description_kr(desc):
    if not desc or not isinstance(desc, str) or not desc.strip():
        return ""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "다음 내용을 자연스럽고 담백하게 한 문단으로 요약해 주세요. '~해요' 금지, 과장 금지, 자연스러운 문장."},
            {"role": "user", "content": desc}
        ]
    )
    return resp.choices[0].message.content.strip()


#######################################################
# 5) 검색 (600 후보 + 국가/감정 가중치)
#######################################################
def search_contents(query, df):

    # 🔍 GPT로 의도 분석 (국가 추론 금지 / 진짜 표현만 반영)
    eng_prompt = """
You convert user queries into English semantic keywords strictly about story, mood, conflict, and genre.

RULES:
- Never translate in a way that implies a specific culture, nation, or style (e.g., "Korean drama vibe").
- Never assume the content's origin if the user didn't specify it.
- Only capture: themes, emotions, relationships, tone, plot, conflict, character roles.
- If the user expresses dislikes, include them (e.g., "no gore, no horror").
- Output should be short keyword-style English phrases.

Examples:
"잔잔하고 감동적인 로맨스" : "calm emotional romance, heartwarming love story, no horror"
"인간을 배신하는 로봇" : "robot rebellion, machines betray humans, AI uprising, dystopia"
"""
    eng_keywords = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": eng_prompt}, {"role": "user", "content": query}]
    ).choices[0].message.content.strip()

    # 📌 국가 직접 언급만 사용 (추론 금지)
    ko_country_map = {
        "한국": "South Korea", "미국": "United States", "영국": "United Kingdom",
        "일본": "Japan", "프랑스": "France", "인도": "India", "중국": "China"
    }
    target_country = next((v for k, v in ko_country_map.items() if k in query), None)

    # 🔢 벡터 유사도
    q_emb = client.embeddings.create(input=eng_keywords, model="text-embedding-3-small").data[0].embedding
    sim = cosine_similarity([q_emb], np.vstack(df["Embedding_Vector"].values))[0]
    df = df.copy()
    df["sim"] = sim

    # ❤️ 한국 감성 가중치
    emo = ["잔잔", "여운", "눈물", "치유", "성장", "현실적"]
    df["sim"] += df.apply(lambda r: 0.05 if (target_country == "South Korea" or any(k in query for k in emo)) and "South Korea" in str(r["Country"]) else 0, axis=1)

    # 🌎 기본 국가 가중치 (사용자가 국가 언급 없을 때만)
    def base_boost(r):
        if target_country is not None:
            return r["sim"]
        c = r["Country"]
        if "South Korea" in c: return r["sim"] + 0.04
        if "United States" in c: return r["sim"] + 0.025
        if "United Kingdom" in c: return r["sim"] + 0.015
        return r["sim"]

    df["sim"] = df.apply(base_boost, axis=1)

    # 📌 후보 **500개**
    candidates = df.sort_values("sim", ascending=False).head(500).copy()

    # 🇰🇷 국가 강제 필터 (있다면)
    if target_country:
        tmp = candidates[candidates["Country"].str.contains(target_country, case=False)]
        if len(tmp) > 0:
            candidates = tmp

    return candidates, eng_keywords


#######################################################
# 6) GPT 2단계 큐레이션
#######################################################
def re_rank_selection(titles, query, eng_keywords):
    joined = "\n".join(titles)
    prompt = f"""
당신은 '영화/드라마 추천 큐레이터'입니다.
아래 목록을 사용자 의도에 맞게 '다시 순서대로' 정렬하세요.

📌 사용자 입력 (원문)
{query}

📌 의미 기반 영어 키워드
{eng_keywords}

📌 추천 후보 (정렬 및 불필요 항목 제거)
{joined}

📌 규칙
- 스토리, 갈등, 분위기, 장르 적합도를 최우선으로 판단
- 사용자가 '국가를 명시하면' 해당 국가 우선
- 공포·피·잔혹 등 싫어하는 요소가 있으면 반드시 제외
- 영화만 편향되지 않도록, 적절한 TV 시리즈 포함
- 출력은 오직 제목만, 한 줄에 하나씩. 번호·따옴표 금지.
"""
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "system", "content": prompt}]
    ).choices[0].message.content.strip()
    return [t.strip() for t in resp.split("\n") if t.strip()]


#######################################################
# 7) UI
#######################################################
def main():
    st.set_page_config(page_title="머 볼래?", page_icon="🎬")

    # ============================
    # 🏠 홈 버튼 + 타이틀 영역
    # ============================
    col_title, col_home = st.columns([6, 1])
    with col_title:
        st.title("🎬 머 볼래? 적어봐")
        st.write("넷플릭스 콘텐츠 중에 찾아줄게.")
    with col_home:
        if st.button("🏠 홈", key="home_button"):
            st.session_state["input_query"] = ""
            st.session_state["example_clicked"] = False
            st.session_state.pop("sample_prompts", None)   # 홈으로 가면 예시 리셋
            st.rerun()

    # ============================
    # 📌 데이터 로드
    # ============================
    df = load_data()
    if df is None:
        return

    # ============================
    # 💡 예시 프롬프트 목록
    # ============================
    example_prompts = [
        "눈물 콧물 쏙 빼는 슬픈 한국 드라마",
        "잔잔하고 여운 남는 성장 영화",
        "완전 현실적인 연애 감정이 나오는 로맨스",
        "피 한 방울도 안 나오는 미스터리 스릴러",
        "아무 생각 없이 계속 웃을 수 있는 시트콤",
        "현실적인 가족 갈등을 담은 드라마",
        "보는 내내 너무 귀여운 로맨틱 코미디",
        "반전 있는 미스터리인데, 잔인한 건 싫어",
        "짧게 보기 좋고, 가볍고 유쾌한 거 볼래",
        "멍 때리면서 아무 생각없이 보고 싶어",
        "따뜻하고 힐링되고 말랑말랑한 우정",
        "사랑이 하고 싶어지는 드라마",
        "자극 없는 차분한 분위기 영상",
        "온 가족이 함께 보기 좋은 영화 찾아줘",
        "소름 돋는 오싹한 미스터리 보고 싶어",
        "가족의 사랑을 깨닫는 한국 드라마",
        "마지막까지 스릴이 넘치는 범죄물"
    ]

    # ============================
    # 🎯 세션 초기화
    # ============================
    if "input_query" not in st.session_state:
        st.session_state["input_query"] = ""
    if "example_clicked" not in st.session_state:
        st.session_state["example_clicked"] = False

    # 🔒 랜덤 예시는 최초 1번만 생성
    if "sample_prompts" not in st.session_state:
        import random, time
        random.seed(time.time())
        st.session_state["sample_prompts"] = random.sample(example_prompts, 3)

    # ============================
    # 🔵 검색 전일 때만 예시 버튼 표시
    # ============================
    if (
        not st.session_state["input_query"].strip()
        and not st.session_state["example_clicked"]
    ):
        st.markdown("###### 이런 건 어때?")
        cols = st.columns(3)
        for i, ex in enumerate(st.session_state["sample_prompts"]):
            if cols[i].button(ex, key=f"example_button_{i}"):
                st.session_state["input_query"] = ex.strip()
                st.session_state["example_clicked"] = True
                st.rerun()

    # ============================
    # 🟢 검색창
    # ============================
    query = st.text_input(
        "",
        key="input_query",
        placeholder="지금 보고 싶은 걸 적어줘",
    )

    # ============================
    # 🛑 검색어 없으면 여기서 종료
    # ============================
    if not query.strip():
        return

    # ============================
    # 🔍 검색 + GPT 큐레이션
    # ============================
    with st.spinner("딱 맞는 작품 찾는 중..."):
        candidates, eng_keywords = search_contents(query, df)

        if candidates.empty:
            st.warning("조건에 맞는 결과를 찾지 못했어요.")
            return

        cand_text = "\n".join(
            f"Title: {r['Title']}, Country: {r['Country']}, Category: {r['Category']}, Desc: {r['Description']}"
            for _, r in candidates.iterrows()
        )

        pick_prompt = f"""
당신은 '영화/드라마 추천 큐레이터'입니다.
아래 후보 중 사용자 의도에 가장 적합한 콘텐츠 8개를 선택하세요.

📌 사용자 입력
{query}

📌 의미 기반 영어 키워드
{eng_keywords}

📌 후보 목록
{cand_text}

📌 선택 규칙
- 스토리·갈등·분위기·장르 적합도 기준
- 사용자가 특정 국가 언급 시 최우선 적용
- 공포·잔혹·피 등 제외 요구 시 반드시 제거
- 영화/TV 균형
- 출력: 오직 제목만, 한 줄에 하나씩. 번호·따옴표 금지.
"""
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": pick_prompt}]
        )
        titles = [
            t.strip().replace('"', "")
            for t in resp.choices[0].message.content.split("\n")
            if t.strip()
        ]

        titles = re_rank_selection(titles, query, eng_keywords)

        final_df = candidates[candidates["Title"].isin(titles)].copy()
        final_df["order"] = final_df["Title"].apply(lambda x: titles.index(x))
        final_df = final_df.sort_values("order")

    # ============================
    # 🎥 추천 콘텐츠 제목
    # ============================
    st.markdown("---")
    st.markdown("### 🎥 추천 콘텐츠")

    # ============================
    # 💎 결과 UI 카드 렌더링
    # ============================
    for _, r in final_df.iterrows():
        c1, c2 = st.columns([1, 3])

        with c1:
            poster = get_poster_url(r["Title"], r["Year"], r["Type"])
            if poster:
                st.image(poster, use_container_width=True)
            else:
                st.markdown("🔲 **포스터 없음**")

        with c2:
            st.subheader(r["Title"])
            info = " | ".join(
                filter(
                    None,
                    [str(r["Year"]), r["Category"], normalize_country(r["Country"])]
                )
            )
            st.markdown(info)
            summary = translate_description_kr(r["Description"])
            st.write(summary)

        st.markdown("---")


if __name__ == "__main__":
    main()
