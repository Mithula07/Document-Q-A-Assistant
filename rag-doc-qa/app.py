import streamlit as st
from src.rag import RAG
from src import config

st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html { font-size: 19px; }
html, body, .stApp,
.stApp *:not([data-testid="stIconMaterial"]):not([class*="material"]) {
    font-family: 'Poppins', sans-serif !important;
}

/* keep Streamlit's icons working (expander arrows, sidebar toggle) */
[data-testid="stIconMaterial"], [class*="material"] {
    font-family: 'Material Symbols Rounded', 'Material Icons' !important;
    font-size: 1.4rem;
}
#MainMenu, footer {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}

/* Colourful animated background */
.stApp {
    background: linear-gradient(-45deg, #ffd1e8, #c7d2fe, #a5f3fc, #fde68a, #fbcfe8);
    background-size: 400% 400%;
    animation: gradientShift 18s ease infinite;
}
@keyframes gradientShift {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #4f46e5, #7c3aed, #db2777);
}
[data-testid="stSidebar"] * {color: white !important;}
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] .stDownloadButton > button {
    background: rgba(255,255,255,.2); border: 1px solid white;
    font-size: 1.05rem; font-weight: 600;
}

/* Chat bubbles with bigger text */
[data-testid="stChatMessage"] {
    background: rgba(255,255,255,.88);
    border-radius: 20px; padding: 1rem 1.3rem;
    box-shadow: 0 6px 18px rgba(0,0,0,.10);
    margin-bottom: .8rem;
}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li {
    font-size: 1.25rem; line-height: 1.75; color: #1e1b4b;
}
[data-testid="stChatInput"] textarea {font-size: 1.2rem;}

/* Tabs */
button[data-baseweb="tab"] p {font-size: 1.3rem; font-weight: 600;}

/* Buttons */
.stButton > button {
    border-radius: 14px; font-size: 1.1rem; font-weight: 600;
    padding: .6rem 1rem; transition: transform .15s;
}
.stButton > button:hover {transform: translateY(-3px) scale(1.02);}

/* Hero banner + robot */
.hero {
    display: flex; align-items: center; justify-content: space-between;
    padding: 1.2rem 2rem; border-radius: 24px; margin-bottom: 1.2rem;
    background: linear-gradient(90deg, #4f46e5, #9333ea, #06b6d4);
    box-shadow: 0 10px 30px rgba(79,70,229,.35);
}
.hero h1 {margin: 0; font-size: 2.6rem; color: white !important;}
.hero p {margin: .4rem 0 0; font-size: 1.3rem; color: white !important; opacity: .95;}
.robot-wrap {display: flex; align-items: center; gap: 12px;}
.bubble {
    background: white; color: #4f46e5; font-weight: 600; font-size: 1.05rem;
    padding: .7rem 1rem; border-radius: 16px 16px 4px 16px; max-width: 190px;
}
.robot {animation: float 3s ease-in-out infinite;}
@keyframes float {0%,100% {transform: translateY(0);} 50% {transform: translateY(-12px);}}
.eye {animation: blink 4s infinite; transform-box: fill-box; transform-origin: center;}
@keyframes blink {0%,92%,100% {transform: scaleY(1);} 96% {transform: scaleY(.1);}}
.antenna {animation: pulse 1.5s ease-in-out infinite;}
@keyframes pulse {0%,100% {opacity: 1;} 50% {opacity: .3;}}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_rag():
    return RAG()


rag = get_rag()
sources = rag.list_sources()

# ---------- session state ----------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("summaries", {})

# ---------- sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    c1, c2 = st.columns(2)
    c1.metric("Documents", len(sources))
    c2.metric("Chunks", sum(sources.values()))
    k = st.slider("Chunks to retrieve (top-k)", 1, 8, config.TOP_K,
                  help="More chunks = more context, but slower answers")
    show_sources = st.toggle("Show sources", value=True)
    st.caption(f"🧠 {config.LLM_MODEL}  \n🔎 {config.EMBED_MODEL}")
    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    transcript = "\n\n".join(
        f'{m["role"].upper()}: {m["content"]}' for m in st.session_state.messages
    )
    st.download_button("⬇️ Download chat", transcript or "No messages yet",
                       file_name="chat.txt", use_container_width=True)

# ---------- header ----------
st.markdown("""
<div class="hero">
<div>
<h1>📄 Document Q&A Assistant</h1>
<p>Ask questions or get summaries. Answers come only from your documents.</p>
</div>
<div class="robot-wrap">
<div class="bubble">Hi! Ask me anything about your documents 👋</div>
<svg class="robot" width="130" height="150" viewBox="0 0 120 140" xmlns="http://www.w3.org/2000/svg">
<line x1="60" y1="10" x2="60" y2="24" stroke="white" stroke-width="4"/>
<circle class="antenna" cx="60" cy="8" r="7" fill="#fde047"/>
<rect x="20" y="24" width="80" height="62" rx="20" fill="white"/>
<rect x="30" y="36" width="60" height="36" rx="13" fill="#312e81"/>
<circle class="eye" cx="47" cy="54" r="8" fill="#22d3ee"/>
<circle class="eye" cx="73" cy="54" r="8" fill="#22d3ee"/>
<path d="M50 66 Q60 73 70 66" stroke="#22d3ee" stroke-width="3" fill="none" stroke-linecap="round"/>
<rect x="28" y="92" width="64" height="38" rx="14" fill="white"/>
<circle cx="60" cy="111" r="9" fill="#f472b6"/>
<rect x="6" y="96" width="16" height="30" rx="8" fill="#e0e7ff"/>
<rect x="98" y="96" width="16" height="30" rx="8" fill="#e0e7ff"/>
<rect x="12" y="22" width="8" height="24" rx="4" fill="#e0e7ff"/>
<rect x="100" y="22" width="8" height="24" rx="4" fill="#e0e7ff"/>
</svg>
</div>
</div>
""", unsafe_allow_html=True)

tab_chat, tab_sum, tab_docs = st.tabs(["💬 Chat", "📝 Summaries", "📚 Documents"])

def render_sources(hits):
    for s in hits:
        with st.expander(f'📎 {s["source"]} • page {s["page"]} • match {s["score"]:.0%}'):
            st.progress(min(max(s["score"], 0.0), 1.0))
            st.write(s["text"])


# ---------- chat tab ----------
with tab_chat:
    if not st.session_state.messages:
        st.markdown("**Try one of these:**")
        examples = [
            "What is nuclear power?",
            "How does a photovoltaic cell work?",
            "What are the environmental concerns of wind turbines?",
            "How can renewable energy be stored?",
        ]
        cols = st.columns(2)
        for i, ex in enumerate(examples):
            if cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True):
                st.session_state.pending = ex
                st.rerun()

    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🤖"):
            st.markdown(m["content"])
            if show_sources and m.get("sources"):
                render_sources(m["sources"])

    question = st.chat_input("Ask a question about your documents...")
    question = question or st.session_state.pop("pending", None)

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🔎 Searching documents..."):
                hits, stream = rag.answer_stream(question, k)
            answer = st.write_stream(stream)
            if show_sources:
                render_sources(hits)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": hits}
        )

# ---------- summaries tab ----------
with tab_sum:
    st.subheader("Summarize a document")
    doc = st.selectbox("Choose a document", list(sources.keys()))
    c1, c2 = st.columns([1, 1])
    if c1.button("✨ Summarize this document", use_container_width=True):
        with st.spinner("Reading the document..."):
            stream = rag.summarize_stream(doc)
        st.session_state.summaries[doc] = st.write_stream(stream)
    elif doc in st.session_state.summaries:
        st.markdown(st.session_state.summaries[doc])

    if c2.button("📚 Summarize ALL documents", use_container_width=True):
        for name in sources:
            with st.expander(f"📄 {name}", expanded=True):
                st.session_state.summaries[name] = st.write_stream(rag.summarize_stream(name))

# ---------- documents tab ----------
with tab_docs:
    st.subheader("Indexed documents")
    st.dataframe(
        {"Document": list(sources.keys()), "Chunks": list(sources.values())},
        use_container_width=True, hide_index=True,
    )
    st.bar_chart({"Chunks": sources})