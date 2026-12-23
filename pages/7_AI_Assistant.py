"""Page 7: Data-Grounded AI Real Estate Assistant."""

from __future__ import annotations

import streamlit as st

from src.assistant import answer_real_estate_question
from src.ui_helpers import ensure_session_defaults, get_market_data, get_predictor

ensure_session_defaults()
predictor = get_predictor()
market_df, _ = get_market_data()

st.title("EstateIQ AI Real Estate Assistant", icon=":material/smart_toy:")
st.caption(
    "Ask questions grounded in historical dataset statistics, your active valuation, and financial formulas. "
    "EstateIQ does not fabricate live market quotes."
)

# Optional rent input for yield queries
with st.expander("Optional assumptions & quick prompts", icon=":material/tune:"):
    rent_assume = st.number_input(
        "Optional monthly rent assumption (INR) for rental-yield questions",
        min_value=0,
        max_value=5_000_000,
        value=0,
        step=2000,
        key="ai_rent_assume",
    )
    quick_prompts = [
        "Explain my predicted property value",
        "Which locality has lower average property prices in Mumbai?",
        "Compare Bangalore and Hyderabad",
        "What is the estimated rental yield?",
        "What does the model consider important?",
    ]
    st.caption("Quick prompts:")
    qp_cols = st.columns(len(quick_prompts))
    clicked_prompt = None
    for idx, qp in enumerate(quick_prompts):
        if qp_cols[idx].button(qp, key=f"ai_qp_{idx}", width="stretch"):
            clicked_prompt = qp

for msg in st.session_state["assistant_messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("source"):
            st.caption(f"Source: {msg['source']}")

user_input = st.chat_input(
    placeholder="Ask about property valuations, affordable localities, city comparisons, or model drivers..."
)
prompt = clicked_prompt or user_input

if prompt:
    st.session_state["assistant_messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    reply = answer_real_estate_question(
        question=prompt,
        market_df=market_df,
        metadata=predictor.metadata,
        latest_prediction=st.session_state.get("latest_prediction"),
        monthly_rent_assumption=float(rent_assume) if rent_assume > 0 else None,
    )
    st.session_state["assistant_messages"].append(
        {"role": "assistant", "content": reply["answer"], "source": reply["source"]}
    )
    with st.chat_message("assistant"):
        st.markdown(reply["answer"])
        st.caption(f"Source: {reply['source']}")
