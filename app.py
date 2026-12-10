import sys

import streamlit as st

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.config import GROQ_API_KEY
from src.pipeline.factory import build_pipeline


st.set_page_config(page_title="Critic Agent Demo", page_icon="✓", layout="wide")
st.title("Evidence Verification Agent")
st.caption("Retrieval-grounded critique for Indian agriculture and education government schemes")

examples = {
    "Complete evidence": "What is the eligibility and financial assistance under PM-KISAN?",
    "Incomplete evidence": "What are the eligibility, premium, and application process for PMFBY crop insurance?",
    "Conflicting evidence": "What is the Kisan Credit Card short-term loan limit and interest rate?",
    "PM-KUSUM solar subsidy": "What subsidy and eligibility apply to standalone solar agriculture pumps under PM-KUSUM?",
    "PM SHRI school funding": "What is the objective, eligibility, and funding pattern of PM SHRI schools?",
    "NIPUN Bharat goals": "What is the objective and target group of NIPUN Bharat?",
    "PM POSHAN nutrition": "What nutrition norms and beneficiaries apply under PM POSHAN?",
    "Hindi query": "पीएम-किसान योजना के तहत पात्रता और वित्तीय सहायता क्या है?",
    "Marathi query": "पीएम कुसुम योजनेखाली सौर पंप साठी सबसिडी आणि पात्रता काय आहे?",
}
selected_example = st.selectbox("Example scenario", ["Custom query", *examples])
default_query = examples.get(selected_example, "")
query = st.text_area("User query", value=default_query, height=90)


@st.cache_resource(show_spinner=False)
def get_pipeline(use_llm: bool):
    return build_pipeline(use_llm=use_llm)


use_llm = st.checkbox("Use Groq for Critic evaluation", value=bool(GROQ_API_KEY), disabled=not bool(GROQ_API_KEY))
if st.button("Run pipeline", type="primary", disabled=not query.strip()):
    with st.spinner("Retrieving, fusing, and verifying evidence..."):
        result = get_pipeline(use_llm).run(query)

    st.subheader("Final answer")
    if result.answer:
        st.markdown(result.answer)
    elif result.abstention_reason:
        st.warning(result.abstention_reason)

    st.subheader("Query understanding")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Language", result.query.detected_language)
    col2.metric("State", result.query.detected_state or "Not identified")
    col3.metric("Scheme", result.query.scheme_name or "Not identified")
    col4.metric("Repair attempts", len(result.traces) - 1)
    st.write("Required slots:", ", ".join(slot.name.replace("_", " ") for slot in result.query.required_slots) or "None")

    st.subheader("Critic decision")
    final_output = result.critic_outputs[-1]
    decision_color = {"ACCEPT": "green", "REPAIR": "orange", "REJECT": "red"}[final_output.decision]
    st.markdown(f"### <span style='color:{decision_color}'>{final_output.decision}</span>", unsafe_allow_html=True)
    st.write(final_output.justification)

    assessment_cols = st.columns(len(final_output.criterion_assessments))
    for column, (name, assessment) in zip(assessment_cols, final_output.criterion_assessments.items()):
        column.metric(name.replace("_", " ").title(), assessment.status)

    left, right = st.columns(2)
    with left:
        st.markdown("**Missing information**")
        for item in final_output.missing_information:
            st.write(f"- {item.slot}: {item.reason}")
        if not final_output.missing_information:
            st.write("None")
        st.markdown("**Conflicts**")
        for item in final_output.conflicting_evidence:
            st.write(f"- {item.topic}: {item.explanation}")
        if not final_output.conflicting_evidence:
            st.write("None")
    with right:
        st.markdown("**Passage evaluations**")
        for item in final_output.passage_evaluations:
            st.write(f"- {item.evidence_id} ({item.passage_id}): {item.relevance}; slots: {', '.join(item.supported_slots) or 'none'}")

    for index, trace in enumerate(result.traces, start=1):
        st.subheader(f"Retrieval attempt {index}")
        st.caption(trace.query_text)
        dense_tab, lexical_tab, fused_tab, evidence_tab = st.tabs(["Dense", "BM25", "RRF", "Normalized evidence"])
        with dense_tab:
            st.dataframe([item.model_dump() for item in trace.dense_results], use_container_width=True)
        with lexical_tab:
            st.dataframe([item.model_dump() for item in trace.lexical_results], use_container_width=True)
        with fused_tab:
            st.dataframe([item.model_dump() for item in trace.fused_results], use_container_width=True)
        with evidence_tab:
            for item in trace.evidence:
                with st.expander(f"{item.evidence_id} · {item.passage_id} · rank {item.retrieval_rank}"):
                    st.write(item.passage_text)
                    st.caption(f"{item.source_name} · {item.source_type} · {item.source_url}")
else:
    st.info("Enter a query or choose an example, then run the pipeline.")
