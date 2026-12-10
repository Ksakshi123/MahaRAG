import argparse
import json
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.pipeline.factory import build_pipeline


def serialize_result(result) -> dict:
    return {
        "query": result.query.model_dump(),
        "final_decision": result.final_decision,
        "answer": result.answer,
        "abstention_reason": result.abstention_reason,
        "traces": [
            {
                "query": trace.query_text,
                "dense_results": [item.model_dump() for item in trace.dense_results],
                "lexical_results": [item.model_dump() for item in trace.lexical_results],
                "fused_results": [item.model_dump() for item in trace.fused_results],
                "evidence": [item.model_dump() for item in trace.evidence],
            }
            for trace in result.traces
        ],
        "critic_outputs": [item.model_dump() for item in result.critic_outputs],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the evidence verification Critic Agent prototype")
    parser.add_argument("query", nargs="?", help="User query")
    parser.add_argument("--json", action="store_true", help="Print structured JSON output")
    parser.add_argument("--scenario", choices=["complete", "incomplete", "irrelevant", "conflict", "cross_lingual", "kusum", "pm_shri", "poshan", "marathi"], help="Run a predefined demonstration scenario")
    args = parser.parse_args()

    scenarios = {
        "complete": "What is the eligibility and financial assistance under PM-KISAN?",
        "incomplete": "What are the eligibility, premium, and application process for PMFBY crop insurance?",
        "irrelevant": "What are the best football tactics for a school team?",
        "conflict": "What is the Kisan Credit Card short-term loan limit and interest rate?",
        "cross_lingual": "पीएम-किसान योजना के तहत पात्रता और वित्तीय सहायता क्या है?",
        "kusum": "What subsidy and eligibility apply to standalone solar agriculture pumps under PM-KUSUM?",
        "pm_shri": "What is the objective, eligibility, and funding pattern of PM SHRI schools?",
        "poshan": "What nutrition norms and beneficiaries apply under PM POSHAN?",
        "marathi": "पीएम कुसुम योजनेखाली सौर पंप साठी सबसिडी आणि पात्रता काय आहे?",
    }
    query = args.scenario and scenarios[args.scenario] or args.query
    if not query:
        parser.error("provide a query or --scenario")

    result = build_pipeline().run(query)
    if args.json:
        print(json.dumps(serialize_result(result), ensure_ascii=False, indent=2))
    else:
        print(f"Query: {query}")
        print(f"Detected language: {result.query.detected_language}")
        print(f"Detected state: {result.query.detected_state or 'Not identified'}")
        print(f"Scheme: {result.query.scheme_name}")
        print(f"Required slots: {[slot.name for slot in result.query.required_slots]}")
        for index, trace in enumerate(result.traces, start=1):
            print(f"\nRetrieval attempt {index}: {trace.query_text}")
            print("Top fused evidence:", [(item.passage_id, round(item.fused_score, 6)) for item in trace.fused_results[:5]])
        print(f"\nFinal decision: {result.final_decision}")
        for output in result.critic_outputs:
            print(f"Critic decision: {output.decision} - {output.justification}")
            if output.missing_information:
                print("Missing:", [item.slot for item in output.missing_information])
            if output.conflicting_evidence:
                print("Conflicts:", [item.topic for item in output.conflicting_evidence])
            if output.repair_instruction:
                print("Repair instruction:", output.repair_instruction)
        if result.answer:
            print("\nAnswer:\n" + result.answer)
        if result.abstention_reason:
            print("\nAbstention:", result.abstention_reason)


if __name__ == "__main__":
    main()
