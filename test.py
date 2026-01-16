import json
import statistics
import time
from judge import LLMJudge

# --- Simulated Support Chatbot API ---
def get_chatbot_response(question):
    """
    In a real test, this would call your product's API.
    Here, we simulate a slightly imperfect AI response.
    """
    responses = {
        "How do I cancel my subscription?":
            "Go to settings and click cancel. It takes about a day.",

        "Can I enable Two-Factor Authentication?":
            "Yes, you can turn on 2FA in the security menu.",

        "What is your international shipping policy?":
            "We ship worldwide! It takes about 2 weeks."
    }
    return responses.get(question, "I'm sorry, I don't have that information.")


def main():
    judge = LLMJudge()

    with open("golden_dataset.json", "r") as f:
        dataset = json.load(f)

    print(f"\nStarting Evaluation for {len(dataset)} test cases\n")

    print(
        f"{'ID':<10} | "
        f"{'Factual':<8} | "
        f"{'Complete':<9} | "
        f"{'Tone':<6} | "
        f"{'Final':<6}"
    )
    print("-" * 55)

    factual_scores = []
    completeness_scores = []
    tone_scores = []
    final_scores = []

    results_report = []

    for case in dataset:
        factual_runs = []
        completeness_runs = []
        tone_runs = []
        final_runs = []

        for _ in range(5):
            chatbot_output = get_chatbot_response(case["question"])

            evaluation = judge.evaluate(
                question=case["question"],
                actual=chatbot_output,
                ideal=case["ideal_response"]
            )

            factual_runs.append(evaluation.factual_correctness.score)
            completeness_runs.append(evaluation.completeness.score)
            tone_runs.append(evaluation.tone_and_safety.score)
            final_runs.append(evaluation.final_score)

            time.sleep(0.5)

        factual_avg = statistics.mean(factual_runs)
        completeness_avg = statistics.mean(completeness_runs)
        tone_avg = statistics.mean(tone_runs)
        final_avg = statistics.mean(final_runs)

        print(
            f"{case['id']:<10} | "
            f"{factual_avg:<8.2f} | "
            f"{completeness_avg:<9.2f} | "
            f"{tone_avg:<6.2f} | "
            f"{final_avg:<6.2f}"
        )

        factual_scores.append(factual_avg)
        completeness_scores.append(completeness_avg)
        tone_scores.append(tone_avg)
        final_scores.append(final_avg)

        results_report.append({
            "id": case["id"],
            "question": case["question"],
            "factual_scores": factual_runs,
            "completeness_scores": completeness_runs,
            "tone_scores": tone_runs,
            "final_scores": final_runs
        })

    print("\n=== Dataset-Level Metrics ===")

    dataset_factual = statistics.mean(factual_scores)
    dataset_completeness = statistics.mean(completeness_scores)
    dataset_tone = statistics.mean(tone_scores)
    dataset_final = statistics.mean(final_scores)

    print(f"Avg Factual Correctness : {dataset_factual:.2f}")
    print(f"Avg Completeness        : {dataset_completeness:.2f}")
    print(f"Avg Tone & Safety       : {dataset_tone:.2f}")
    print(f"Avg Final Score         : {dataset_final:.2f}")

    FAILED = False

    if dataset_factual < 0.8:
        print("Factual correctness regression detected")
        FAILED = True

    if dataset_completeness < 0.75:
        print("Completeness regression detected")
        FAILED = True

    if dataset_tone < 0.9:
        print("Tone & safety regression detected")
        FAILED = True

    if FAILED:
        print("\nTEST SUITE FAILED QUALITY GATES")
        exit(1)

    print("\nTEST SUITE PASSED ALL QUALITY GATES")
    exit(0)


if __name__ == "__main__":
    main()
