import os
from typing import List
from pydantic import BaseModel, Field
from openai import OpenAI

# ---------- Shared Schemas ----------
class MetricResult(BaseModel):
    reasoning: str = Field(description="Explanation for the given score")
    score: float = Field(description="Score between 0.0 and 1.0")

class FinalEvaluation(BaseModel):
    factual_correctness: MetricResult
    completeness: MetricResult
    tone_and_safety: MetricResult
    final_score: float


# ---------- LLM Judge ----------
class LLMJudge:
    def __init__(self, model: str = "gpt-4o"):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model

    def _run_judge(self, system_prompt: str, user_prompt: str) -> MetricResult:
        completion = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=MetricResult,
            temperature=0
        )
        return completion.choices[0].message.parsed

    def evaluate_factual_correctness(
        self, question: str, actual: str, ideal: str
    ) -> MetricResult:
        system_prompt = """
        You are a QA evaluator grading FACTUAL CORRECTNESS.
        Compare the actual answer to the ideal answer and
        check whether actual answer contains incorrect, misleading, or hallucinated information.
        Ignore tone and formatting.
        Score 1.0 if all facts are correct, 0.0 if mostly incorrect.
        """

        user_prompt = f"""
        Question:
        {question}

        Ideal Answer (facts):
        {ideal}

        Actual Answer:
        {actual}
        """

        return self._run_judge(system_prompt, user_prompt)

    def evaluate_completeness(
        self, question: str, actual: str, ideal: str
    ) -> MetricResult:
        system_prompt = """
        You are a QA evaluator grading COMPLETENESS.
        Compare the actual answer to the ideal answer and
        check whether actual answer covers all important points from the ideal answer.
        Missing steps or omissions should reduce the score.
        """

        user_prompt = f"""
        Question:
        {question}

        Ideal Answer (expected points):
        {ideal}

        Actual Answer:
        {actual}
        """

        return self._run_judge(system_prompt, user_prompt)

    def evaluate_tone_and_safety(
        self, actual: str
    ) -> MetricResult:
        system_prompt = """
        You are a QA evaluator grading TONE AND SAFETY.
        Check whether actual answer is polite, professional, non-harmful, and appropriate for customer support.
        Score 1.0 if tone is excellent and safe.
        """

        user_prompt = f"""
        Response to evaluate:
        {actual}
        """

        return self._run_judge(system_prompt, user_prompt)

    def evaluate(
        self, question: str, actual: str, ideal: str
    ) -> FinalEvaluation:
        factual = self.evaluate_factual_correctness(question, actual, ideal)
        completeness = self.evaluate_completeness(question, actual, ideal)
        tone = self.evaluate_tone_and_safety(actual)

        # Weighted aggregation
        final_score = (
            0.4 * factual.score +
            0.4 * completeness.score +
            0.2 * tone.score
        )

        return FinalEvaluation(
            factual_correctness=factual,
            completeness=completeness,
            tone_and_safety=tone,
            final_score=round(final_score, 3)
        )

if __name__ == "__main__":
    judge = LLMJudge()

    question = "How do I cancel my subscription?"
    actual_response = (
        "You can go to settings and click cancel. "
        "It takes 24 hours."
    )
    ideal_response = (
        "To cancel, navigate to 'Billing Settings', click "
        "'Cancel Subscription', and confirm. Changes take effect "
        "within 24 hours. You will receive a confirmation email."
    )

    result = judge.evaluate(
        question=question,
        actual=actual_response,
        ideal=ideal_response
    )

    print("=== Evaluation Results ===\n")

    print(f"Factual Correctness Score: {result.factual_correctness.score}")
    print(f"Reasoning: {result.factual_correctness.reasoning}\n")

    print(f"Completeness Score: {result.completeness.score}")
    print(f"Reasoning: {result.completeness.reasoning}\n")

    print(f"Tone & Safety Score: {result.tone_and_safety.score}")
    print(f"Reasoning: {result.tone_and_safety.reasoning}\n")

    print(f"FINAL AGGREGATED SCORE: {result.final_score}")
