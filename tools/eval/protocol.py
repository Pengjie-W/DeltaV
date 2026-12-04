"""StructCoT and Zebra-CoT answer extraction and evaluation protocol."""

import re


BENCHMARKS = {'structcot': {'size': 1400,
               'test_file': 'structcot_test.json',
               'categories': [('Strategic Game and Planning', 'Strategy Planning'),
                              ('Spatial Perception and Embodied Planning', 'Spatial Planning'),
                              ('Logical and Abstract Reasoning', 'Logic'),
                              ('Mathematical and Algorithmic Reasoning', 'Math'),
                              ('Natural Science and Domain-Specific Reasoning', 'Science'),
                              ('Visual Search', 'Visual Search'),
                              ('Image Restoration and Jigsaw Reasoning', 'Jigsaw Restoration')]},
 'zebracot': {'size': 1000,
              'test_file': 'zebracot_test.json',
              'categories': [('2D Visual Reasoning', '2D'),
                             ('3D Visual Reasoning', '3D'),
                             ('Scientific Reasoning', 'Science'),
                             ('Visual Logic & Strategic Games', 'Strategy')]}}


EXTRACTION_TEMPLATE = """You are an expert answer extractor. Your sole task is to extract the final answer from the provided response to a given question. Do NOT judge correctness or infer missing information.

Extraction Rules:

1. Multiple-Choice Tasks: Extract ONLY the selected uppercase option letter (A, B, C, D, etc.). If the response gives the option content, map it to the corresponding letter using the question.
2. Open-Ended / Value Tasks: Extract the final requested answer only, preserving numerical values, units, and essential information.
3. Procedural Tasks: Preserve the final action sequence or plan, including essential steps and their order.
4. Conflicting Answers: Prefer the explicitly stated final conclusion over intermediate or revised answers.
5. No Valid Answer: If no clear final answer is provided, output "Z". Do not guess.

Output Constraint:
Output ONLY the extracted answer. No explanations or extra formatting.

Question: {question}
Answer: {response}"""

JUDGE_TEMPLATE = """You are an expert answer evaluator. Given a question, a standard answer, and a model answer, determine whether the model answer is consistent with the standard answer. Focus on answer correctness and semantic equivalence rather than exact wording or reasoning steps.

Evaluation Criteria:

1. **Multiple-Choice Tasks:** The predicted answer must match the correct option letter or its corresponding content.
2. **True/False Tasks:** The prediction must correspond to the same option as the standard answer. Minor wording differences are acceptable.
3. **Numerical Tasks:** Accept mathematically equivalent values, including fractions, decimals, and unit conversions. Numerical differences are Incorrect unless approximation is allowed.
4. **Procedural / Planning Tasks:** Evaluate whether the predicted plan can reasonably achieve the intended goal while respecting task constraints. Accept alternative valid approaches, different action sequences, and omitted non-essential steps. Exact matching with the reference plan is not required.
5. **Open-Ended Tasks:** Evaluate semantic consistency based on the question and standard answer. Accept reasonable paraphrases, alternative valid answers, and differences in level of detail. The prediction need not reproduce every detail of the standard answer, provided it conveys the key information and contains no material factual errors or contradictions.
6. **Invalid Answers:** Missing, ambiguous, or unanswerable predictions (including "Z") are Incorrect.

Output Format:
Correct
Incorrect

Question: {question}
Standard Answer: {standard_answer}
Model Answer: {model_answer}"""

EXTRACTION_PROMPTS = {name: EXTRACTION_TEMPLATE for name in BENCHMARKS}
JUDGE_PROMPTS = {name: JUDGE_TEMPLATE for name in BENCHMARKS}


def normalize_final_answer(answer):
    answer = answer.strip()
    match = re.fullmatch(r"([A-Z])[.、):：]", answer)
    return match.group(1) if match else answer

def extract_rules(raw):
    if not raw or not raw.strip():
        return ""
    text = raw.strip()
    answer_tags = list(re.finditer(r"<answer>\s*([\s\S]*?)\s*</answer>", text, re.IGNORECASE))
    if answer_tags:
        return normalize_final_answer(answer_tags[-1].group(1)) or None
    for pattern in (
        r"(?im)^\s*(?:\*\*)?Final\s+Answer\s*(?:\*\*)?\s*[:：]\s*(?:\*\*)?",
        r"(?im)^\s*(?:\*\*)?Answer\s*(?:\*\*)?\s*[:：]\s*(?:\*\*)?",
        r"(?i)\bFinal\s+Answer\s*[:：]\s*",
        r"(?i)\bThe\s+answer\s+is\s*[:：]?\s*",
    ):
        markers = list(re.finditer(pattern, text))
        if markers:
            return normalize_final_answer(text[markers[-1].end():]) or None
    if re.fullmatch(r"[A-Z][.、):：]?", text):
        return normalize_final_answer(text)
    boxed = list(re.finditer(r"\\boxed\s*\{", text))
    if boxed:
        start = boxed[-1].end()
        depth = 1
        for position in range(start, len(text)):
            if text[position] == "{" and (position == 0 or text[position - 1] != "\\"):
                depth += 1
            elif text[position] == "}" and (position == 0 or text[position - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    return normalize_final_answer(text[start:position]) or None
    if text.startswith("```") and text.endswith("```") and text.count("```") == 2:
        return text
    return None


def parse_verdict(text):
    normalized = text.strip().rstrip('.').strip().lower()
    return {'correct': 'Correct', 'incorrect': 'Incorrect'}.get(normalized)


def extract_by_rules(benchmark, text):
    if benchmark not in BENCHMARKS:
        raise ValueError(benchmark)
    return extract_rules(text)
