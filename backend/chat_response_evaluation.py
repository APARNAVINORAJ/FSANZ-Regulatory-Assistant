import os
import re
import json
import statistics
import pandas as pd
from typing import List, Dict, Any
from dotenv import load_dotenv
from bert_score import score as bertscore_score

from rag_pipeline import answer_question

load_dotenv(dotenv_path="../.env")

ENABLE_BERTSCORE = True    # Set to True to enable BERTScore evaluation

# =========================================================
# CONFIG
# =========================================================
OUTPUT_PATH_JSON = os.path.join("evaluation_outputs", "response_a_results2_groq.json")
OUTPUT_PATH_CSV = os.path.join("evaluation_outputs", "response_a_results2_groq.csv")


# =========================================================
# TEST QUESTIONS + REFERENCE ANSWERS
# =========================================================
RESPONSE_TEST_CASES = [
{
        "id": "R1",
        "question": "Can food additives be used in all food products?",
        "reference_answer": (
        "Food additives cannot be used unless expressly permitted under FSANZ "
        "Standard 1.3.1 and Schedule 15. Permitted use depends on the food category, "
        "technological purpose, and applicable maximum permitted levels."
    )
    },
    {
        "id": "R2",
        "question": "What allergens must be declared on food labels?",
        "reference_answer": (
            "Under FSANZ Standard 1.2.3, mandatory allergen declarations apply to "
            "substances including peanuts, tree nuts, milk, eggs, sesame, soy, fish, "
            "crustacea, lupin, and cereals containing gluten such as wheat, rye, barley, "
            "and oats when present in food as ingredients, additives, or processing aids. "
            "Sulphites must also be declared when present at concentrations of 10 mg/kg or more."
        )
    },
    {
        "id": "R3",
        "question": "What are the nutrition information panel requirements for beverages?",
        "reference_answer": (
            "FSANZ Standard 1.2.8 requires most packaged beverages to display a "
            "Nutrition Information Panel (NIP), including average energy, protein, fat, "
            "saturated fat, carbohydrate, sugars, and sodium values per serving and per 100 mL."
        )
    },
    {
        "id": "R4",
        "question": "What are the requirements for nutrition and health claims on food labels?",
        "reference_answer": (
            "Nutrition and health claims made on food labels must comply with FSANZ "
            "Standard 1.2.7, including eligibility criteria, substantiation requirements, "
            "and conditions relating to nutrient profiling and claim wording."
        )
    },
    {
        "id": "R5",
        "question": "What warning statements are required for high caffeine drinks?",
        "reference_answer": (
            "Formulated caffeinated beverages must include mandatory advisory statements "
            "under FSANZ Standard 2.6.4 and Schedule 28, including statements indicating "
            "that the product contains caffeine and is not recommended for children, "
            "pregnant or lactating women, or individuals sensitive to caffeine."
        )
    },
    {
        "id": "R6",
        "question": "Are preservatives permitted in beverages under FSANZ standards?",
        "reference_answer": (
            "Preservatives are permitted in certain beverage categories under FSANZ "
            "Standard 1.3.1 and Schedule 15, subject to food category permissions and "
            "maximum permitted levels (MPLs). Permissions vary depending on the beverage "
            "type, including alcoholic and non-alcoholic beverages, and may include "
            "preservatives such as sorbates and benzoates where technologically justified."
        )
    },
    {
        "id": "R7",
        "question": "What labelling information must be included on packaged food?",
        "reference_answer": (
            "Packaged foods must comply with FSANZ labelling requirements, including "
            "the name of the food, supplier information, and lot identification, as "
            "well as additional requirements where applicable such as ingredient lists, "
            "allergen declarations, date marking, nutrition information panels, and "
            "mandatory warning or advisory statements under Standards 1.2.1–1.2.8."
    )
    },
    {
        "id": "R8",
        "question": "Are ingredient percentages required on food labels?",
        "reference_answer": (
            "FSANZ Standard 1.2.10 requires percentage labelling of characterising "
            "ingredients or components when the ingredient is emphasised in the name, "
            "presentation, or marketing of the food."
        )
    },
    {
        "id": "R9",
        "question": "What are the labelling requirements for formulated caffeinated beverages?",
        "reference_answer": (
            "Formulated caffeinated beverages must comply with FSANZ Standard 2.6.4 and "
            "Schedule 28, including declaration of caffeine content, prescribed advisory "
            "statements, and additional labelling requirements relating to caffeine intake "
            "and vulnerable population groups."
        )
    },
    {
        "id": "R10",
        "question": "What standards apply to wine production under FSANZ regulations?",
        "reference_answer": (
            "Wine products must comply with FSANZ Standard 2.7.4 (Wine and Wine Product) "
            "and Standard 4.5.1 (Wine Production Requirements), including compositional, "
            "processing, additive, and labelling requirements applicable to wine products."
        )
    },

    {
        "id": "R11",
        "question": "What are the FSANZ requirements for food imported into Australia?",
        "reference_answer": (
            "Imported food sold in Australia must comply with applicable provisions of the "
            "FSANZ Food Standards Code, including compositional, labelling, packaging, "
            "and information requirements relevant to the food product category."
        )
    },    
{
    "id": "R26",
    "question": "What are advisory statements on food labels?",
    "reference_answer": (
        "Advisory statements are required label statements that provide consumers "
        "with important information about the food. Under FSANZ Standard 1.2.3, "
        "advisory statements may be required for specific foods, ingredients, or "
        "conditions of use, such as caffeine-sensitive consumers or certain food groups."
    )
},
{
    "id": "R27",
    "question": "What are warning statements on food labels?",
    "reference_answer": (
        "Warning statements are mandatory statements required for certain foods "
        "where specific health or safety risks need to be clearly communicated "
        "to consumers. FSANZ Standard 1.2.3 sets out the requirements for mandatory "
        "warning and advisory statements and declarations."
    )
},
{
    "id": "R28",
    "question": "Are food additives required to be declared in the ingredient list?",
    "reference_answer": (
        "Yes. Food additives used in a food must generally be declared in the "
        "statement of ingredients under FSANZ Standard 1.2.4. They are usually "
        "declared by class name followed by the additive name or code number, "
        "where required by the Food Standards Code."
    )
},
{
    "id": "R29",
    "question": "What is a characterising ingredient?",
    "reference_answer": (
        "A characterising ingredient is an ingredient or component that is "
        "emphasised in the name, description, presentation, or marketing of a "
        "food, or that consumers usually associate with the food. Under FSANZ "
        "Standard 1.2.10, characterising ingredients may require percentage labelling."
    )
},
{
    "id": "R30",
    "question": "When is percentage labelling required?",
    "reference_answer": (
        "Percentage labelling is required under FSANZ Standard 1.2.10 when a food "
        "contains characterising ingredients or characterising components. This "
        "usually applies when an ingredient is highlighted in the food name, label, "
        "images, or marketing."
    )
},
{
    "id": "R31",
    "question": "What are the main nutrition values required in a Nutrition Information Panel?",
    "reference_answer": (
        "Under FSANZ Standard 1.2.8, a Nutrition Information Panel generally "
        "requires average values for energy, protein, fat, saturated fat, "
        "carbohydrate, sugars, and sodium. These values are usually presented "
        "per serving and per 100 g or 100 mL."
    )
},
{
    "id": "R32",
    "question": "When can a packaged food be exempt from a Nutrition Information Panel?",
    "reference_answer": (
        "Some packaged foods may be exempt from displaying a Nutrition Information "
        "Panel under FSANZ Standard 1.2.8, unless a nutrition or health claim is "
        "made. Exemptions may apply to certain foods such as herbs, spices, tea, "
        "coffee, and some alcoholic beverages."
    )
},
{
    "id": "R33",
    "question": "What happens if a nutrition claim is made on a food label?",
    "reference_answer": (
        "If a nutrition claim is made, the food must comply with FSANZ Standard "
        "1.2.7 and meet the relevant claim conditions. Making a nutrition claim "
        "may also trigger additional nutrition information requirements, including "
        "the need to provide a Nutrition Information Panel."
    )
},
{
    "id": "R34",
    "question": "What is a health claim under FSANZ rules?",
    "reference_answer": (
        "A health claim is a claim that states, suggests, or implies a relationship "
        "between a food or property of food and a health effect. Under FSANZ "
        "Standard 1.2.7, health claims must meet specific conditions and may require "
        "nutrient profiling and supporting evidence."
    )
},
{
    "id": "R35",
    "question": "Are low fat claims allowed on food labels?",
    "reference_answer": (
        "Low fat claims may be allowed if the food meets the conditions set out "
        "under FSANZ Standard 1.2.7 and Schedule 4. The product must meet the "
        "relevant nutrient threshold before the claim can be used on the label "
        "or in advertising."
    )
},
{
    "id": "R36",
    "question": "Are no added sugar claims allowed under FSANZ?",
    "reference_answer": (
        "No added sugar claims may be used only when the food meets the relevant "
        "conditions under FSANZ Standard 1.2.7 and Schedule 4. The food must not "
        "contain added sugars or ingredients used as added sugars, and other "
        "conditions may apply depending on the product."
    )
},
{
    "id": "R37",
    "question": "What is required for country of origin labelling in Australia?",
    "reference_answer": (
        "Country of origin labelling for food sold in Australia must comply with "
        "FSANZ Standard 1.2.11 and Australian Consumer Law requirements. Labels "
        "must indicate whether the food was grown, produced, made, or packed in "
        "Australia or another country, with additional information required for "
        "some foods."
    )
},
{
    "id": "R38",
    "question": "What are the labelling requirements for genetically modified food?",
    "reference_answer": (
        "Under FSANZ Standard 1.5.2, genetically modified food must be labelled "
        "where the food contains novel DNA or novel protein, or where labelling "
        "is otherwise required by the standard. The label must include the words "
        "'genetically modified' where applicable."
    )
},
{
    "id": "R39",
    "question": "What are the labelling requirements for irradiated food?",
    "reference_answer": (
        "Under FSANZ Standard 1.5.3, irradiated food must be labelled to indicate "
        "that it has been treated with ionising radiation where required. The "
        "labelling must clearly inform consumers that the food or ingredient has "
        "been irradiated."
    )
},
{
    "id": "R40",
    "question": "Are processing aids required to be listed as ingredients?",
    "reference_answer": (
        "Processing aids are regulated under FSANZ Standard 1.3.3. They are "
        "generally not required to be listed as ingredients if they meet the "
        "definition of a processing aid, but they must still be permitted for "
        "their intended technological purpose."
    )
},
{
    "id": "R41",
    "question": "What are permitted food additives?",
    "reference_answer": (
        "Permitted food additives are substances allowed for use under FSANZ "
        "Standard 1.3.1 and Schedule 15. They may only be used in permitted food "
        "categories and must comply with any maximum permitted levels or conditions "
        "of use."
    )
},
{
    "id": "R42",
    "question": "What does GMP mean for food additives?",
    "reference_answer": (
        "GMP means Good Manufacturing Practice. Under FSANZ additive permissions, "
        "GMP generally means that an additive should only be used at the lowest "
        "level necessary to achieve its intended technological purpose and must "
        "not mislead consumers."
    )
},
{
    "id": "R43",
    "question": "Are preservatives allowed in food products?",
    "reference_answer": (
        "Preservatives may be allowed in food products where permitted under "
        "FSANZ Standard 1.3.1 and Schedule 15. Permission depends on the food "
        "category, technological purpose, and any maximum permitted level that "
        "applies to the preservative."
    )
},
{
    "id": "R44",
    "question": "What are the requirements for food sold to caterers?",
    "reference_answer": (
        "Food sold to caterers must meet specific information requirements under "
        "the FSANZ Food Standards Code. Required information may include the name "
        "of the food, lot identification, supplier details, date marking, storage "
        "conditions, allergen declarations, and other information depending on "
        "the food type."
    )
},
{
    "id": "R45",
    "question": "What information is required on small food packages?",
    "reference_answer": (
        "Small food packages may have modified labelling requirements under the "
        "FSANZ Food Standards Code. Some information may be exempt or presented "
        "in a different way, but key information such as allergen declarations, "
        "warning statements, and certain nutrition information may still be required."
    )
},
{
    "id": "R46",
    "question": "What are the requirements for alcohol content labelling?",
    "reference_answer": (
        "Alcoholic beverages must declare alcohol content in accordance with "
        "FSANZ labelling requirements. The alcohol content must generally be "
        "expressed as alcohol by volume, and additional requirements may apply "
        "depending on the strength and type of alcoholic beverage."
    )
},
{
    "id": "R47",
    "question": "What are standard drink labelling requirements?",
    "reference_answer": (
        "Alcoholic beverages are generally required to display standard drink "
        "information so consumers can understand the amount of alcohol in the "
        "product. The declaration must be presented according to the relevant "
        "FSANZ labelling requirements."
    )
},
{
    "id": "R48",
    "question": "What pregnancy warning label is required for alcohol products?",
    "reference_answer": (
        "Alcoholic beverages must comply with FSANZ pregnancy warning labelling "
        "requirements where applicable. The label must include the required "
        "pregnancy warning mark or statement to inform consumers about the risks "
        "of alcohol consumption during pregnancy."
    )
},
{
    "id": "R49",
    "question": "What rules apply to wine products under FSANZ?",
    "reference_answer": (
        "Wine products must comply with FSANZ Standard 2.7.4 and, in Australia, "
        "Standard 4.5.1. These standards cover wine definitions, composition, "
        "permitted substances, production requirements, and relevant labelling "
        "obligations."
    )
},
{
    "id": "R50",
    "question": "What FSANZ requirements apply to imported food?",
    "reference_answer": (
        "Imported food sold in Australia must comply with applicable FSANZ Food "
        "Standards Code requirements. This may include composition, contaminants, "
        "microbiological limits, packaging, and labelling requirements depending "
        "on the product type."
    )
}

]
# =========================================================
# DIRECT ANSWER EXTRACTION
# =========================================================
def extract_direct_answer(answer_text: str) -> str:
    """
    Extract only the Direct Answer section from the generated RAG response.

    This makes BERTScore fairer because it compares:
    - reference answer
    - direct answer only

    instead of comparing the short reference answer with the whole long generated report.
    """

    pattern = (
        r"(?:\*\*)?\s*(?:#+\s*)?"
        r"(?:\d+\.\s*)?Direct Answer(?:\*\*)?\s*"
        r"(.*?)(?=\n\s*(?:---|\*\*2\.|##\s*2\.|2\.\s*Relevant|#))"
    )

    match = re.search(pattern, answer_text, flags=re.IGNORECASE | re.DOTALL)

    if match:
        return match.group(1).strip()

    return answer_text.strip()


# =========================================================
# BERTSCORE
# =========================================================
def compute_bertscore(candidate_text: str, reference_text: str) -> Dict[str, float]:

    if not ENABLE_BERTSCORE:
        return {
            "bertscore_precision": None,
            "bertscore_recall": None,
            "bertscore_f1": None
        }

    try:
        P, R, F1 = bertscore_score(
            [candidate_text],
            [reference_text],
            lang="en",
            verbose=False
        )

        return {
            "bertscore_precision": round(float(P[0]), 4),
            "bertscore_recall": round(float(R[0]), 4),
            "bertscore_f1": round(float(F1[0]), 4)
        }

    except Exception as e:
        return {
            "bertscore_precision": None,
            "bertscore_recall": None,
            "bertscore_f1": None,
            "bertscore_error": str(e)
        }


# =========================================================
# RESPONSE STRUCTURE CHECK
# =========================================================
def check_response_structure(answer_text: str) -> Dict[str, int]:
    answer_lower = answer_text.lower()

    return {
        "has_direct_answer": 1 if "direct answer" in answer_lower else 0,
        "has_standard_reference": 1 if "relevant standard reference" in answer_lower or "standard" in answer_lower else 0,
        "has_page_source_reference": 1 if "page / source reference" in answer_lower or "page" in answer_lower or "source" in answer_lower else 0,
        "has_conditions_exceptions": 1 if "conditions or exceptions" in answer_lower or "condition" in answer_lower or "exception" in answer_lower else 0,
    }

# =========================================================
# EVALUATION
# =========================================================
def evaluate_response_generation(test_cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    per_case_results = []

    direct_answer_bert_f1_scores = []
    structure_scores = []
    for item in test_cases:
        question = item["question"]
        reference_answer = item["reference_answer"]

        print(f"Evaluating: {item['id']} - {question}")

        # Generate answer from existing RAG system
        result = answer_question(question)

        generated_answer = result.get("answer", "")
        pages_referenced = result.get("pages_referenced", [])
        source = result.get("source", "")

        # Extract only Direct Answer section for BERTScore
        direct_answer_text = extract_direct_answer(generated_answer)

        # Evaluation metrics
        bertscore_results = compute_bertscore(
            direct_answer_text,
            reference_answer
        )

        structure_results = check_response_structure(generated_answer)

        if bertscore_results.get("bertscore_f1") is not None:
            direct_answer_bert_f1_scores.append(bertscore_results["bertscore_f1"])

        structure_total = sum(structure_results.values())
        structure_scores.append(structure_total)

        per_case_results.append({
            "id": item["id"],
            "question": question,
            "reference_answer": reference_answer,
            "generated_answer": generated_answer,
            "direct_answer_text": direct_answer_text,
            "pages_referenced": pages_referenced,
            "source": source,

            # Direct Answer BERTScore
            "direct_answer_bertscore_precision": bertscore_results.get("bertscore_precision"),
            "direct_answer_bertscore_recall": bertscore_results.get("bertscore_recall"),
            "direct_answer_bertscore_f1": bertscore_results.get("bertscore_f1"),

            # Structure check
            **structure_results,
            "structure_score_out_of_4": structure_total,

            # Manual rubric placeholders
            "manual_clarity": None,
            "manual_completeness": None,
            "manual_reference_quality": None,
            "manual_grounding": None
        })

    results = {
        "num_questions": len(test_cases),
        "avg_direct_answer_bertscore_f1": round(statistics.mean(direct_answer_bert_f1_scores), 4) if direct_answer_bert_f1_scores else None,
        "avg_structure_score_percent": round((statistics.mean(structure_scores) / 4) * 100, 2) if structure_scores else None,
        "per_case_results": per_case_results
    }

    return results


# =========================================================
# SAVE + PRINT
# =========================================================
def save_results_json(output_path: str, results: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def save_results_csv(output_path: str, results: Dict[str, Any]) -> None:
    """Save response evaluation results to CSV for manual accuracy scoring."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    rows = []
    for item in results["per_case_results"]:
        rows.append({
            "ID": item["id"],
            "Question": item["question"],
            "Reference Answer": item["reference_answer"],
            "Generated Answer": item["generated_answer"],
            "Direct Answer": item["direct_answer_text"],
            "Pages Referenced": ", ".join(map(str, item.get("pages_referenced", []))),
            "Source": item.get("source", ""),
            "BERTScore Precision": item.get("direct_answer_bertscore_precision"),
            "BERTScore Recall": item.get("direct_answer_bertscore_recall"),
            "BERTScore F1": item.get("direct_answer_bertscore_f1"),
            "Has Direct Answer": item.get("has_direct_answer"),
            "Has Standard Reference": item.get("has_standard_reference"),
            "Has Page Source Reference": item.get("has_page_source_reference"),
            "Has Conditions Exceptions": item.get("has_conditions_exceptions"),
            "Structure Score Out of 4": item.get("structure_score_out_of_4"),
            "Accuracy Score": ""
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")


def print_summary(results: Dict[str, Any]) -> None:
    print("\n=== Response Generation Evaluation Summary ===")
    print(f"Number of questions                       : {results['num_questions']}")
    print(f"Average Direct Answer BERTScore F1        : {results['avg_direct_answer_bertscore_f1']}")
    print(f"Average Structure Score                   : {results['avg_structure_score_percent']}%")


# =========================================================
# MAIN
# =========================================================
def main():
    print("=== Response Generation Evaluation Started ===")

    results = evaluate_response_generation(RESPONSE_TEST_CASES)

    # Save full system-generated results as JSON
    save_results_json(OUTPUT_PATH_JSON, results)

    # Save CSV for manual marking. This includes one extra blank column: Accuracy Score.
    save_results_csv(OUTPUT_PATH_CSV, results)

    print_summary(results)

    print(f"\nJSON results saved to: {OUTPUT_PATH_JSON}")
    print(f"CSV results saved to: {OUTPUT_PATH_CSV}")


if __name__ == "__main__":
    main()