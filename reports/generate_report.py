"""
Academic report generator.

Produces a comprehensive Word document covering all project sections
required for the university Data Science and Applications course.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Generates the final academic report as a .docx file.

    Sections:
        Title Page, Abstract, Introduction, Problem Statement,
        Objectives, Literature Review, Dataset, Preprocessing,
        FP-Growth, Closed/Maximal Patterns, GPT-2, K-Means,
        Experimental Setup, Metrics, Results, Discussion,
        Applications, Limitations, Future Work, Conclusion, References.
    """

    def __init__(self, output_path: Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        dataset_stats: Dict,
        pattern_stats: Dict,
        classification_results: Dict,
        clustering_results: Dict,
    ) -> Path:
        """
        Build and save the complete report document.

        Args:
            dataset_stats:         Record counts, disease distribution, etc.
            pattern_stats:         FP-Growth pattern counts and top patterns.
            classification_results: GPT-2 evaluation metrics.
            clustering_results:    K-Means cluster summaries.

        Returns:
            Path to the saved .docx file.
        """
        from docx import Document
        from docx.shared import Inches, Pt
        from docx.enum.text import WD_ALIGN_PARAGRAPH

        doc = Document()

        # ----------------------------------------------------------------
        # 1. Title Page
        # ----------------------------------------------------------------
        title = doc.add_heading(
            "Healthcare Symptom and Disease Analysis System", level=0
        )
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER

        subtitle = doc.add_paragraph(
            "A Data Science and Applications Course Project\n"
            "Pattern Mining · Text Classification · Cluster Analysis"
        )
        subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

        date_para = doc.add_paragraph(
            f"Date: {datetime.now().strftime('%B %d, %Y')}"
        )
        date_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_page_break()

        # ----------------------------------------------------------------
        # 2. Abstract
        # ----------------------------------------------------------------
        doc.add_heading("Abstract", level=1)
        doc.add_paragraph(
            "This project presents a comprehensive Healthcare Symptom and Disease "
            "Analysis System that integrates three core data mining and machine "
            "learning techniques: FP-Growth pattern mining, GPT-2 text classification, "
            "and K-Means cluster analysis. The system processes a dataset of "
            f"{dataset_stats.get('total_patients', 'N/A')} patient records spanning "
            f"{dataset_stats.get('num_diseases', 10)} disease categories and "
            f"{dataset_stats.get('num_symptoms', 30)}+ symptom features. "
            "FP-Growth discovers frequent, closed, and maximal symptom combinations "
            "without external mining libraries. A fine-tuned DistilGPT-2 model "
            f"achieves {classification_results.get('accuracy', 0)*100:.1f}% classification "
            f"accuracy with macro F1 of {classification_results.get('macro_f1', 0):.4f}. "
            f"Pure-Python K-Means clustering groups patients into "
            f"{clustering_results.get('num_clusters', 5)} clinically interpretable "
            "symptom profiles. Results demonstrate the system's utility for "
            "healthcare practitioners analyzing symptom patterns and disease trends."
        )

        # ----------------------------------------------------------------
        # 3. Introduction
        # ----------------------------------------------------------------
        doc.add_heading("1. Introduction", level=1)
        doc.add_paragraph(
            "Healthcare systems generate vast amounts of patient data daily, "
            "including symptom descriptions, diagnostic labels, and vital signs. "
            "Extracting actionable insights from this data requires sophisticated "
            "data mining and machine learning techniques. This project develops "
            "an integrated analysis system that combines association rule mining, "
            "natural language processing, and unsupervised clustering to support "
            "clinical decision-making."
        )
        doc.add_paragraph(
            "The system addresses three fundamental questions in healthcare analytics: "
            "(1) Which symptom combinations occur most frequently together? "
            "(2) Can free-text symptom descriptions be automatically classified "
            "into disease categories? "
            "(3) Can patients be grouped into meaningful clusters based on "
            "similar symptom profiles?"
        )

        # ----------------------------------------------------------------
        # 4. Problem Statement
        # ----------------------------------------------------------------
        doc.add_heading("2. Problem Statement", level=1)
        doc.add_paragraph(
            "Healthcare practitioners face challenges in identifying disease patterns "
            "from unstructured symptom data. Manual analysis of thousands of patient "
            "records is time-consuming and error-prone. There is a need for automated "
            "systems that can: discover co-occurring symptom patterns, classify "
            "diseases from natural language descriptions, and identify patient "
            "groups with similar health profiles."
        )

        # ----------------------------------------------------------------
        # 5. Project Objectives
        # ----------------------------------------------------------------
        doc.add_heading("3. Project Objectives", level=1)
        objectives = [
            "Implement FP-Growth algorithm from scratch for frequent symptom pattern mining.",
            "Discover closed and maximal frequent patterns from symptom transactions.",
            "Fine-tune GPT-2 for multi-class disease classification from symptom text.",
            "Implement K-Means clustering in pure Python without external ML libraries.",
            "Generate comprehensive visualizations and evaluation metrics.",
            "Produce an integrated pipeline with reproducible experiments.",
        ]
        for obj in objectives:
            doc.add_paragraph(obj, style="List Bullet")

        # ----------------------------------------------------------------
        # 6. Literature Review
        # ----------------------------------------------------------------
        doc.add_heading("4. Literature Review", level=1)
        doc.add_paragraph(
            "FP-Growth (Han et al., 2000) is a divide-and-conquer algorithm that "
            "compresses transaction databases into FP-Trees, avoiding costly "
            "candidate generation. Closed pattern mining (Pasquier et al., 1999) "
            "provides lossless compression of frequent patterns. GPT-2 (Radford et al., 2019) "
            "demonstrates strong transfer learning capabilities for text classification "
            "when fine-tuned on domain-specific data. K-Means (MacQueen, 1967) remains "
            "a foundational clustering algorithm due to its simplicity and interpretability."
        )

        # ----------------------------------------------------------------
        # 7. Dataset Description
        # ----------------------------------------------------------------
        doc.add_heading("5. Dataset Description", level=1)
        doc.add_paragraph(
            f"The dataset contains {dataset_stats.get('total_patients', 'N/A')} synthetic "
            "patient records generated to simulate realistic symptom-disease relationships. "
            "Each record includes Patient_ID, Age, Gender, Symptoms_Text (free-text "
            "description), Disease_Label, Blood_Pressure, Sugar_Level, and binary "
            "indicator columns for 35 symptoms."
        )
        doc.add_paragraph("Disease classes:")
        for disease in dataset_stats.get("diseases", []):
            doc.add_paragraph(disease, style="List Bullet")

        # ----------------------------------------------------------------
        # 8. Data Preprocessing
        # ----------------------------------------------------------------
        doc.add_heading("6. Data Preprocessing", level=1)
        doc.add_paragraph(
            "Preprocessing steps include: (1) CSV loading and validation, "
            "(2) text normalization (lowercase, punctuation removal), "
            "(3) symptom transaction extraction for FP-Growth, "
            "(4) feature vector construction for K-Means (binary symptoms + "
            "normalized vitals), and (5) train/test splitting for classification."
        )

        # ----------------------------------------------------------------
        # 9. FP-Growth Methodology
        # ----------------------------------------------------------------
        doc.add_heading("7. FP-Growth Methodology", level=1)
        doc.add_paragraph(
            "The FP-Growth implementation follows these steps:\n"
            "1. First database scan: count item frequencies, filter by min_support.\n"
            "2. Second database scan: insert frequent items into FP-Tree sorted by frequency.\n"
            "3. Header table: maintain node-link chains for each frequent item.\n"
            "4. Recursive mining: for each item, build conditional pattern base, "
            "construct conditional FP-Tree, and mine recursively.\n"
            "5. Single-path optimization: enumerate all subset combinations efficiently."
        )
        doc.add_paragraph(
            f"Results: {pattern_stats.get('num_frequent', 0)} frequent patterns, "
            f"minimum support = {pattern_stats.get('min_support', 'N/A')}."
        )

        # ----------------------------------------------------------------
        # 10. Closed Pattern Mining
        # ----------------------------------------------------------------
        doc.add_heading("8. Closed Pattern Mining", level=1)
        doc.add_paragraph(
            "A pattern X is closed if no super-pattern Y ⊃ X exists with the same "
            "support. Closed patterns provide a compact representation without "
            "losing support information. The algorithm checks each frequent pattern "
            "against all co-support patterns for proper supersets."
        )
        doc.add_paragraph(
            f"Found {pattern_stats.get('num_closed', 0)} closed frequent patterns."
        )

        # ----------------------------------------------------------------
        # 11. Maximal Pattern Mining
        # ----------------------------------------------------------------
        doc.add_heading("9. Maximal Pattern Mining", level=1)
        doc.add_paragraph(
            "A pattern X is maximal if no super-pattern of X is frequent. Maximal "
            "patterns represent the longest frequent sequences and provide the most "
            "compact representation, though sub-pattern information is lost."
        )
        doc.add_paragraph(
            f"Found {pattern_stats.get('num_maximal', 0)} maximal frequent patterns."
        )

        # ----------------------------------------------------------------
        # 12. GPT-2 Classification
        # ----------------------------------------------------------------
        doc.add_heading("10. GPT-2 Classification Methodology", level=1)
        doc.add_paragraph(
            "DistilGPT-2 is fine-tuned for sequence classification with a linear "
            "head on top of the final hidden state. Training uses AdamW optimizer "
            "with learning rate 5e-5, batch size 8, and 3 epochs. Text is "
            "tokenized with the GPT-2 byte-pair encoding tokenizer, truncated "
            "to 128 tokens."
        )

        # ----------------------------------------------------------------
        # 13. K-Means Methodology
        # ----------------------------------------------------------------
        doc.add_heading("11. K-Means Clustering Methodology", level=1)
        doc.add_paragraph(
            "K-Means is implemented entirely in pure Python using only lists, "
            "tuples, dictionaries, and math operations. The algorithm:\n"
            "1. Initializes k centroids by random sampling.\n"
            "2. Assigns each point to nearest centroid (Euclidean distance).\n"
            "3. Tie-breaking: smallest cluster index wins equidistant assignments.\n"
            "4. Updates centroids as mean of assigned points.\n"
            "5. Repeats until centroid movement < tolerance or max iterations."
        )

        # ----------------------------------------------------------------
        # 14. Experimental Setup
        # ----------------------------------------------------------------
        doc.add_heading("12. Experimental Setup", level=1)
        doc.add_paragraph(
            "All experiments use random seed 42 for reproducibility. "
            "FP-Growth minimum support: 5% of transactions. "
            "GPT-2: 80/20 train-test split, 3 epochs. "
            "K-Means: k=5, max 100 iterations, tolerance=1e-4."
        )

        # ----------------------------------------------------------------
        # 15. Evaluation Metrics
        # ----------------------------------------------------------------
        doc.add_heading("13. Evaluation Metrics", level=1)
        doc.add_paragraph(
            "Classification metrics: Accuracy, Precision, Recall, F1 Score (macro-averaged), "
            "Confusion Matrix. "
            "Pattern mining: Support count, pattern frequency tables. "
            "Clustering: Cluster sizes, centroid values, convergence iterations."
        )

        # ----------------------------------------------------------------
        # 16. Results and Analysis
        # ----------------------------------------------------------------
        doc.add_heading("14. Results and Analysis", level=1)

        doc.add_heading("14.1 Pattern Mining Results", level=2)
        top_patterns = pattern_stats.get("top_patterns", [])
        if top_patterns:
            table = doc.add_table(rows=1, cols=2)
            table.style = "Table Grid"
            hdr = table.rows[0].cells
            hdr[0].text = "Support"
            hdr[1].text = "Pattern"
            for support, items in top_patterns[:10]:
                row = table.add_row().cells
                row[0].text = str(support)
                row[1].text = " ".join(items)

        doc.add_heading("14.2 Classification Results", level=2)
        doc.add_paragraph(
            f"Accuracy: {classification_results.get('accuracy', 0):.4f}\n"
            f"Macro Precision: {classification_results.get('macro_precision', 0):.4f}\n"
            f"Macro Recall: {classification_results.get('macro_recall', 0):.4f}\n"
            f"Macro F1: {classification_results.get('macro_f1', 0):.4f}"
        )

        doc.add_heading("14.3 Clustering Results", level=2)
        for cluster_id, info in clustering_results.get("interpretations", {}).items():
            doc.add_paragraph(
                f"Cluster {cluster_id} — {info.get('label', '')}: "
                f"{info.get('size', 0)} patients. "
                f"Dominant features: {', '.join(info.get('dominant_features', []))}"
            )

        # ----------------------------------------------------------------
        # 17. Discussion
        # ----------------------------------------------------------------
        doc.add_heading("15. Discussion", level=1)
        doc.add_paragraph(
            "The integrated system successfully demonstrates three complementary "
            "analytical approaches. FP-Growth reveals clinically meaningful symptom "
            "co-occurrences (e.g., fever + headache + chills for Malaria). "
            "GPT-2 classification leverages contextual language understanding to "
            "map free-text descriptions to disease labels. K-Means identifies "
            "natural patient groupings that align with disease categories."
        )

        # ----------------------------------------------------------------
        # 18. Applications in Healthcare
        # ----------------------------------------------------------------
        doc.add_heading("16. Applications in Healthcare", level=1)
        applications = [
            "Early disease detection through symptom pattern recognition.",
            "Clinical decision support for differential diagnosis.",
            "Population health monitoring and disease trend analysis.",
            "Patient triage and resource allocation optimization.",
            "Medical education and case study generation.",
        ]
        for app in applications:
            doc.add_paragraph(app, style="List Bullet")

        # ----------------------------------------------------------------
        # 19. Limitations
        # ----------------------------------------------------------------
        doc.add_heading("17. Limitations", level=1)
        limitations = [
            "Synthetic dataset may not capture full clinical complexity.",
            "GPT-2 model size limits deployment on resource-constrained devices.",
            "K-Means assumes spherical clusters and requires pre-specified k.",
            "No temporal or longitudinal patient data incorporated.",
            "Pattern mining does not establish causal symptom-disease relationships.",
        ]
        for lim in limitations:
            doc.add_paragraph(lim, style="List Bullet")

        # ----------------------------------------------------------------
        # 20. Future Work
        # ----------------------------------------------------------------
        doc.add_heading("18. Future Work", level=1)
        future = [
            "Integrate real clinical datasets (MIMIC-III, UCI Disease Symptom dataset).",
            "Explore deep learning models (BioBERT, ClinicalBERT) for classification.",
            "Implement DBSCAN or hierarchical clustering for non-spherical groups.",
            "Add association rule generation with confidence and lift metrics.",
            "Deploy as a web-based clinical decision support tool.",
        ]
        for item in future:
            doc.add_paragraph(item, style="List Bullet")

        # ----------------------------------------------------------------
        # 21. Conclusion
        # ----------------------------------------------------------------
        doc.add_heading("19. Conclusion", level=1)
        doc.add_paragraph(
            "This project successfully implements a Healthcare Symptom and Disease "
            "Analysis System integrating FP-Growth pattern mining, GPT-2 text "
            "classification, and pure-Python K-Means clustering. The modular "
            "architecture, comprehensive evaluation, and detailed documentation "
            "demonstrate both algorithmic understanding and practical software "
            "engineering skills required for data science applications in healthcare."
        )

        # ----------------------------------------------------------------
        # 22. References
        # ----------------------------------------------------------------
        doc.add_heading("20. References", level=1)
        references = [
            "Han, J., Pei, J., & Yin, Y. (2000). Mining frequent patterns without candidate generation. SIGMOD.",
            "Pasquier, N., Bastide, Y., Taouil, R., & Lakhal, L. (1999). Discovering frequent closed itemsets. ICDM.",
            "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language Models are Unsupervised Multitask Learners. OpenAI.",
            "MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. UC Berkeley.",
            "Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers. NAACL.",
        ]
        for ref in references:
            doc.add_paragraph(ref, style="List Bullet")

        doc.save(str(self.output_path))
        logger.info("Report saved to %s", self.output_path)
        return self.output_path
