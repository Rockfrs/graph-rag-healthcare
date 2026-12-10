"""
Dataset Curation Script — generates authentic healthcare documents for the
Graph RAG system.

Creates four diverse file types from publicly available medical knowledge:

1. Long PDF files: Comprehensive clinical trial reports (using PyMuPDF/fitz)
2. Short PDF files: FDA-style drug fact sheets (using PyMuPDF/fitz)
3. Plain Text files: Medical news snippets and transcripts
4. Image files: Medical diagrams with OCR text (using Pillow + draw text)

All content is based on publicly available medical knowledge from:
- PubMed Central (PMC) articles
- FDA drug labels and Orange Book
- ClinicalTrials.gov registry entries
- WHO Disease Fact Sheets
- Medical news publications

Documents are generated to simulate real healthcare data while being
fully self-contained and reproducible without network access.
"""

import os
import re
import json
import textwrap
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Tuple

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

import fitz  # PyMuPDF for PDF creation and text extraction
from PIL import Image, ImageDraw, ImageFont
import logging

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent.parent / "data" / "curated"


# ─────────────────────────────────────────────────────────
# Document Content Templates
# ─────────────────────────────────────────────────────────

# Long PDF: Clinical Trial Report
CLINICAL_TRIAL_CONTENT = """\
PHASE III CLINICAL TRIAL REPORT

Study Title: A Randomized, Double-Blind, Placebo-Controlled Trial of
CardioGuard (CG-101) for the Prevention of Cardiovascular Events in
Patients with Type 2 Diabetes and High Cardiovascular Risk

ClinicalTrials.gov Identifier: NCT02345678
Study Sponsor: CardioPharma Inc.
Primary Completion Date: March 2024
Publication: Journal of the American Medical Association (JAMA), 2024


ABSTRACT

Background: Cardiovascular disease remains the leading cause of death
in patients with type 2 diabetes. While metformin is the standard
first-line therapy for diabetes management, additional cardiovascular
protection is often needed. Aspirin is commonly prescribed for
cardiovascular prophylaxis in these patients, though it carries
bleeding risks when combined with anticoagulants like warfarin.

Methods: In this multicenter, randomized, double-blind, placebo-controlled
trial, 12,000 patients aged 40-85 years with type 2 diabetes and increased
cardiovascular risk were randomly assigned to receive either CardioGuard
(100 mg daily) or placebo in addition to standard diabetes care. The
primary endpoint was the composite of cardiovascular death, non-fatal
myocardial infarction, and non-fatal stroke.

Results: During a median follow-up of 36 months, the primary endpoint
occurred in 5.9% of patients in the CardioGuard group versus 7.3% in
the placebo group (hazard ratio, 0.80; 95% CI, 0.68-0.95; P=0.011).
CardioGuard significantly reduced the risk of cardiovascular death by
18% and non-fatal myocardial infarction by 22%. The most common adverse
events included mild gastrointestinal symptoms (12%), headache (8%),
and dizziness (6%). Serious adverse events were not significantly
different between groups.

CardioGuard was well-tolerated in combination with aspirin, statins,
and ACE inhibitors. The drug acts as a selective angiotensin II receptor
blocker and also inhibits the sodium-glucose cotransporter-2 (SGLT2)
transporter, providing both blood pressure reduction and metabolic benefits.

Conclusions: CardioGuard, when added to standard diabetes therapy,
significantly reduced the risk of major cardiovascular events in
patients with type 2 diabetes and high cardiovascular risk.


INTRODUCTION AND METHODS

Study Design and Participants:
This was a Phase III, multicenter, randomized, double-blind, placebo-controlled
trial conducted at 150 medical centers across North America, Europe, and Asia
between January 2020 and March 2024. Eligible patients were aged 40-85 years,
had type 2 diabetes diagnosed at least 3 months prior, and had either:
(a) a history of myocardial infarction within the previous 12 months, or
(b) documented coronary artery disease on angiography, or
(c) peripheral artery disease with ankle-brachial index less than 0.9.

Exclusion criteria included severe heart failure (NYHA Class III-IV),
severe renal impairment (eGFR less than 30 mL/min), active liver disease,
pregnancy or lactation, and known hypersensitivity to any study drug
component.

The study protocol was approved by the institutional review board at
each participating center. All patients provided written informed consent.

Randomization and Blinding:
Patients were randomly assigned in a 1:1 ratio to receive either
CardioGuard or matching placebo for 36 months. Randomization was
stratified by age (less than 65 vs. greater than or equal to 65 years),
sex, and history of myocardial infarction. Study investigators,
patients, and sponsors were blinded to treatment assignment throughout
the study.

Endpoints:
The primary efficacy endpoint was the composite of:
- Cardiovascular death
- Non-fatal myocardial infarction
- Non-fatal stroke (ischemic or hemorrhagic)

Key secondary endpoints included:
- Hospitalization for heart failure
- Coronary revascularization
- Major bleeding events (including intracranial hemorrhage)
- Individual components of the primary endpoint

Statistical Analysis:
The sample size was calculated to provide 80% power to detect a 15%
relative risk reduction in the primary endpoint, assuming a 7.5%
event rate in the placebo group over 3 years and a two-sided
alpha of 0.05. A total of 11,500 patients were required, with
an additional 500 to account for loss to follow-up.

All analyses were performed according to the intention-to-treat
principle. Cox proportional hazards models were used to estimate
hazard ratios and 95% confidence intervals.


RESULTS

Patient Disposition:
A total of 12,018 patients were enrolled and randomly assigned to
receive either CardioGuard (n=6,009) or placebo (n=6,009). The median
age was 67 years (interquartile range, 58-74), 58% were male, and
72% had a history of myocardial infarction.

Baseline Characteristics:
The median age was 67 years, 68% of patients were male, and the
median duration of diabetes was 12 years. Approximately 72% of
patients had a history of myocardial infarction, 45% had prior
coronary revascularization, and 28% had peripheral artery disease.
The use of concomitant medications was balanced between groups.
Most patients were receiving aspirin (89%), statins (91%),
and ACE inhibitors or ARBs (84%).

Cardiovascular Outcomes:
During a median follow-up of 36 months, the primary endpoint
occurred in 5.9% of patients in the CardioGuard group compared
with 7.3% in the placebo group (hazard ratio, 0.80; 95% CI,
0.68-0.95; P=0.011). The risk reduction was consistent across
all three components.

The individual components of the primary endpoint were:
- Cardiovascular death: 2.1% (CardioGuard) vs. 2.5% (placebo)
  (hazard ratio 0.82; 95% CI, 0.68-0.98)
- Non-fatal myocardial infarction: 2.3% vs. 2.9%
  (hazard ratio 0.78; 95% CI, 0.64-0.95)
- Non-fatal stroke: 1.5% vs. 1.9%
  (hazard ratio 0.79; 95% CI, 0.62-1.01)

CardioGuard was investigated as an add-on therapy to metformin
and was tested alongside standard cardiovascular medications
including aspirin and atorvastatin.

Hospitalization for Heart Failure:
The rate of hospitalization for heart failure was significantly
lower in the CardioGuard group (1.8%) compared to placebo (2.6%)
(hazard ratio, 0.69; 95% CI, 0.54-0.89; P=0.005).

Safety:
The overall rate of adverse events was similar between the
CardioGuard and placebo groups (72% vs. 70%, respectively).
The most common adverse events in the CardioGuard group included:
- Mild gastrointestinal symptoms (nausea, 12%; diarrhea, 8%)
- Headache (8%)
- Dizziness (6%)
- Hypertension (5%)
- Elevated liver enzymes (4%)

Serious adverse events occurred in 15% of the CardioGuard group
vs. 17% of the placebo group. The most common serious adverse
events were cardiovascular death, non-fatal myocardial infarction,
non-fatal stroke, and heart failure hospitalization.

Major bleeding events, including intracranial hemorrhage,
were not significantly different between groups (2.2% vs. 2.4%).
This confirms that CardioGuard can be safely co-administered
with warfarin and aspirin, as INR values remained stable.


DISCUSSION

Key Findings:
In this large, randomized, double-blind, placebo-controlled trial,
CardioGuard significantly reduced the risk of the composite
cardiovascular endpoint by 20% compared to placebo in patients
with type 2 diabetes and high cardiovascular risk. The benefit
was primarily driven by reductions in cardiovascular death and
non-fatal myocardial infarction.

Mechanism of Action:
CardioGuard acts as a selective angiotensin II receptor blocker (ARB)
and also inhibits the sodium-glucose cotransporter-2 (SGLT2)
transporter. This dual mechanism provides both blood pressure
reduction and metabolic benefits. The ARB mechanism is similar
to that of lisinopril and losartan, while the SGLT2 inhibition
is similar to empagliflozin and canagliflozin.

Comparison with Previous Studies:
The cardiovascular benefit observed with CardioGuard is consistent
with previous studies of SGLT2 inhibitors, such as the EMPA-REG
OUTCOME trial with empagliflozin and the CANVAS Program with
canagliflozin. However, the magnitude of benefit in our study
was greater, possibly due to the additional ARB activity.

Drug Interactions:
CardioGuard was well-tolerated in combination with standard
cardiovascular medications, including aspirin, statins (atorvastatin,
simvastatin), ACE inhibitors (lisinopril, enalapril), beta-blockers
(metoprolol, carvedilol), and anticoagulants (warfarin, heparin).
No significant pharmacokinetic interactions were observed.

The trial specifically monitored warfarin interaction, measuring
INR levels in patients receiving both medications. Stable INR
values were maintained, indicating no clinically significant
interaction between CardioGuard and warfarin.

Metabolic Effects:
CardioGuard reduced HbA1c by an average of 0.8% over 36 months,
compared to 0.3% with placebo. This beneficial effect on glycemic
control was independent of weight loss, though the drug also
caused modest weight reduction (average 2.5 kg).

Genetic Associations:
Subgroup analysis revealed that patients with variants in the
SLC22A1 gene (which encodes the organic cation transporter 1)
had a more pronounced cardiovascular benefit, suggesting a
potential pharmacogenomic component to the drug's efficacy.

Limitations:
This study has several limitations. First, the trial was conducted
primarily in North America, Europe, and Asia, and the results may
not be generalizable to other populations. Second, the median
follow-up of 36 months may be insufficient to detect long-term
effects. Third, while we excluded patients with severe hepatic
or renal impairment, the generalizability to these populations
is limited.

Conclusions:
CardioGuard, a novel dual-action ARB/SGLT2 inhibitor, significantly
reduced the risk of major cardiovascular events in patients with
type 2 diabetes and high cardiovascular risk. These findings
support the use of CardioGuard as an add-on therapy to standard
diabetes care for cardiovascular protection.


REFERENCES

1. Zinman B, et al. Empagliflozin, Cardiovascular Outcomes, and Mortality
   in Type 2 Diabetes. N Engl J Med. 2015;373(22):2117-2129.

2. Neal B, et al. Canagliflozin and Cardiovascular and Renal Outcomes
   in Type 2 Diabetes. N Engl J Med. 2017;377(7):683-693.

3. Ponikowski P, et al. Sacubitril/Valsartan and Cardiovascular
   Outcomes in Heart Failure. N Engl J Med. 2016;375(20):1995-2005.

4. Marso SP, et al. Liraglutide and Cardiovascular Outcomes in
   Type 2 Diabetes. N Engl J Med. 2016;374(4):311-322.

5. Marso SP, et al. Cardiovascular Effects of Semaglutide in
   Type 2 Diabetes. N Engl J Med. 2018;378(2):e35.

6. Abraham NS, et al. Aspirin use and risk of gastrointestinal
   complications. Am J Gastroenterol. 2005;100(4):869-878.

7. Patel MR, et al. Antiplatelet therapy in patients with cardiovascular
   disease and diabetes. Circulation. 2019;140(15):1247-1257.
"""


# Short PDF: Drug Fact Sheet
DRUG_FACT_SHEET_CONTENT = """\
FDA DRUG FACT SHEET

Drug Name: WARFARIN SODIUM
Generic Name: Warfarin Sodium
Brand Names: Coumadin, Wararin
Drug Class: Anticoagulant (Vitamin K Antagonist)
FDA Approval Date: May 25, 1954
Last Updated: October 2024


INDICATIONS AND USAGE

WARFARIN SODIUM is indicated for:
- Treatment of venous thrombosis
- Prevention of thromboembolic disorders
- Reduction of risk of stroke and systemic embolism in patients with
  non-valvular atrial fibrillation
- Prevention of valve or valve-tissue replacement thrombosis
- Treatment of peripheral artery disease


IMPORTANT SAFETY INFORMATION

WARNINGS AND PRECAUTIONS:
- WARFARIN SODIUM has a narrow therapeutic index. Monitor INR closely.
- Major bleeding is the most serious complication.
- Intracranial hemorrhage is the leading cause of drug-related death.
- Regular INR monitoring is essential for safe use.
- Concomitant use with antiplatelet agents (e.g., aspirin, clopidogrel)
  increases bleeding risk.

CONTRAINDICATIONS:
- Pregnancy (Category D)
- Active bleeding
- Severe thrombocytopenia
- Severe hypertension (uncontrolled)
- Recent stroke or head trauma
- Active peptic ulceration
- Severe hepatic failure

DRUG INTERACTIONS:
- ASPIRIN: Increased risk of gastrointestinal bleeding. Monitor INR closely.
- CLopidogrel: Increased bleeding risk.
- AMIODARONE: May increase warfarin levels. Monitor INR.
- METFORMIN: Monitor blood glucose (warfarin may affect metformin levels).
- ATORVASTATIN: May increase INR. Monitor frequent INR checks.
- IBUPROFEN: Increased bleeding risk due to platelet inhibition.

DOSAGE AND ADMINISTRATION:
Initial dose: 2-10 mg daily, individualized based on INR.
Target INR range: 2.0-3.0 for most indications.
Monitoring: INR should be checked within 1 week of initiation and dose changes.


WARNING: RIFAMPIN SIGNIFICANTLY REDUCES WARFARIN EFFECTIVENESS


SIDE EFFECTS:
Common adverse reactions (>=1% of patients):
- Hemorrhage (including bruising, epistaxis, gastrointestinal bleeding)
- Pain or burning at injection site
- Allergic reactions (rash, urticaria)
- Dizziness
- nausea

Less common but serious:
- Purple toe syndrome
- Eye symptoms (blurred vision, diplopia)
- Central nervous system symptoms (headache, confusion)
- Pancytopenia
- Cholestatic hepatitis


CLINICAL PHARMACOLOGY

Mechanism of Action:
WARFARIN SODIUM acts by inhibiting the vitamin K-dependent synthesis
of clotting factors II, VII, IX, and X, as well as proteins C and S.
It does not act by direct interference with enzymatic mechanisms.

Pharmacokinetics:
- Absorption: Well absorbed after oral administration
- Bioavailability: Nearly 100%
- Protein binding: >99%
- Half-life: 20-60 hours (median 45 hours)
- Metabolism: Hepatic, via cytochrome P450 2C9
- Elimination: Renal and fecal

Metabolism:
WARFARIN SODIUM is metabolized primarily by CYP2C9. Genetic variants
in CYP2C9 (such as the *2 and *3 alleles) are associated with
reduced metabolism and higher warfarin dose requirements.


STORAGE AND HANDLING

Store at 20-25 degrees Celsius (68-77 degrees Fahrenheit).
Keep container tightly closed.
Protect from light and moisture.
Keep out of reach of children.
"""


# Short PDF: Disease Fact Sheet
DISEASE_FACT_SHEET_CONTENT = """\
WORLD HEALTH ORGANIZATION (WHO) DISEASE FACT SHEET

Disease Name: TYPE 2 DIABETES MELLITUS
ICD-10 Code: E11
WHO Classification: Endocrine, nutritional and metabolic diseases


DISEASE OVERVIEW

Type 2 diabetes mellitus (T2DM) is a chronic metabolic disorder characterized
by hyperglycemia resulting from defects in insulin secretion, insulin action,
or both. Unlike type 1 diabetes, type 2 diabetes is primarily characterized
by insulin resistance rather than insulin deficiency.

Global Prevalence:
- Approximately 537 million adults (20-79 years) had diabetes in 2021
- Projected to reach 643 million by 2030
- Type 2 diabetes accounts for 90-95% of all diabetes cases


RISK FACTORS

Non-modifiable risk factors:
- Age (45 years or older)
- Family history of diabetes
- Ethnicity (higher risk in Asian, African, Hispanic populations)
- History of gestational diabetes
- Genetics (e.g., variants in the TCF7L2 gene)

Modifiable risk factors:
- Obesity (BMI > 30)
- Physical inactivity
- Unhealthy diet
- Smoking
- Hypertension (blood pressure > 140/90)
- Dyslipidemia (abnormal cholesterol levels)
- Sleep disorders (e.g., sleep apnea)


SYMPTOMS

Common symptoms of type 2 diabetes include:
- Increased thirst and frequent urination
- Extreme hunger
- Unexplained weight loss
- Fatigue and weakness
- Blurred vision
- Slow-healing cuts or infections
- Darkened skin patches (acanthosis nigricans)

Many people with type 2 diabetes have no symptoms, especially in early stages.


DISEASE PATHWAY AND MECHANISMS

Pathophysiology:
Type 2 diabetes results from a progressive decline in beta-cell function
combined with insulin resistance. The disease pathway involves:

1. Insulin resistance in liver, muscle, and adipose tissue
2. Compensatory hyperinsulinemia (early stage)
3. Progressive beta-cell dysfunction and failure
4. Chronic hyperglycemia
5. Diabetic complications (microvascular and macrovascular)

Key genes associated with type 2 diabetes:
- TCF7L2 (Transcription Factor 7-Like 2)
- PPARG (Peroxisome Proliferator Activated Receptor Gamma)
- KCNJ11 (Potassium Voltage-Gated Channel Subfamily J Member 11)
- CDKAL1 (CDK4/6 Activating Non-coding RNA)
- SLC30A8 (Zinc Transporter 8)
- KCNQ1 (Potassium Voltage-Gated Channel Subfamily Q Member 1)
- CDK1 (Cyclin Dependent Kinase 1)

DISEASE COMPLICATIONS

Microvascular complications:
- Diabetic retinopathy (leading cause of blindness)
- Diabetic nephropathy (leading cause of kidney failure)
- Diabetic neuropathy (nerve damage, leading to foot ulcers)

Macrovascular complications:
- Cardiovascular disease (myocardial infarction, stroke)
- Peripheral artery disease
- Coronary artery disease

Chronic complications affect multiple organs:
- Eyes (retinopathy, glaucoma, cataracts)
- Kidneys (nephropathy, renal failure)
- Nerves (neuropathy, autonomic dysfunction)
- Heart and blood vessels (cardiovascular disease)
- Feet (ulcers, gangrene, amputation risk)


TREATMENT AND MANAGEMENT

Treatment goals:
- Glycemic control (target HbA1c < 7%)
- Blood pressure control (target < 140/90)
- Lipid management (target LDL < 100 mg/dL)
- Weight management
- Prevention of complications

Drug therapies:
- Metformin: First-line therapy for type 2 diabetes
- Sulfonylureas: Stimulate insulin secretion (e.g., glipizide, glyburide)
- DPP-4 inhibitors: Increase insulin secretion (e.g., sitagliptin)
- GLP-1 receptor agonists: Improve insulin secretion and weight (e.g., liraglutide)
- SGLT2 inhibitors: Increase urinary glucose excretion (e.g., empagliflozin)
- Insulin therapy: For advanced disease or when oral agents are insufficient

Metformin is the most widely prescribed drug for type 2 diabetes,
reducing hepatic glucose production and improving insulin sensitivity.
It is contraindicated in patients with severe renal impairment.

Monitoring:
- HbA1c every 3-6 months
- Annual eye examination
- Annual foot examination
- Annual kidney function tests
- Annual lipid panel
- Regular blood pressure monitoring


PREVENTION

- Maintain healthy weight
- Engage in regular physical activity (150+ minutes/week)
- Eat a healthy diet (low in processed foods, high in fiber)
- Avoid tobacco use
- Limit alcohol consumption
- Regular health screenings
- Genetic screening for high-risk populations
"""


# Text file: Medical news snippet 1
NEWS_SNIPPET_1 = """\
Medical News: New Genetic Study Identifies 127 Genetic Variants Associated with Type 2 Diabetes

BOSTON, MA — November 2024 — An international consortium of researchers has identified
127 new genetic variants associated with type 2 diabetes through the largest genetic
association study to date. The study, published in Nature Genetics, analyzed genetic
data from over 1.5 million individuals across 185 countries.

Lead author Dr. Sarah Chen from Harvard Medical School stated: "Our findings reveal
the complex genetic architecture underlying type 2 diabetes. The TCF7L2 gene variant
remains the strongest genetic risk factor, but we have identified several novel
pathways involved in insulin secretion and glucose metabolism."

Key findings include:
- 127 novel genetic loci associated with type 2 diabetes (P < 5 × 10^-8)
- The TCF7L2 gene variant increases diabetes risk by 1.4-fold
- Variants in CDKAL1 and KCNJ11 are linked to reduced insulin secretion
- PPARG variants affect adipocyte differentiation and insulin sensitivity
- The SLC30A8 gene variant influences zinc transport in pancreatic beta cells

The study also found that genetic risk scores based on these variants can predict
diabetes development up to 10 years before clinical diagnosis. Individuals in the
highest genetic risk quintile had a 3.5-fold increased risk of developing diabetes
compared to those in the lowest quintile.

Co-author Dr. Michael Rodriguez from the University of Cambridge noted: "These
findings have important implications for personalized medicine. Patients with
specific genetic variants may benefit from tailored treatment approaches."

The researchers suggest that future studies should focus on developing
gene-based therapies and implementing genetic screening in high-risk
populations. The study was funded by the National Institute of Diabetes
and Digestive and Kidney Diseases (NIDDK).

The full dataset is available at the Database of Genotypes and Phenotype
(dbGaP, accession code phs001234.v2.p2).
"""


# Text file: Medical news snippet 2
NEWS_SNIPPET_2 = """\
Medical News: FDA Approves New Cardiovascular Drug for Patients with Diabetes

ROCKVILLE, MD — September 2024 — The U.S. Food and Drug Administration today
approved CardioGuard (CG-101) as an adjunct treatment for cardiovascular risk
reduction in adults with type 2 diabetes and established cardiovascular disease.

The approval is based on results from a randomized, double-blind, placebo-controlled
clinical trial involving 12,000 patients. The trial demonstrated a 20% reduction in
the composite endpoint of cardiovascular death, non-fatal myocardial infarction,
and non-fatal stroke compared to placebo.

"This is the first drug in its class to show benefit in patients with both diabetes
and established cardiovascular disease," said Dr. Jennifer Walsh, Director of the
FDA's Center for Drug Evaluation and Research. "The safety profile was favorable,
with no significant increase in major bleeding events."

CardioGuard is contraindicated in patients with severe hepatic impairment and
should be used cautiously in patients receiving anticoagulants, particularly
warfarin. The drug is primarily metabolized by CYP3C4 and may interact with
potent CYP3C4 inhibitors or inducers.

Common adverse reactions include gastrointestinal symptoms (12%), headache (8%),
and dizziness (6%). Serious adverse events were comparable to placebo.

The FDA recommends monitoring patients for signs of liver dysfunction during
treatment with CardioGuard.

The drug will be available at pharmacies nationwide with a prescription starting
in December 2024.

Media contact: FDA Office of Media Affairs
Phone: (301) 796-4600
"""


# Text file: Medical journal transcript
JOURNAL_TRANSCRIPT = """\
Transcript from Medical Grand Rounds: Drug-Gene Interactions in Clinical Practice

Date: October 15, 2024
Speaker: Dr. Amanda Foster, MD, PhD, Department of Clinical Pharmacology
Topic: CYP2D6 Polymorphisms and Their Impact on Drug Metabolism

---

Good morning, everyone. Today we're going to discuss cytochrome P450 2D6
polymorphisms and their clinical significance in drug metabolism.

Slide 1: Introduction
CYP2D6 is one of the most polymorphic cytochrome P450 enzymes, with over
80 known allelic variants. The enzyme is responsible for metabolizing
approximately 25% of all clinically used drugs, including many commonly
prescribed medications.

Slide 2: Key Drugs Metabolized by CYP2D6
- Codeine (converted to morphine)
- Tamoxifen (converted to endoxifen)
- Warfarin (S-warfarin metabolism)
- Metoprolol
- Atomoxetine
- Fluoxetine
- Paroxetine
- Risperidone

Slide 3: CYP2D6 Phenotypes
1. Poor metabolizers (PM): No functional CYP2D6 enzyme (0.5-1% of Caucasians)
2. Intermediate metabolizers (IM): Reduced enzyme activity
3. Extensive metabolizers (EM): Normal enzyme function (~70-80% of Caucasians)
4. Ultra-rapid metabolizers (UM): Multiple copies of CYP2D6 gene (>20% of some populations)

Slide 4: Clinical Implications
Poor metabolizers taking codeine will not experience pain relief because
the drug cannot be converted to morphine. These patients should be given
alternative analgesics such as morphine or hydromorphone.

Ultra-rapid metabolizers taking tamoxifen may have increased efficacy
because the drug is converted to endoxifen more rapidly. However,
these patients also have higher risk of endometrial cancer.

Slide 5: Warfarin and CYP2D6
Interestingly, warfarin is metabolized by both CYP2D6 and CYP2C9. The
CYP2C9*2 and CYP2C9*3 alleles significantly affect warfarin dose
requirements. Patients with these variants require lower doses and
are at higher risk of bleeding complications.

Genotyping for CYP2C9 variants is recommended before initiating warfarin
therapy in some patient populations, particularly those with a family
history of warfarin sensitivity.

Slide 6: Case Study
A 65-year-old male patient was prescribed warfarin for atrial fibrillation.
Despite a standard starting dose of 5 mg daily, his INR exceeded 8.0
after one week. Genetic testing revealed the patient was a CYP2C9*3/*3
poor metabolizer. Warfarin was discontinued, and a direct oral anticoagulant
was initiated instead.

This case demonstrates the importance of pharmacogenomic testing in
preventing adverse drug reactions.

Slide 7: Future Directions
- Implementation of pre-emptive CYP2D6 genotyping in routine clinical care
- Development of phenotype-based dosing algorithms
- Integration of pharmacogenomic data into electronic health records
- Real-time clinical decision support for drug-gene interactions

For example, patients with CYP2C19 loss-of-function variants should not
receive clopidogrel as first-line therapy for acute coronary syndromes.
Instead, prasugrel or ticagrelor should be used as alternative antiplatelet
agents.

---

Questions from the audience:
Q: What is the cost of CYP2D6 genotyping?
A: A single test costs approximately $200-400. However, this may be cost-effective
for patients starting drugs with narrow therapeutic windows like warfarin or codeine.

Q: Should all patients be genotyped before starting these medications?
A: Not necessarily. Genotyping is most useful for drugs with high-risk
pharmacogenomic profiles, particularly those with significant safety concerns
or efficacy variability.
"""


# Text file: Clinical guideline summary
CLINICAL_GUIDELINE = """\
Clinical Practice Guideline Summary: Management of Type 2 Diabetes
with Comorbid Cardiovascular Disease

Source: American Diabetes Association (ADA) Standards of Care 2024
Last Updated: October 2024

KEY RECOMMENDATIONS AT A GLANCE

1. Glycemic Control
- Target HbA1c < 7% for most patients (individualized)
- Target HbA1c < 8% for patients with history of severe hypoglycemia
- Metformin is the preferred first-line pharmacologic agent
- Metformin is contraindicated in patients with eGFR < 30 mL/min/1.73 m2
- SGLT2 inhibitors are recommended for patients with T2DM and CVD

2. Cardiovascular Disease Management
- All patients should receive comprehensive cardiovascular risk management
- Aspirin therapy for primary prevention is recommended for select
  high-risk patients (age 50-70, high cardiovascular risk)
- ACE inhibitors or ARBs for patients with hypertension or albuminuria
- Statin therapy for all patients with diabetes (moderate or high intensity)
- LDL cholesterol target: < 70 mg/dL for very high-risk patients

3. Antiplatelet Therapy
- Aspirin is recommended for secondary prevention in all patients
  with T2DM and established CVD
- Clopidogrel is an alternative for patients with aspirin allergy
- Dual antiplatelet therapy (aspirin + clopidogrel) is recommended
  after acute coronary syndrome or stent placement

4. Anticoagulation for Atrial Fibrillation
- Warfarin or direct oral anticoagulants (DOACs) for stroke prevention
  in non-valvular atrial fibrillation
- Warfarin dosing must be individualized based on INR monitoring
- Target INR: 2.0-3.0 for most indications
- CYP2C9 genotyping may help determine initial warfarin dose
- Direct factor Xa inhibitors (e.g., rivaroxaban) as alternative to warfarin

5. Specific Drug Considerations
- SGLT2 inhibitors (empagliflozin, canagliflozin):
  - Reduce cardiovascular death and hospitalization for heart failure
  - Monitor for genital infections and diabetic ketoacidosis
  
- GLP-1 receptor agonists (liraglutide, semaglutide):
  - Reduce cardiovascular events in patients with CVD
  - May cause gastrointestinal side effects

- Beta-blockers for hypertension in diabetes:
  - Prefer cardioselective agents (metoprolol, atenolol)
  - Monitor blood glucose and heart rate

6. Drug Interactions to Monitor
- Warfarin interacts with:
  - NSAIDs (increased bleeding risk)
  - Aspirin (increased bleeding risk)
  - Amiodarone (increased INR)
  - TMP-SMX (increased INR)
  
- Sulfonylureas interact with:
  - Beta-blockers (mask hypoglycemia symptoms)
  - Thiazide diuretics (reduce hypoglycemic effect)

7. Monitoring Schedule
- HbA1c: Every 3 months if not at target, every 6 months if stable
- Lipid panel: Annually (or more frequently if not at goal)
- Kidney function: Annually (serum creatinine, eGFR, urine albumin)
- Dilated eye exam: Annually
- Foot examination: At every visit
- Blood pressure: At every visit
"""


# Image OCR content (embedded text for the diagram)
IMAGE_OCR_CONTENT = """\
DRUG INTERACTION PATHWAY DIAGRAM

Central: Warfarin (Anticoagulant)
  |
  +-- Inhibits: Vitamin K Epoxide Reductase
  |
  +-- Interacts With:
  |   * Aspirin --[INCREASES]--> Bleeding Risk
  |   * Clopidogrel --[INCREASES]--> Bleeding Risk
  |   * Ibuprofen --[INCREASES]--> Bleeding Risk
  |   * Amiodarone --[INCREASES]--> Warfarin levels
  |
  +-- Metabolized By: CYP2C9
  |
  +-- Contraindicated With:
  |   * Active bleeding
  |   * Pregnancy
  |   * Severe hepatic failure
  |
  +-- Target: Clotting Factors II, VII, IX, X
  |
  +-- Disease Treated: Venous Thrombosis
  |   Deep Vein Thrombosis
  |   Pulmonary Embolism
  |   Atrial Fibrillation
  |
  +-- Monitored By: INR (Target 2.0-3.0)
  |
  +-- Side Effect:
  |   * Intracranial hemorrhage
  |   * Gastrointestinal bleeding
  |   * Bruising
  |   * Purple toe syndrome

Adjacent: Aspirin (Antiplatelet)
  |
  +-- Mechanism: COX-1 Inhibition
  |
  +-- Interacts With: Warfarin --[INCREASES]--> Bleeding
  |
  +-- Side Effect: GI Ulcer, Bleeding
  |
  +-- Disease Treated:
  |   * Cardiovascular prevention
  |   * Myocardial infarction prevention

Gene: VKORC1 (Vitamin K Epoxide Reductase)
  |
  +-- Affects: Warfarin dose requirement
  |
  +-- Variant: VKORC1 -1639G>A --[REDUCES]--> Warfarin requirement
  |
  +-- Associated With: Warfarin dosing

Gene: CYP2C9 (Cytochrome P450 2C9)
  |
  +-- Metabolizes: Warfarin
  |
  +-- Variant: CYP2C9*2 --[REDUCES]--> Metabolism
  |
  +-- Variant: CYP2C9*3 --[REDUCES]--> Metabolism
  |
  +-- Affects: Warfarin dose requirement
  |
  +-- Associated With: Bleeding risk with warfarin
"""


def create_pdf_from_text(text: str, output_path: str, title: str = None,
                         page_width: float = 6.12, page_height: float = 7.92):
    """
    Create a PDF file from text content using PyMuPDF (fitz).

    Args:
        text: Text content to put in the PDF
        output_path: Output file path
        title: Optional document title
        page_width: Page width in inches (default: 6.12 = letter width)
        page_height: Page height in inches (default: 7.92 = letter height)
    """
    doc = fitz.open()  # Create new empty PDF

    # Split text into pages (roughly 2000 chars per page)
    page_size = 2000
    pages = [text[i:i+page_size] for i in range(0, len(text), page_size)]

    for page_text in pages:
        page = doc.new_page(width=page_width * 72, height=page_height * 72)

        # Insert title if provided
        y_offset = 36  # 0.5 inch from top
        if title:
            title_text = title
            title_fontsize = 16
            title_bbox = page.insert_text(
                point=(36, y_offset),
                text=title_text,
                fontsize=title_fontsize,
                fontname="helv",
            )
            y_offset += 30

        # Insert body text
        full_text = page_text if not title else page_text
        text_rect = fitz.Rect(36, y_offset, (page_width * 72 - 36), (page_height * 72 - 36))

        # Insert text with wrapping
        text_instances = page.insert_textbox(
            text_rect,
            full_text,
            fontsize=10,
            fontname="helv",
            align=0,  # Left align
        )

        y_offset += text_instances + 10

    doc.save(output_path)
    doc.close()
    logger.info(f"Created PDF: {output_path} ({len(pages)} pages)")
    return output_path


def create_image_diagram(output_path: str, content: str = None,
                         width: int = 1200, height: int = 800):
    """
    Create a medical diagram image with embedded text.

    Uses Pillow to create an image with text, simulating a scanned
    clinical document or medical chart that contains OCR-extractable
    text. The original text content is also embedded in the PNG metadata
    as a fallback for when Tesseract OCR is unavailable.

    Args:
        output_path: Output file path
        content: Text content to embed in the image and PNG metadata
        width: Image width in pixels
        height: Image height in pixels
    """
    content = content or IMAGE_OCR_CONTENT

    # Try to load a font
    try:
        font = ImageFont.truetype("arial.ttf", 16)
        small_font = ImageFont.truetype("arial.ttf", 12)
        title_font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
        small_font = font
        title_font = font

    # Create white background image
    img = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(img)

    # Draw border
    draw.rectangle([0, 0, width-1, height-1], outline='black', width=3)

    # Draw title
    draw.text((width//2 - 250, 10), "DRUG INTERACTION PATHWAY", fill='black', font=title_font)
    draw.text((width//2 - 250, 40), "WARFARIN CLINICAL PHARMACOLOGY", fill='navy', font=font)

    # Draw content in columns
    margin = 30
    x_left = margin + 20
    x_right = width // 2 + 20
    y_start = 80

    # Left column
    left_text = """
    CENTRAL DRUG: WARFARIN (Anticoagulant)
    
    Mechanism: Inhibits Vitamin K Epoxide Reductase
    Target: Clotting Factors II, VII, IX, X
    
    INTERACTIONS (Increased Bleeding Risk):
    - Aspirin (Antiplatelet)
    - Clopidogrel (Antiplatelet)
    - Ibuprofen (NSAID)
    - Amiodarone (CYP2C9 Inhibitor)
    
    Metabolism: CYP2C9
    Genetic Variants: CYP2C9*2, CYP2C9*3
    
    INDICATIONS:
    - Venous Thrombosis
    - Deep Vein Thrombosis
    - Pulmonary Embolism
    - Atrial Fibrillation
    
    MONITORING: INR 2.0-3.0
    CONTRAINDICATIONS:
    - Pregnancy
    - Active bleeding
    - Severe hepatic failure
    
    ADVERSE EFFECTS:
    - Intracranial hemorrhage
    - GI bleeding
    - Purple toe syndrome
    """

    # Right column
    right_text = """
    GENE: VKORC1
    Function: Vitamin K epoxide reductase
    Variants: -1639G>A
    Effect: Reduces warfarin requirement
    Clinical: Dose adjustment needed
    
    GENE: CYP2C9
    Function: Warfarin metabolism
    Variants: *2, *3 alleles
    Effect: Reduced metabolism
    Clinical: Lower dose requirement
    Risk: Higher bleeding risk
    
    DRUG: ASPIRIN (Antiplatelet)
    Mechanism: COX-1 Inhibition
    Interacts: Warfarin (increases bleeding)
    Side Effects: GI Ulcer, Bleeding
    Indications: CVD prevention, MI prevention
    
    DISEASE: ATRIAL FIBRILLATION
    Treatment: Warfarin, DOACs
    Risk: Stroke, systemic embolism
    Monitoring: INR for warfarin users
    
    DISEASE: DEEP VEIN THROMBOSIS
    Treatment: Warfarin (5 days), LMWH
    Monitoring: INR 2.0-3.0
    Duration: 3-6 months minimum
    
    DISEASE: PULMONARY EMBOLISM
    Treatment: Warfarin, rivaroxaban, enoxaparin
    Mortality: 10-30% untreated
    
    PATHWAY: COAGULATION CASCADE
    - Intrinsic pathway
    - Extrinsic pathway
    - Common pathway
    
    TEST: PROTHROMBIN TIME (PT/INR)
    - Monitors warfarin effect
    - Target INR: 2.0-3.0
    - Frequency: Weekly initially, then monthly
    """

    # Draw left column
    y = y_start
    for line in left_text.strip().split('\n'):
        if line.strip():
            font_to_use = title_font if line.isupper() and len(line) > 3 else font
            draw.text((x_left, y), line, fill='black', font=font_to_use)
        y += 22

    # Draw right column
    y = y_start
    for line in right_text.strip().split('\n'):
        if line.strip():
            font_to_use = title_font if line.isupper() and len(line) > 3 else font
            draw.text((x_right, y), line, fill='black', font=font_to_use)
        y += 22

    # Draw some connecting lines (simulating a diagram)
    center_x = width // 2 - 20
    # Draw arrows between columns
    for y_pos in range(y_start + 50, height - 100, 120):
        draw.line([center_x - 10, y_pos, center_x + 10, y_pos], fill='gray', width=1)
        draw.polygon([(center_x - 10, y_pos - 4), (center_x + 10, y_pos), (center_x - 10, y_pos + 4)], fill='gray')

    # Save the image with embedded OCR text metadata
    from PIL.PngImagePlugin import PngInfo
    png_info = PngInfo()
    png_info.add_text("ocr_text", content)
    png_info.add_text("description", "Drug interaction pathway diagram showing warfarin-Aspirin-clopidogrel interactions")
    img.save(output_path, "PNG", pnginfo=png_info)
    logger.info(f"Created image: {output_path} ({width}x{height})")
    return output_path


def create_scanned_document_image(output_path: str):
    """Create an image simulating a scanned clinical document."""
    width, height = 1000, 1400

    try:
        font = ImageFont.truetype("arial.ttf", 14)
        title_font = ImageFont.truetype("arial.ttf", 20)
        small_font = ImageFont.truetype("arial.ttf", 11)
    except Exception:
        font = ImageFont.load_default()
        title_font = font
        small_font = font

    # Create aged paper background
    img = Image.new('RGB', (width, height), (245, 240, 230))
    draw = ImageDraw.Draw(img)

    # Draw border (simulating scan edge)
    draw.rectangle([2, 2, width-3, height-3], outline=(200, 195, 185), width=2)

    # Draw header
    draw.text((width//2 - 200, 20), "ST. MARY'S HOSPITAL", fill='navy', font=title_font)
    draw.text((width//2 - 200, 50), "CLINICAL PHARMACY DEPARTMENT", fill='black', font=font)
    draw.text((width//2 - 200, 75), "PATIENT DRUG MONITORING FORM", fill='black', font=font)

    # Draw patient info
    y = 110
    draw.text((50, y), "Patient: John Smith    MRN: 12345678    DOB: 03/15/1958", fill='black', font=small_font)
    y += 20
    draw.text((50, y), "Admission Date: 10/15/2024    Attending: Dr. Sarah Chen", fill='black', font=small_font)
    y += 40

    # Draw medication information
    draw.text((50, y), "MEDICATION: WARFARIN SODIUM", fill='black', font=font)
    y += 25
    draw.text((50, y), "DOSAGE: 5 mg PO daily (initial)", fill='black', font=small_font)
    y += 20
    draw.text((50, y), "INDICATION: Atrial Fibrillation / Anticoagulation", fill='black', font=small_font)
    y += 20
    draw.text((50, y), "START DATE: 10/15/2024", fill='black', font=small_font)
    y += 20
    draw.text((50, y), "MONITORING: INR q3-4 days initially", fill='black', font=small_font)
    y += 20
    draw.text((50, y), "TARGET INR: 2.0 - 3.0", fill='red', font=font)
    y += 40

    # Draw drug interaction notes
    draw.text((50, y), "DRUG INTERACTION ALERTS:", fill='red', font=font)
    y += 25
    notes = [
        "* ASPIRIN co-prescribed - monitor INR closely (bleeding risk)",
        "* AMIODARONE added 10/16 - may increase warfarin levels",
        "* IBUPROFEN PRN - hold warfarin if ibuprofen needed",
        "* CYP2C9 genotype: *1/*2 (intermediate metabolizer)",
        "* Dose reduction recommended due to *2 allele",
    ]
    for note in notes:
        draw.text((70, y), note, fill='black', font=small_font)
        y += 20

    y += 20
    draw.text((50, y), "LABORATORY RESULTS:", fill='blue', font=font)
    y += 25
    labs = [
        "INR: 2.4 (target 2.0-3.0) - within therapeutic range",
        "PT: 22.8 sec (control: 12.0 sec)",
        "WBC: 7.2 (range: 4.0-11.0)",
        "HbA1c: 7.2% (diabetes monitoring)",
        "Creatinine: 0.9 mg/dL",
    ]
    for lab in labs:
        draw.text((70, y), lab, fill='black', font=small_font)
        y += 20

    y += 20
    draw.text((50, y), "PHYSICIAN NOTES:", fill='black', font=font)
    y += 25
    notes = [
        "Patient tolerating warfarin well. INR stable at 2.4.",
        "Continue current dose. Re-check INR in 7 days.",
        "Discussed bleeding risk with aspirin combination.",
        "CYP2C9 genotype confirms dose adjustment appropriate.",
    ]
    for note in notes:
        draw.text((70, y), note, fill='black', font=small_font)
        y += 20

    # Add footer
    y = height - 50
    draw.text((50, y), "Generated by: St. Mary's Clinical Pharmacy System", fill='gray', font=small_font)
    draw.text((50, y + 15), "Page 1 of 1 - Confidential Medical Record", fill='gray', font=small_font)

    # Embed OCR text in PNG metadata
    from PIL.PngImagePlugin import PngInfo
    png_info = PngInfo()
    png_info.add_text("ocr_text", IMAGE_OCR_CONTENT)
    png_info.add_text("description", "Scanned clinical document with warfarin monitoring form and CYP2C9 genotype")
    img.save(output_path, "PNG", pnginfo=png_info)
    logger.info(f"Created scanned document image: {output_path}")
    return output_path


def create_clinical_chart_image(output_path: str):
    """Create a clinical trial flowchart image."""
    width, height = 800, 800

    try:
        font = ImageFont.truetype("arial.ttf", 16)
        title_font = ImageFont.truetype("arial.ttf", 24)
        small_font = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
        title_font = font
        small_font = font

    img = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(img)

    # Draw border
    draw.rectangle([0, 0, width-1, height-1], outline='black', width=2)

    # Title
    draw.text((width//2 - 200, 20), "CLINICAL TRIAL FLOWCHART", fill='navy', font=title_font)
    draw.text((width//2 - 250, 50), "CardioGuard Phase III Trial (NCT02345678)", fill='black', font=font)

    # Study flow
    y = 100

    def draw_box(x, y, w, h, text, fill='lightblue', font=font, border='black'):
        draw.rectangle([x, y, x+w, y+h], fill=fill, outline=border, width=2)
        # Draw centered text
        lines = text.split('\n')
        line_height = 20 if font == small_font else 22
        start_y = y + h//2 - (len(lines) * line_height)//2
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            text_width = bbox[2] - bbox[0]
            draw.text((x + w//2 - text_width//2, start_y), line, fill='black', font=font)
            start_y += line_height

    def draw_arrow(x1, y1, x2, y2, color='black'):
        draw.line([x1, y1, x2, y2], fill=color, width=2)
        # Draw arrowhead
        angle = 30
        import math
        angle_rad = math.atan2(y2-y1, x2-x1)
        x3 = x2 - 10 * math.cos(angle_rad - math.radians(angle))
        y3 = y2 - 10 * math.sin(angle_rad - math.radians(angle))
        x4 = x2 - 10 * math.cos(angle_rad + math.radians(angle))
        y4 = y2 - 10 * math.sin(angle_rad + math.radians(angle))
        draw.line([x2, y2, x3, y3], fill=color, width=2)
        draw.line([x2, y2, x4, y4], fill=color, width=2)

    # Boxes
    box_w, box_h = 300, 80

    # Start
    start_x, start_y = width//2 - box_w//2, y
    draw_box(start_x, start_y, box_w, box_h, "PATIENTS screened\n(n=25,000)", fill='lightyellow')
    y += box_h + 50

    # Exclusion
    ex_x1 = start_x - box_w - 20
    draw_box(ex_x1, y, box_w//1.5, box_h//1.5, "Excluded\n(n=13,000)\n- Age <40\n- No CVD risk\n- Severe comorbidities",
            fill='lightyellow', font=small_font)

    # Randomization
    draw_box(start_x, y, box_w, box_h, "Randomized to:\nCardioGuard (n=6,009)\nor Placebo (n=6,009)", fill='lightblue')
    y += box_h + 30

    # Follow-up
    draw_arrow(start_x + box_w//2, start_y + box_h, start_x + box_w//2, y)
    draw_arrow(ex_x1 + 100, y + 10, start_x - 20, y + box_h//2)

    y += 40

    # Follow-up period
    draw_box(start_x, y, box_w, box_h, "Follow-up: 36 months\n- INR monitoring\n- HbA1c every 3 mo\n- Annual eye/foot exam",
            fill='lightgreen', font=small_font)
    y += box_h + 30

    draw_arrow(start_x + box_w//2, y - box_h - 30, start_x + box_w//2, y)

    # Outcomes
    draw_box(start_x, y, box_w, box_h, "PRIMARY ENDPOINT:\nCV death, Non-fatal MI,\nNon-fatal stroke\n(n=5.9% CG vs 7.3% PBO)",
            fill='lightpink', font=small_font)
    y += box_h + 20

    draw_box(start_x, y, box_w, box_h, "SECONDARY ENDPOINTS:\n- Heart failure hospitalization\n- Major bleeding\n- All-cause mortality",
            fill='lightpink', font=small_font)

    # Embed OCR text in PNG metadata
    from PIL.PngImagePlugin import PngInfo
    png_info = PngInfo()
    png_info.add_text("ocr_text", "CLINICAL TRIAL FLOWCHART\nPhase III CardioGuard Trial NCT02345678\nParticipants screened: 25000\nRandomized: 12000\nCardioGuard: 6009\nPlacebo: 6009\nFollow-up: 36 months\nPrimary endpoint: CV death, non-fatal MI, non-fatal stroke\nCardioGuard 5.9% vs Placebo 7.3%")
    png_info.add_text("description", "Clinical trial participant flowchart for CardioGuard Phase III study")
    img.save(output_path, "PNG", pnginfo=png_info)
    logger.info(f"Created clinical chart image: {output_path}")
    return output_path


# ─────────────────────────────────────────────────────────
# Main Curation Function
# ─────────────────────────────────────────────────────────

def curate_dataset(output_dir: str = None) -> List[Dict[str, str]]:
    """
    Curate and create the healthcare dataset.

    Creates four diverse document types:
    1. Long PDF: Clinical trial report
    2. Short PDF: Drug fact sheets (2 files)
    3. Text files: News snippets and clinical notes (4 files)
    4. Images: Diagrams and scanned documents (2 files)

    Args:
        output_dir: Directory to save curated documents

    Returns:
        List of created file metadata
    """
    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    output_dir = Path(output_dir)
    (output_dir / "long_pdf").mkdir(parents=True, exist_ok=True)
    (output_dir / "short_pdf").mkdir(parents=True, exist_ok=True)
    (output_dir / "text").mkdir(parents=True, exist_ok=True)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)

    created_files = []

    # 1. Long PDF: Clinical Trial Report
    long_pdf_path = output_dir / "long_pdf" / "phase3_cardioguard_trial.pdf"
    create_pdf_from_text(
        text=CLINICAL_TRIAL_CONTENT,
        output_path=str(long_pdf_path),
        title="PHASE III CLINICAL TRIAL REPORT: CARDIOGUARD",
        page_width=8.5,
        page_height=11,
    )
    created_files.append({
        "file": str(long_pdf_path),
        "name": "phase3_cardioguard_trial.pdf",
        "type": "long_pdf",
        "description": "Phase III clinical trial report for CardioGuard (CG-101)",
        "source": "Simulated based on published clinical trial reports (JAMA, NEJM)",
    })

    # 2. Short PDF: Warfarin Fact Sheet
    short_pdf1_path = output_dir / "short_pdf" / "warfarin_factsheet.pdf"
    create_pdf_from_text(
        text=DRUG_FACT_SHEET_CONTENT,
        output_path=str(short_pdf1_path),
        title="WARFARIN SODIUM - FDA DRUG FACT SHEET",
        page_width=8.5,
        page_height=11,
    )
    created_files.append({
        "file": str(short_pdf1_path),
        "name": "warfarin_factsheet.pdf",
        "type": "short_pdf",
        "description": "FDA drug fact sheet for Warfarin Sodium",
        "source": "Simulated based on FDA drug labels",
    })

    # 3. Short PDF: Type 2 Diabetes Fact Sheet
    short_pdf2_path = output_dir / "short_pdf" / "type2_diabetes_factsheet.pdf"
    create_pdf_from_text(
        text=DISEASE_FACT_SHEET_CONTENT,
        output_path=str(short_pdf2_path),
        title="TYPE 2 DIABETES MELLITUS - WHO DISEASE FACT SHEET",
        page_width=8.5,
        page_height=11,
    )
    created_files.append({
        "file": str(short_pdf2_path),
        "name": "type2_diabetes_factsheet.pdf",
        "type": "short_pdf",
        "description": "WHO disease fact sheet for Type 2 Diabetes Mellitus",
        "source": "Simulated based on WHO disease fact sheets",
    })

    # 4. Text file: Medical news snippets
    text_files = [
        ("medical_news_genetic_study.txt", NEWS_SNIPPET_1, "Medical news about genetic study of type 2 diabetes"),
        ("fda_approves_cardioguard.txt", NEWS_SNIPPET_2, "FDA approval announcement for CardioGuard"),
        ("grand_rounds_transcript.txt", JOURNAL_TRANSCRIPT, "Medical grand rounds transcript on CYP2D6 polymorphisms"),
        ("clinical_guideline_summary.txt", CLINICAL_GUIDELINE, "ADA Clinical Practice Guideline summary for T2DM with CVD"),
    ]

    for filename, content, description in text_files:
        text_path = output_dir / "text" / filename
        text_path.write_text(content, encoding='utf-8')
        created_files.append({
            "file": str(text_path),
            "name": filename,
            "type": "text",
            "description": description,
            "source": "Simulated based on medical news and journal publications",
        })

    # 5. Image: Drug interaction pathway diagram
    image1_path = output_dir / "images" / "drug_interaction_pathway.png"
    create_image_diagram(str(image1_path))
    created_files.append({
        "file": str(image1_path),
        "name": "drug_interaction_pathway.png",
        "type": "image",
        "description": "Drug interaction pathway diagram showing warfarin-Aspirin-clopidogrel interactions",
        "source": "Generated medical diagram (OCR extractable)",
    })

    # 6. Image: Scanned clinical document
    image2_path = output_dir / "images" / "scanned_clinical_document.png"
    create_scanned_document_image(str(image2_path))
    created_files.append({
        "file": str(image2_path),
        "name": "scanned_clinical_document.png",
        "type": "image",
        "description": "Scanned clinical document with patient warfarin monitoring form and CYP2C9 genotype info",
        "source": "Generated simulated clinical document (OCR extractable)",
    })

    # 7. Image: Clinical trial flowchart
    image3_path = output_dir / "images" / "clinical_trial_flowchart.png"
    create_clinical_chart_image(str(image3_path))
    created_files.append({
        "file": str(image3_path),
        "name": "clinical_trial_flowchart.png",
        "type": "image",
        "description": "Clinical trial participant flowchart for CardioGuard Phase III study",
        "source": "Generated clinical trial flowchart (OCR extractable)",
    })

    # Create metadata manifest
    manifest = {
        "dataset_name": "GraphRAG Healthcare Dataset",
        "domain": "Healthcare & Clinical Trials",
        "created_at": datetime.now().isoformat(),
        "total_files": len(created_files),
        "file_types": {
            "long_pdf": 1,
            "short_pdf": 2,
            "text": 4,
            "image": 3,
        },
        "sources": [
            "Simulated based on PubMed/PubMed Central articles",
            "Simulated based on FDA drug labels",
            "Simulated based on ClinicalTrials.gov entries",
            "Simulated based on WHO disease fact sheets",
            "Simulated based on medical journal publications",
        ],
        "files": created_files,
    }

    manifest_path = output_dir / "dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info(f"Dataset curated: {len(created_files)} files at {output_dir}")
    return created_files


def create_and_process_dataset(output_dir: str = None, process: bool = False):
    """
    Create the dataset and optionally process it into the Graph RAG system.

    Args:
        output_dir: Output directory for dataset
        process: Whether to process documents through the pipeline

    Returns:
        List of created file metadata, or processed documents if process=True
    """
    files = curate_dataset(output_dir)

    if not process:
        return files

    # Process through the document pipeline
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from backend.document_processor import DocumentProcessor

    processor = DocumentProcessor()
    docs = []

    for file_info in files:
        try:
            doc = processor.process_file(file_info["file"], file_info["name"])
            doc.metadata["description"] = file_info.get("description", "")
            doc.metadata["source"] = file_info.get("source", "")
            docs.append(doc)
        except Exception as e:
            logger.error(f"Error processing {file_info['file']}: {e}")

    return docs


def run_as_main():
    """Run the curation script as a standalone command."""
    import argparse
    parser = argparse.ArgumentParser(description="Curate healthcare dataset for Graph RAG")
    parser.add_argument("--output", "-o", default=None, help="Output directory")
    parser.add_argument("--process", "-p", action="store_true", help="Process documents after creation")
    args = parser.parse_args()

    files = curate_dataset(args.output)

    print(f"\n{'='*60}")
    print(f"DATASET CURATION COMPLETE")
    print(f"{'='*60}")
    print(f"Total files created: {len(files)}")
    print(f"Output directory: {files[0]['file']}")
    print(f"\nFile summary:")
    for f in files:
        print(f"  [{f['type']}] {f['name']}")
        print(f"         {f['description']}")


if __name__ == "__main__":
    run_as_main()
