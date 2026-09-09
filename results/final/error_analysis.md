# Error analysis — encoder-muril

3,982 documents, 58,988 gold spans.

| failure mode | count | leaks data? |
|---|---|---|
| missed | 231 | yes — nothing covered it |
| boundary | 149 | partially — uncovered characters remain |
| wrong-label | 138 | no — characters were covered |
| spurious | 257 | no — over-redaction, costs utility |

## Where the leaks are (missed spans by label)

| label | missed | of total | miss rate |
|---|---|---|---|
| DOCTOR_NAME | 37 | 4203 | 0.9% |
| HOSPITAL_NAME | 28 | 4382 | 0.6% |
| DISTRICT | 22 | 3644 | 0.6% |
| VILLAGE | 17 | 1993 | 0.9% |
| PATIENT_NAME | 15 | 4503 | 0.3% |
| OCCUPATION | 14 | 1835 | 0.8% |
| BED_NUMBER | 14 | 925 | 1.5% |
| RELATIVE_NAME | 12 | 1770 | 0.7% |
| AGE | 11 | 3867 | 0.3% |
| ADMISSION_NUMBER | 9 | 669 | 1.3% |
| ASHA_WORKER_NAME | 6 | 621 | 1.0% |
| BPL_RATION_CARD | 6 | 594 | 1.0% |
| VOTER_ID | 5 | 579 | 0.9% |
| CASTE | 5 | 319 | 1.6% |
| WARD_NUMBER | 5 | 886 | 0.6% |

## missed — 231 cases

- **HOSPITAL_NAME** (sd) — `...पीएचसी रजिस्टर — [[سول]] ڳوٺ Jamnagar Khera ضلعو Jamnagar Umesh Triv...`
- **HOSPITAL_NAME** (mni) — `...ꯉꯁꯤ ꯑꯀꯟꯕꯥ ꯍꯛꯆꯥꯡꯒꯤ ꯊꯕꯛ ꯇꯧꯕꯤꯒꯅꯨ꯫ ꯑꯩꯈꯣꯌꯅꯥ ꯅꯪꯕꯨ [[ꯔꯤꯖꯅꯦꯜ ꯏꯟꯁꯇꯤꯠꯌꯨꯠ]] ꯗꯥ ꯑꯊꯨꯕꯥ ꯃꯇꯝꯗꯥ ꯎꯅꯒꯅꯤ꯫...`
- **PATIENT_NAME** (sat) — `...[[IMRAN_MARANDI]] 24 MALE SAHIBGANJ_TOLA SAHIBGANJ SAHIBGANJ_...`
- **ADMISSION_NUMBER** (ta) — `...TA-BEDB93 MRN: MRN-BC137C510D சேர்க்கை எண்: [[ADM-2024-10045]] மருத்துவர் பெயர்: Dr. Priya Venkat  மருத்து...`
- **DISTRICT** (mni) — `... ꯄ꯭ꯔꯥꯏꯃꯔꯤ ꯍꯦꯜꯊ ꯁꯦꯟꯇꯔ --- ꯆꯦꯠ --- ꯄꯥꯁꯦꯟꯠ: ꯑꯩ [[ꯏꯝꯐꯥꯜ ꯋꯦꯁ꯭ꯠ]] ꯒꯥꯑꯣꯟꯗꯒꯤ ꯁꯇꯤꯁ ꯐꯩꯔꯣꯏꯅꯝꯅꯤ꯫ ꯆꯍꯤ 28 ꯁꯨꯔꯕꯤ ꯑꯦꯝꯕꯨ...`

## boundary — 149 cases

- **PATIENT_NAME → PATIENT_NAME** (doi) — gold `गोपाल राथर` vs predicted `गोपाल`
- **DOCTOR_NAME → DOCTOR_NAME** (mni) — gold `ꯁꯣꯔꯣꯛꯄꯝ` vs predicted `Dr ꯁꯣꯔꯣꯛꯄꯝ`
- **RELATIVE_NAME → RELATIVE_NAME** (sd) — gold `شرملا` vs predicted `لا`
- **RELATIVE_NAME → RELATIVE_NAME** (sd) — gold `سونيتا ياديو` vs predicted `تا`
- **HOSPITAL_NAME → HOSPITAL_NAME** (sa) — gold `राजकीय चिकित्सालय` vs predicted `राजकीय चिकित्सालय,`

## wrong-label — 138 cases

- **DISTRICT → RESIDENTIAL_ADDRESS** (mni) — gold `Imphal West` vs predicted `Imphal West Basti, Imphal West District, Manipur`
- **DISTRICT → HOSPITAL_NAME** (sd) — gold `Thane` vs predicted `سنجيواني اسپتال، Thane`
- **BED_NUMBER → WARD_NUMBER** (or) — gold `Maternity Ward 3` vs predicted `Maternity`
- **DISTRICT → HOSPITAL_NAME** (ks) — gold `Kupwara` vs predicted `Kupwara Primary Health Centre`
- **PIN → PIN_CODE** (te) — gold `517001` vs predicted `517001`

## spurious — 257 cases

- **predicted PATIENT_NAME** (en) — `...ence and blood glucose monitoring.  Patient [[Jyoti Gupta]], a 41-year-old Daily wage worker from Kanpu...`
- **predicted OCCUPATION** (ml) — `.... മനോജ് നായർ 27 വയസ്സുള്ള അവിവാഹിതനായ പുരുഷ [[ട്രാൻസ്പോർട്ട് കണ്ട]]ക്ടറും ഗ്രാമീണ പശ്ചാത്തലമുള്ള ടൂറിസ്റ്റ് ഗൈഡ...`
- **predicted OCCUPATION** (en) — `... illness: The patient is a 34-year-old male [[Lascar]] from Udaipur Tola who presents to the commu...`
- **predicted BED_NUMBER** (ks) — `...ADM-2024-1115 انکاؤنٹر ENC-2024-1115-01 بیڈ [[14]] ڈاکٹر Dr. Tariq Ahmed ڈسچارج 14 نومبر 2024 ...`
- **predicted DISTRICT** (gu) — `...ી પરિણીત દૈનિક વેતન મજૂર છે જે રાજકોટ ટોલા, [[રાજકોટ]], ગુજરાતમાં રહે છે. તે 22 અઠવાડિયાની ગર્ભાવસ...`
