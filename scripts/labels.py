"""Shared label schema for the indicphi PII/PHI benchmark.

GLiNER embeds the *text* of a label, so the natural-language form matters — both for
the zero-shot baseline (which has only the string to go on) and for fine-tuning.
`LABEL_TEXT` maps each dataset label to the prompt string we show every model, so
the fine-tuned GLiNER, zero-shot GLiNER and Presidio are all asked for the same thing.

`PRESIDIO_MAP` maps Presidio's built-in recognizers onto our schema. Presidio has no
recognizer for most India-specific identifiers (ABHA, BPL ration card, voter ID,
MRN, ...); those are left unmapped and simply count as misses for that tool, which is
the honest comparison — it is what you would get by pointing Presidio at this data.
"""

LABEL_TEXT = {
    "AADHAAR_NUMBER": "aadhaar number",
    "ABHA_ADDRESS": "abha health address",
    "ABHA_ID": "abha health id",
    "ADMISSION_NUMBER": "hospital admission number",
    "AGE": "age",
    "APPOINTMENT_ID": "appointment id",
    "ASHA_WORKER_NAME": "asha health worker name",
    "BANK_ACCOUNT_NUMBER": "bank account number",
    "BANK_ROUTING_NUMBER": "bank routing number",
    "BED_NUMBER": "hospital bed number",
    "BPL_RATION_CARD": "ration card number",
    "CASTE": "caste",
    "CREDIT_CARD_NUMBER": "credit card number",
    "CVV": "card cvv code",
    "DISTRICT": "district",
    "DOB": "date of birth",
    "DOCTOR_NAME": "doctor name",
    "DRIVING_LICENCE": "driving licence number",
    "EMAIL_ADDRESS": "email address",
    "EMPLOYEE_ID": "employee id",
    "ENCOUNTER_ID": "clinical encounter id",
    "GENDER": "gender",
    "HOSPITAL_ID": "hospital id",
    "HOSPITAL_NAME": "hospital name",
    "IFSC_CODE": "bank ifsc code",
    "IMEI_NUMBER": "imei number",
    "INSURANCE_POLICY_NUMBER": "insurance policy number",
    "IP_ADDRESS": "ip address",
    "MAC_ADDRESS": "mac address",
    "MRN": "medical record number",
    "OCCUPATION": "occupation",
    "PAN_NUMBER": "pan card number",
    "PASSPORT_NUMBER": "passport number",
    "PATIENT_ID": "patient id",
    "PATIENT_NAME": "patient name",
    "PHONE_NUMBER": "phone number",
    "PIN": "security pin",
    "PIN_CODE": "postal pin code",
    "REFERRAL_ID": "referral id",
    "RELATIVE_NAME": "relative name",
    "RELIGION": "religion",
    "RESIDENTIAL_ADDRESS": "residential address",
    "STUDENT_ID": "student id",
    "TAX_ID": "tax id",
    "TELEPHONE_LANDLINE": "landline telephone number",
    "URL": "url",
    "VEHICLE_REGISTRATION": "vehicle registration number",
    "VILLAGE": "village",
    "VOTER_ID": "voter id",
    "WARD_NUMBER": "hospital ward number",
}

LABELS = sorted(LABEL_TEXT)
TEXT_TO_LABEL = {v: k for k, v in LABEL_TEXT.items()}

# Presidio's built-in entity names -> our schema. Unmapped dataset labels are
# entities Presidio cannot express at all.
PRESIDIO_MAP = {
    "PERSON": "PATIENT_NAME",
    "PHONE_NUMBER": "PHONE_NUMBER",
    "EMAIL_ADDRESS": "EMAIL_ADDRESS",
    "CREDIT_CARD": "CREDIT_CARD_NUMBER",
    "IP_ADDRESS": "IP_ADDRESS",
    "URL": "URL",
    "DATE_TIME": "DOB",
    "LOCATION": "DISTRICT",
    "IN_AADHAAR": "AADHAAR_NUMBER",
    "IN_PAN": "PAN_NUMBER",
    "IN_VOTER": "VOTER_ID",
    "IN_PASSPORT": "PASSPORT_NUMBER",
    "IN_VEHICLE_REGISTRATION": "VEHICLE_REGISTRATION",
    "US_DRIVER_LICENSE": "DRIVING_LICENCE",
    "US_BANK_NUMBER": "BANK_ACCOUNT_NUMBER",
    "US_ITIN": "TAX_ID",
}

if __name__ == "__main__":
    print(f"{len(LABELS)} labels")
    for k in LABELS:
        print(f"  {k:<28} -> {LABEL_TEXT[k]}")


# LiquidAI/LFM2.5-Encoder-350M-PII-Detector uses its own 27-type taxonomy. Map it onto
# the indicphi schema so it can be scored on the same footing as every other tool.
#
# Two honest caveats this mapping cannot remove:
#   * its taxonomy is coarser -- one `identity.person_name` covers PATIENT_NAME,
#     DOCTOR_NAME, ASHA_WORKER_NAME and RELATIVE_NAME, so it cannot distinguish roles
#     that indicphi separates. Strict F1 penalises that; character-level leakage does
#     not, which is why leakage is the fairer number for this comparison.
#   * India-specific identifiers (ABHA, Aadhaar, BPL ration card, ASHA worker) and
#     administrative geography (VILLAGE, DISTRICT, WARD/BED) have no counterpart at
#     all. Those are simply unreachable for it.
LIQUID_PII_MAP = {
    "contact.address": "RESIDENTIAL_ADDRESS",
    "contact.email": "EMAIL_ADDRESS",
    "contact.ip_address": "IP_ADDRESS",
    "contact.phone": "PHONE_NUMBER",
    "contact.postal_code": "PIN_CODE",
    "device.mac_address": "MAC_ADDRESS",
    "financial.bank_account": "BANK_ACCOUNT_NUMBER",
    "financial.credit_card": "CREDIT_CARD_NUMBER",
    "financial.iban": "BANK_ACCOUNT_NUMBER",
    "financial.swift_bic": "IFSC_CODE",
    "healthcare.medical_record": "MRN",
    "identity.date_of_birth": "DOB",
    "identity.drivers_license": "DRIVING_LICENCE",
    "identity.national_id": "AADHAAR_NUMBER",
    "identity.passport": "PASSPORT_NUMBER",
    "identity.person_name": "PATIENT_NAME",  # coarse: see note above
    "identity.ssn": "PAN_NUMBER",
    "online.url": "URL",
    "org.company_name": "HOSPITAL_NAME",
    "special.religion": "RELIGION",
    # deliberately unmapped: healthcare.condition / .medication (clinical content, not
    # PII in this schema), credential.*, legal.case_number, location.gps_coordinates,
    # online.username, special.political -- indicphi has no equivalent label.
}

# Person-role labels the detector collapses into one class. Used to score it under a
# role-agnostic view, so it is not punished purely for having a coarser taxonomy.
PERSON_ROLE_LABELS = {
    "PATIENT_NAME", "DOCTOR_NAME", "ASHA_WORKER_NAME", "RELATIVE_NAME",
}
