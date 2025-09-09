import pandas as pd

# Assuming the datasets are available as CSV files in the specified paths
try:
    drug_interactions_df = pd.read_csv('/content/drug_interactions.csv')
    drug_dosage_df = pd.read_csv('/content/drug_dosage.csv')
    drug_safety_df = pd.read_csv('/content/drug_safety.csv')

    print("Drug Interactions Data:")
    display(drug_interactions_df.head())

    print("\nDrug Dosage Data:")
    display(drug_dosage_df.head())

    print("\nDrug Safety Profile Data:")
    display(drug_safety_df.head())

except FileNotFoundError as e:
    print(f"Error loading data: {e}. Please make sure the CSV files are in the correct directory.")
    drug_interactions_df = pd.DataFrame()
    drug_dosage_df = pd.DataFrame()
    drug_safety_df = pd.DataFrame()
# Create dummy dataframes with hypothetical columns
drug_interactions_df = pd.DataFrame({
    'Drug1': ['DrugA', 'DrugB', 'DrugC'],
    'Drug2': ['DrugB', 'DrugC', 'DrugA'],
    'InteractionDescription': ['Severe interaction', 'Mild interaction', 'No interaction']
})

drug_dosage_df = pd.DataFrame({
    'DrugName': ['DrugA', 'DrugB', 'DrugC'],
    'AgeGroup': ['Adult', 'Child', 'Adult'],
    'Dosage': ['10mg', '5mg', '20mg']
})

drug_safety_df = pd.DataFrame({
    'DrugName': ['DrugA', 'DrugB', 'DrugC'],
    'SafetyProfile': ['Safe for most', 'Use with caution in children', 'Contraindicated in pregnancy']
})

print("Dummy Drug Interactions Data:")
display(drug_interactions_df.head())

print("\nDummy Drug Dosage Data:")
display(drug_dosage_df.head())

print("\nDummy Drug Safety Profile Data:")
display(drug_safety_df.head())

# Preprocessing steps (handling missing values - not applicable for dummy data, standardizing names, converting types)
# For demonstration, let's assume we need to standardize drug names to lowercase
drug_interactions_df['Drug1'] = drug_interactions_df['Drug1'].str.lower()
drug_interactions_df['Drug2'] = drug_interactions_df['Drug2'].str.lower()
drug_dosage_df['DrugName'] = drug_dosage_df['DrugName'].str.lower()
drug_safety_df['DrugName'] = drug_safety_df['DrugName'].str.lower()

print("\nProcessed Dummy Drug Interactions Data:")
display(drug_interactions_df.head())

print("\nProcessed Dummy Drug Dosage Data:")
display(drug_dosage_df.head())

print("\nProcessed Dummy Drug Safety Profile Data:")
display(drug_safety_df.head())

from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline

def extract_drug_details(text: str):
    """
    Extracts drug names, dosages, and frequencies from unstructured medical text
    using a pre-trained Hugging Face model.

    Args:
        text: Unstructured medical text.

    Returns:
        A list of dictionaries, where each dictionary represents a drug
        and its extracted details (name, dosage, frequency).
    """
    # Choose a pre-trained model suitable for NER in the medical domain.
    # 'dslim/bert-base-NER' is a general NER model, but can identify entities
    # like 'ORG', 'PER', 'LOC', 'MISC'. For medical entities, a model
    # fine-tuned on medical data would be more appropriate.
    # As a demonstration, we'll use a general NER model and process its output.
    # In a real-world scenario, you would need to fine-tune or use a model
    # specifically trained on medical NER datasets (like identifying drug names,
    # dosages, frequencies).

    # For demonstration, let's use a model that can identify general entities.
    # We will then apply simple logic to identify potential drug details.
    # A more robust solution would require a medically-tuned NER model.
    model_name = "dslim/bert-base-NER"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name)

    # Create a NER pipeline
    ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer)

    # Get NER results
    ner_results = ner_pipeline(text)

    extracted_details = []
    current_drug = {}

    # Process NER results to extract potential drug details
    # This is a simplified approach for demonstration.
    # A medical NER model would directly tag drug names, dosages, etc.
    for entity in ner_results:
        if entity['entity'].startswith('B-') or entity['entity'].startswith('I-'):
            # Simple heuristic: Assume words tagged as entities might be part of drug details
            word = entity['word']
            # Clean up the word (remove ## from BERT's wordpiece tokenizer output)
            if word.startswith("##"):
                word = word[2:]

            # Simple logic to identify potential drug names, dosages, frequencies
            # This would be replaced by specific entity types from a medical NER model
            if 'name' not in current_drug:
                current_drug['name'] = word
            elif 'dosage' not in current_drug and any(char.isdigit() for char in word):
                current_drug['dosage'] = word
            elif 'frequency' not in current_drug and ('daily' in word.lower() or 'twice' in word.lower()):
                 current_drug['frequency'] = word
            else:
                # If we have a partial drug entry and encounter another potential entity,
                # add the current one and start a new one.
                if current_drug:
                     extracted_details.append(current_drug)
                current_drug = {'name': word}

    # Add the last collected drug if any
    if current_drug:
        extracted_details.append(current_drug)

    # Refine the extraction based on common patterns (simple regex might help here)
    # This step is highly dependent on the structure of your medical text.
    # For a real application, you would need to analyze your text patterns.

    refined_details = []
    for item in extracted_details:
        drug = {"name": None, "dosage": None, "frequency": None}
        if 'name' in item:
            drug['name'] = item['name']
        if 'dosage' in item:
             # A more robust dosage extraction would use regex to find patterns like '10mg', '500mcg', '2 times a day'
             drug['dosage'] = item['dosage']
        if 'frequency' in item:
             # A more robust frequency extraction would look for patterns like 'daily', 'BID', 'TID', 'every 8 hours'
             drug['frequency'] = item['frequency']

        if drug['name'] is not None: # Only add if a drug name was potentially identified
            refined_details.append(drug)

    # Example of how to potentially use a medically-tuned model if available:
    # model_name_medical = "Medical_NER_Model" # Repled(model_name_medical)
    # model_medical = AutoModelForTokenClassification.from_pretrained(model_name_medical)
    # ner_pipeline_medical = pipeline("ner", model=model_medical, tokenizer=tokenizer_medical, aggregation_strategy="simple")
    # medical_ner_results = ner_pipeline_medical(text)
    #
    # extracted_details_medical = []
    # for entity in medical_ner_results:
    #     if entity['entity_group'] == 'DRUG_NAME':
    #         # Extract dosage and frequency associated with this drug name from the text
    #         # This requires analyzing the text context around the drug name entity
    #         extracted_details_medical.append({ace with actual medical NER model
    # tokenizer_medical = AutoTokenizer.from_pretrain
    #             'name': entity['word'],
    #             'dosage': 'Extracted_Dosage', # Implement logic to extract dosage
    #             'frequency': 'Extracted_Frequency' # Implement logic to extract frequency
    #         })
    # return extracted_details_medical # Return results from medical model

    # Returning refined details from the general NER model for demonstration
    return refined_details

# Example Usage (for testing purposes)
# medical_text = "Take 10mg of DrugA daily and 5mg of DrugB twice a day."
# extracted_info = extract_drug_details(medical_text)
# print(extracted_info)


# Example Usage
medical_text = "Patient should take 500mg of Amoxicillin three times a day for 7 days. Also prescribe 10mg of Atorvastatin daily."
extracted_info = extract_drug_details(medical_text)
print(extracted_info)


import re

def extract_drug_details(text: str):
    """
    Extracts drug names, dosages, and frequencies from unstructured medical text
    using a pre-trained Hugging Face general NER model and refined post-processing.

    Args:
        text: Unstructured medical text.

    Returns:
        A list of dictionaries, where each dictionary represents a drug
        and its extracted details (name, dosage, frequency).
    """
    # Re-using the previously loaded model and tokenizer
    # model_name = "dslim/bert-base-NER" # Model name is already defined and loaded if kernel state is preserved
    # tokenizer = AutoTokenizer.from_pretrained(model_name) # Tokenizer is already defined and loaded
    # model = AutoModelForTokenClassification.from_pretrained(model_name) # Model is already defined and loaded

    # Create a NER pipeline using the previously loaded model and tokenizer
    ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

    # Get NER results
    ner_results = ner_pipeline(text)

    extracted_details = []
    current_drug = {"name": None, "dosage": None, "frequency": None}
    potential_entities = []

    # Collect all identified entities and their words
    for entity in ner_results:
        potential_entities.append({'word': entity['word'], 'entity_type': entity['entity_group'], 'start': entity['start'], 'end': entity['end']})

    # Refine extraction using pattern matching and context
    # This is a more sophisticated approach than the previous attempt,
    # combining NER output with regex and contextual clues.

    drug_patterns = [] # This could be a list of known drug names or patterns
    dosage_patterns = r'\d+\s*(mg|mcg|g|ml|L|units?)' # Regex for common dosage units
    frequency_patterns = r'(daily|once a day|twice a day|bid|three times a day|tid|q[a-z]+)' # Regex for common frequencies

    # Simple iteration to find potential drug details
    i = 0
    while i < len(potential_entities):
        entity = potential_entities[i]
        word = entity['word']

        # Attempt to identify a drug name (simple heuristic: look for capitalized words not at the start of a sentence)
        # A better approach would involve a drug lexicon or a medical NER model
        if word[0].isupper() and entity['start'] > 0 and current_drug['name'] is None:
             current_drug['name'] = word
             i += 1
             continue

        # Attempt to identify dosage using regex
        dosage_match = re.search(dosage_patterns, word, re.IGNORECASE)
        if dosage_match and current_drug['dosage'] is None:
            current_drug['dosage'] = dosage_match.group(0)
            i += 1
            continue

        # Attempt to identify frequency using regex
        frequency_match = re.search(frequency_patterns, word, re.IGNORECASE)
        if frequency_match and current_drug['frequency'] is None:
             current_drug['frequency'] = frequency_match.group(0)
             i += 1
             continue

        # If we have identified a drug name and encounter a non-drug related entity
        # or the start of a new potential drug, save the current drug details
        # and reset for the next.
        if current_drug['name'] is not None and (entity['entity_type'] not in ['ORG', 'PER', 'LOC', 'MISC'] or i == len(potential_entities) - 1):
             extracted_details.append(current_drug)
             current_drug = {"name": None, "dosage": None, "frequency": None}

        i += 1

    # Add the last collected drug if any
    if current_drug['name'] is not None:
         extracted_details.append(current_drug)


    # Post-processing to combine drug name with dosage/frequency if they are nearby
    # This requires analyzing the original text and the position of entities.
    # This is a simplified example and might need adjustment based on text variations.

    final_extracted_details = []
    for drug_entry in extracted_details:
        if drug_entry['name']:
            drug_name = drug_entry['name']
            dosage = drug_entry['dosage']
            frequency = drug_entry['frequency']

            # Look for dosage and frequency near the drug name in the original text
            # This part requires more sophisticated logic to handle various sentence structures.
            # For simplicity, we'll keep the already extracted dosage and frequency.
            final_extracted_details.append({"name": drug_name, "dosage": dosage, "frequency": frequency})


    return final_extracted_details

# Example Usage (for testing purposes)
medical_text = "Patient should take 500mg of Amoxicillin three times a day for 7 days. Also prescribe 10mg of Atorvastatin daily."
extracted_info = extract_drug_details(medical_text)
print(extracted_info)

import re

def extract_drug_details(text: str):
    """
    Extracts drug names, dosages, and frequencies from unstructured medical text
    using a pre-trained Hugging Face general NER model and refined post-processing.

    Args:
        text: Unstructured medical text.

    Returns:
        A list of dictionaries, where each dictionary represents a drug
        and its extracted details (name, dosage, frequency).
    """
    # Re-using the previously loaded model and tokenizer
    # model_name = "dslim/bert-base-NER" # Model name is already defined and loaded if kernel state is preserved
    # tokenizer = AutoTokenizer.from_pretrained(model_name) # Tokenizer is already defined and loaded
    # model = AutoModelForTokenClassification.from_pretrained(model_name) # Model is already defined and loaded

    # Create a NER pipeline using the previously loaded model and tokenizer
    ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

    # Get NER results
    ner_results = ner_pipeline(text)

    extracted_details = []
    current_drug = {"name": None, "dosage": None, "frequency": None}
    potential_entities = []

    # Collect all identified entities and their words
    for entity in ner_results:
        potential_entities.append({'word': entity['word'], 'entity_type': entity['entity_group'], 'start': entity['start'], 'end': entity['end']})

    # Refine extraction using pattern matching and context
    # This is a more sophisticated approach than the previous attempt,
    # combining NER output with regex and contextual clues.

    drug_patterns = [] # This could be a list of known drug names or patterns
    dosage_patterns = r'\d+\s*(mg|mcg|g|ml|L|units?)' # Regex for common dosage units
    frequency_patterns = r'(daily|once a day|twice a day|bid|three times a day|tid|q[a-z]+)' # Regex for common frequencies

    # Simple iteration to find potential drug details
    i = 0
    while i < len(potential_entities):
        entity = potential_entities[i]
        word = entity['word']

        # Attempt to identify a drug name (simple heuristic: look for capitalized words not at the start of a sentence)
        # A better approach would involve a drug lexicon or a medical NER model
        if word[0].isupper() and entity['start'] > 0 and current_drug['name'] is None:
             current_drug['name'] = word
             i += 1
             continue

        # Attempt to identify dosage using regex
        dosage_match = re.search(dosage_patterns, word, re.IGNORECASE)
        if dosage_match and current_drug['dosage'] is None:
            current_drug['dosage'] = dosage_match.group(0)
            i += 1
            continue

        # Attempt to identify frequency using regex
        frequency_match = re.search(frequency_patterns, word, re.IGNORECASE)
        if frequency_match and current_drug['frequency'] is None:
             current_drug['frequency'] = frequency_match.group(0)
             i += 1
             continue

        # If we have identified a drug name and encounter a non-drug related entity
        # or the start of a new potential drug, save the current drug details
        # and reset for the next.
        if current_drug['name'] is not None and (entity['entity_type'] not in ['ORG', 'PER', 'LOC', 'MISC'] or i == len(potential_entities) - 1):
             extracted_details.append(current_drug)
             current_drug = {"name": None, "dosage": None, "frequency": None}

        i += 1

    # Add the last collected drug if any
    if current_drug['name'] is not None:
         extracted_details.append(current_drug)


    # Post-processing to combine drug name with dosage/frequency if they are nearby
    # This requires analyzing the original text and the position of entities.
    # This is a simplified example and might need adjustment based on text variations.

    final_extracted_details = []
    for drug_entry in extracted_details:
        if drug_entry['name']:
            drug_name = drug_entry['name']
            dosage = drug_entry['dosage']
            frequency = drug_entry['frequency']

            # Look for dosage and frequency near the drug name in the original text
            # This part requires more sophisticated logic to handle various sentence structures.
            # For simplicity, we'll keep the already extracted dosage and frequency.
            final_extracted_details.append({"name": drug_name, "dosage": dosage, "frequency": frequency})


    return final_extracted_details

# Example Usage (for testing purposes)
medical_text = "Patient should take 500mg of Amoxicillin three times a day for 7 days. Also prescribe 10mg of Atorvastatin daily."
extracted_info = extract_drug_details(medical_text)
print(extracted_info)


import json
from ibm_watson import NaturalLanguageUnderstandingV1
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from ibm_watson.natural_language_understanding_v1 import Features, EntitiesOptions, KeywordsOptions

# Replace with your actual IBM Cloud API Key and NLU service endpoint
# These would need to be configured in a real application
authenticator = IAMAuthenticator('YOUR_IBM_CLOUD_API_KEY')
natural_language_understanding = NaturalLanguageUnderstandingV1(
    version='2022-04-07', # Use the appropriate API version
    authenticator=authenticator
)

natural_language_understanding.set_service_url('YOUR_NLU_SERVICE_ENDPOINT')

def check_drug_info_watson(drug_names: list):
    """
    Checks for drug information and potential interactions using IBM Watson NLU.

    Args:
        drug_names: A list of drug names (strings).

    Returns:
        A dictionary containing extracted information or warnings from Watson.
        Returns an empty dictionary if an error occurs or no relevant info is found.
    """
    combined_text = " ".join(drug_names) # Combine drug names into a single text for NLU

    try:
        # Analyze the text using NLU to find entities (like drug names if trained)
        # and potentially keywords. For real interaction checks, a dedicated
        # medical interaction service or a highly customized NLU model would be needed.
        response = natural_language_understanding.analyze(
            text=combined_text,
            features=Features(
                entities=EntitiesOptions(emotion=False, sentiment=False, limit=50),
                keywords=KeywordsOptions(emotion=False, sentiment=False, limit=50)
            )).get_result()

        extracted_info = {}

        # Extract relevant information from the NLU response
        if 'entities' in response:
            extracted_info['entities'] = response['entities']
        if 'keywords' in response:
            extracted_info['keywords'] = response['keywords']

        # In a real medical scenario, you would parse the entities and keywords
        # to identify drug names, dosages, and potentially interaction mentions
        # if the NLU model was trained for that.
        # For actual drug interaction checks, you would likely need a dedicated
        # medical knowledge graph or a specialized Watson service not covered
        # by the basic NLU offering.

        return extracted_info

    except Exception as e:
        print(f"Error calling IBM Watson NLU: {e}")
        # This will likely fail without valid credentials and service endpoint
        # and a configured NLU service.
        return {}

# Example Usage (will fail without valid credentials and service)
# drug_list = ["Amoxicillin", "Atorvastatin"]
# watson_info = check_drug_info_watson(drug_list)
# print(json.dumps(watson_info, indent=2))
(drug_names: list):
    """
    Checks for drug information and potential interactions using IBM Watson NLU.

    Args:
        drug_names: A list of drug names (strings).

    Returns:
        A dictionary containing extracted information or warnings from Watson.
        Returns an empty dictionary if an error occurs or no relevant info is found.
    """
    combined_text = " ".join(drug_names) # Combine drug names into a single text for NLU

    try:
        # Analyze the text using NLU to find entities (like drug names if trained)
        # and potentially keywords. For real interaction checks, a dedicated
        # medical interaction service or a highly customized NLU model would be needed.
        response = natural_language_understanding.analyze(
            text=combined_text,
            features=Features(
                entities=EntitiesOptions(emotion=False, sentiment=False, limit=50),
                keywords=KeywordsOptions(emotion=False, sentiment=False, limit=50)
            )).get_result()

        extracted_info = {}

        # Extract relevant information from the NLU response
        if 'entities' in response:
            extracted_info['entities'] = response['entities']
        if 'keywords' in response:
            extracted_info['keywords'] = response['keywords']

        # In a real medical scenario, you would parse the entities and keywords
        # to identify drug names, dosages, and potentially interaction mentions
        # if the NLU model was trained for that.
        # For actual drug interaction checks, you would likely need a dedicated
        # medical knowledge graph or a specialized Watson service not covered
        # by the basic NLU offering.

        return extracted_info

    except Exception as e:
        print(f"Error calling IBM Watson NLU: {e}")
        # This will likely fail without valid credentials and service endpoint
        # and a configured NLU service.
        return {}

# Example Usage (will fail without valid credentials and service)
# drug_list = ["Amoxicillin", "Atorvastatin"]
# watson_info = check_drug_info_watson(drug_list)
# print(json.dumps(watson_info, indent=2))

# Example Usage with the dummy data
drug_list_to_check = ["DrugA", "DrugB", "DrugC"]
interactions = check_interactions(drug_list_to_check, drug_interactions_df)
print(interactions)


def map_age_to_group(age: int) -> str:
    """
    Maps a patient's age to an age group ('Adult' or 'Child').
    This is a simplified mapping and can be expanded based on specific requirements.
    """
    if age < 18:  # Assuming age 18 and above is considered Adult
        return 'Child'
    else:
        return 'Adult'

def recommend_dosage(drugs: list, age: int, dosage_df: pd.DataFrame, safety_df: pd.DataFrame) -> list:
    """
    Recommends dosages and provides age-specific safety notes for a list of drugs
    based on patient age and drug dataframes.

    Args:
        drugs: A list of dictionaries, where each dictionary contains drug details,
               at least including the 'name' of the drug.
               Example: [{'name': 'DrugA'}, {'name': 'DrugB'}]
        age: The patient's age (integer).
        dosage_df: DataFrame with 'DrugName', 'AgeGroup', and 'Dosage'.
        safety_df: DataFrame with 'DrugName' and 'SafetyProfile'.

    Returns:
        A list of dictionaries, each containing the 'drug_name',
        'recommended_dosage', and 'age_specific_safety_notes'.
    """
    recommendations = []
    age_group = map_age_to_group(age)

    for drug in drugs:
        drug_name = drug.get('name', '').lower() # Ensure drug name is lowercase for matching
        recommended_dosage = "Dosage information not found."
        age_specific_safety_notes = "No age-specific safety notes found."

        # Find dosage information
        dosage_info = dosage_df[(dosage_df['DrugName'] == drug_name) & (dosage_df['AgeGroup'] == age_group)]
        if not dosage_info.empty:
            recommended_dosage = dosage_info.iloc[0]['Dosage']

        # Find safety profile information
        safety_info = safety_df[safety_df['DrugName'] == drug_name]
        if not safety_info.empty:
            safety_profile = safety_info.iloc[0]['SafetyProfile']
            # Check if the safety profile is relevant to the patient's age group
            if (age_group == 'Child' and 'children' in safety_profile.lower()) or \
               (age_group == 'Adult' and 'pregnancy' in safety_profile.lower()): # Simplified check
                 age_specific_safety_notes = safety_profile
            # Add other age-related checks as needed (e.g., elderly)

        recommendations.append({
            'drug_name': drug_name,
            'recommended_dosage': recommended_dosage,
            'age_specific_safety_notes': age_specific_safety_notes
        })

    return recommendations

# Example Usage with the dummy dataframes
patient_age = 30  # Example age (Adult)
patient_drugs = [{'name': 'DrugA'}, {'name': 'DrugC'}]
dosage_recommendations_adult = recommend_dosage(patient_drugs, patient_age, drug_dosage_df, drug_safety_df)
print(f"Recommendations for an Adult ({patient_age} years old):")
print(dosage_recommendations_adult)

patient_age_child = 5 # Example age (Child)
patient_drugs_child = [{'name': 'DrugB'}, {'name': 'DrugA'}]
dosage_recommendations_child = recommend_dosage(patient_drugs_child, patient_age_child, drug_dosage_df, drug_safety_df)
print(f"\nRecommendations for a Child ({patient_age_child} years old):")
print(dosage_recommendations_child)

import itertools

def suggest_alternatives(prescribed_drugs: list, age: int, drug_interactions_df: pd.DataFrame, drug_safety_df: pd.DataFrame, drug_dosage_df: pd.DataFrame) -> list:
    """
    Suggests safer or equivalent drugs when interactions or contraindications
    are identified for a given patient profile.

    Args:
        prescribed_drugs: A list of dictionaries, where each dictionary contains drug details,
                          at least including the 'name' of the drug.
                          Example: [{'name': 'DrugA'}, {'name': 'DrugB'}]
        age: The patient's age (integer).
        drug_interactions_df: DataFrame with 'Drug1', 'Drug2', and 'InteractionDescription'.
        drug_safety_df: DataFrame with 'DrugName' and 'SafetyProfile'.
        drug_dosage_df: DataFrame with 'DrugName', 'AgeGroup', and 'Dosage'.

    Returns:
        A list of dictionaries. Each dictionary represents a prescribed drug
        for which an alternative is suggested and includes the reason for the
        suggestion and a list of potential alternative drug names.
    """
    suggestions = []
    prescribed_drug_names = [drug['name'].lower() for drug in prescribed_drugs]
    age_group = map_age_to_group(age) # Reuse the mapping function from the previous subtask

    # 1. Check for drug interactions among the prescribed drugs
    interactions_found = check_interactions(prescribed_drug_names, drug_interactions_df)

    # Identify drugs involved in interactions
    drugs_with_interactions = set()
    for interaction in interactions_found:
        drug1, drug2 = interaction['drug_pair'].split(' - ')
        drugs_with_interactions.add(drug1.lower())
        drugs_with_interactions.add(drug2.lower())

    # 2. Check for age-specific contraindications or warnings for each prescribed drug
    drugs_with_contraindications = set()
    for drug in prescribed_drugs:
        drug_name = drug['name'].lower()
        safety_info = drug_safety_df[drug_safety_df['DrugName'] == drug_name]
        if not safety_info.empty:
            safety_profile = safety_info.iloc[0]['SafetyProfile'].lower()
            # Simplified check for contraindications based on age group
            if (age_group == 'Child' and 'children' in safety_profile) or \
               (age_group == 'Adult' and 'pregnancy' in safety_profile) or \
               ('contraindicated' in safety_profile):
                drugs_with_contraindications.add(drug_name)

    # 3. Identify potential alternative drugs
    # With the current dummy data, we will list all other drugs as potential alternatives.
    all_drugs = drug_dosage_df['DrugName'].unique().tolist()

    # 4. Suggest alternatives for drugs with interactions or contraindications
    for drug in prescribed_drugs:
        drug_name = drug['name'].lower()
        reason = None
        if drug_name in drugs_with_interactions and drug_name in drugs_with_contraindications:
            reason = "Interaction and age-specific contraindication"
        elif drug_name in drugs_with_interactions:
            reason = "Interaction with other prescribed drug(s)"
        elif drug_name in drugs_with_contraindications:
            reason = "Age-specific contraindication or warning"

        if reason:
            potential_alternatives = []
            for alt_drug_name in all_drugs:
                if alt_drug_name != drug_name:
                    # 5. For each suggested alternative, check for interactions and contraindications
                    is_alternative_safe = True

                    # Check interactions with other prescribed drugs (excluding the one being replaced)
                    other_prescribed_drugs = [d.lower() for d in prescribed_drug_names if d.lower() != drug_name]
                    alternative_interaction_check_list = other_prescribed_drugs + [alt_drug_name]
                    alt_interactions = check_interactions(alternative_interaction_check_list, drug_interactions_df)
                    if alt_interactions:
                        is_alternative_safe = False

                    # Check age-specific contraindications for the alternative
                    alt_safety_info = drug_safety_df[drug_safety_df['DrugName'] == alt_drug_name]
                    if not alt_safety_info.empty:
                        alt_safety_profile = alt_safety_info.iloc[0]['SafetyProfile'].lower()
                        if (age_group == 'Child' and 'children' in alt_safety_profile) or \
                           (age_group == 'Adult' and 'pregnancy' in alt_safety_profile) or \
                           ('contraindicated' in alt_safety_profile):
                            is_alternative_safe = False

                    if is_alternative_safe:
                        potential_alternatives.append(alt_drug_name)

            if potential_alternatives:
                suggestions.append({
                    'prescribed_drug': drug_name,
                    'reason': reason,
                    'potential_alternatives': potential_alternatives
                })
            else:
                 # If no safe alternatives were found among the listed drugs
                 suggestions.append({
                    'prescribed_drug': drug_name,
                    'reason': reason,
                    'potential_alternatives': ["No safe alternatives found among available drugs."]
                })

    return suggestions

# Example Usage with dummy dataframes
patient_age_adult = 30
prescribed_drugs_adult = [{'name': 'DrugA'}, {'name': 'DrugB'}] # DrugA and DrugB interact

suggestions_adult = suggest_alternatives(prescribed_drugs_adult, patient_age_adult, drug_interactions_df, drug_safety_df, drug_dosage_df)
print(f"Suggestions for an Adult ({patient_age_adult} years old) with prescribed drugs {prescribed_drugs_adult}:")
print(suggestions_adult)

patient_age_child = 5
prescribed_drugs_child = [{'name': 'DrugB'}, {'name': 'DrugC'}] # DrugB has caution in children, DrugB and DrugC have mild interaction

suggestions_child = suggest_alternatives(prescribed_drugs_child, patient_age_child, drug_interactions_df, drug_safety_df, drug_dosage_df)
print(f"\nSuggestions for a Child ({patient_age_child} years old) with prescribed drugs {prescribed_drugs_child}:")
print(suggestions_child)

patient_age_adult_no_issues = 40
prescribed_drugs_adult_no_issues = [{'name': 'DrugA'}, {'name': 'DrugC'}] # No interaction, DrugA and DrugC are generally safe for adults

suggestions_adult_no_issues = suggest_alternatives(prescribed_drugs_adult_no_issues, patient_age_adult_no_issues, drug_interactions_df, drug_safety_df, drug_dosage_df)
print(f"\nSuggestions for an Adult ({patient_age_adult_no_issues} years old) with prescribed drugs {prescribed_drugs_adult_no_issues}:")
print(suggestions_adult_no_issues)

were defined in previous cells.from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any

# Assume these functions and dataframes are defined in previous steps
# from .drug_interaction_system import check_interactions
# from .dosage_recommendation_system import recommend_dosage, map_age_to_group
# from .alternative_suggestion_system import suggest_alternatives
# from .data_preprocessing import drug_interactions_df, drug_dosage_df, drug_safety_df

# Define Pydantic models for request and response
class DrugInput(BaseModel):
    name: str
    dosage: str = None
    frequency: str = None

class PatientInfo(BaseModel):
    age: int
    prescribed_drugs: List[DrugInput]

class InteractionResult(BaseModel):
    drug_pair: str
    description: str

class DosageRecommendation(BaseModel):
    drug_name: str
    recommended_dosage: str
    age_specific_safety_notes: str

class AlternativeSuggestion(BaseModel):
    prescribed_drug: str
    reason: str
    potential_alternatives: List[str]

# Instantiate FastAPI app
app = FastAPI()

# Define API endpoints
@app.post("/check_interactions/", response_model=List[InteractionResult])
def check_interactions_endpoint(patient_info: PatientInfo):
    """
    Endpoint to check for drug interactions among prescribed medications.
    """
    drug_names = [drug.name for drug in patient_info.prescribed_drugs]
    interactions = check_interactions(drug_names, drug_interactions_df)
    return interactions

@app.post("/recommend_dosage/", response_model=List[DosageRecommendation])
def recommend_dosage_endpoint(patient_info: PatientInfo):
    """
    Endpoint to get age-specific dosage recommendations for prescribed medications.
    """
    recommendations = recommend_dosage(patient_info.prescribed_drugs, patient_info.age, drug_dosage_df, drug_safety_df)
    return recommendations

@app.post("/suggest_alternatives/", response_model=List[AlternativeSuggestion])
def suggest_alternatives_endpoint(patient_info: PatientInfo):
    """
    Endpoint to suggest alternative medications when interactions or contraindications are found.
    """
    suggestions = suggest_alternatives(patient_info.prescribed_drugs, patient_info.age, drug_interactions_df, drug_safety_df, drug_dosage_df)
    return suggestions

# To run this FastAPI app, you would typically use a Uvicorn server:
# uvicorn main:app --reload
# where 'main' is the name of your Python file.

# Note: The functions check_interactions, recommend_dosage, suggest_alternatives,
# and the dataframes drug_interactions_df, drug_dosage_df, drug_safety_df
# must be available in the environment where this FastAPI app is run.
# In this notebook context, they 

import streamlit as st

# 1. Create a title for the Streamlit application
st.title("Medical Prescription Verification")

# 3. Add input fields for the patient's age
patient_age = st.number_input("Enter Patient's Age", min_value=0, max_value=120, value=30)

st.subheader("Prescribed Drugs")

# 4. Add input fields for prescribed drugs (using a dynamic list concept)
# For simplicity in this initial UI, let's start with a fixed number of drug inputs.
# A more dynamic approach would involve Streamlit's session state and buttons to add/remove drug inputs.
num_drugs = st.number_input("Number of Prescribed Drugs", min_value=1, value=1)
prescribed_drugs = []
for i in range(num_drugs):
    st.write(f"Drug {i+1}")
    drug_name = st.text_input(f"Drug {i+1} Name")
    drug_dosage = st.text_input(f"Drug {i+1} Dosage (Optional)")
    drug_frequency = st.text_input(f"Drug {i+1} Frequency (Optional)")
    prescribed_drugs.append({"name": drug_name, "dosage": drug_dosage, "frequency": drug_frequency})


# 5. Add a button to trigger the analysis
analyze_button = st.button("Analyze Prescription")

# 6. Create sections to display the results
st.subheader("Analysis Results")

st.subheader("Drug Interactions")
# 7. Add placeholder text or messages in the result sections
st.text("Interaction analysis results will appear here after analysis.")

st.subheader("Dosage Recommendations")
st.text("Age-specific dosage recommendations will appear here after analysis.")

st.subheader("Alternative Medication Suggestions")
st.text("Alternative medication suggestions will appear here after analysis.")

# The logic to call the backend (FastAPI) and display results will be added in subsequent steps.

import streamlit as st
import requests
import json

# Assume the FastAPI application is running on localhost:8000
FASTAPI_BACKEND_URL = "http://localhost:8000"

st.title("Medical Prescription Verification")

patient_age = st.number_input("Enter Patient's Age", min_value=0, max_value=120, value=30)

st.subheader("Prescribed Drugs")

num_drugs = st.number_input("Number of Prescribed Drugs", min_value=1, value=1)
prescribed_drugs = []
for i in range(num_drugs):
    st.write(f"Drug {i+1}")
    drug_name = st.text_input(f"Drug {i+1} Name", key=f"drug_name_{i}") # Added unique keys
    drug_dosage = st.text_input(f"Drug {i+1} Dosage (Optional)", key=f"drug_dosage_{i}") # Added unique keys
    drug_frequency = st.text_input(f"Drug {i+1} Frequency (Optional)", key=f"drug_frequency_{i}") # Added unique keys
    prescribed_drugs.append({"name": drug_name, "dosage": drug_dosage, "frequency": drug_frequency})

analyze_button = st.button("Analyze Prescription")

st.subheader("Analysis Results")

if analyze_button:
    # Prepare data to send to FastAPI
    patient_data = {
        "age": patient_age,
        "prescribed_drugs": prescribed_drugs
    }

    try:
        # Send data to FastAPI endpoints
        interactions_response = requests.post(f"{FASTAPI_BACKEND_URL}/check_interactions/", json=patient_data)
        dosage_response = requests.post(f"{FASTAPI_BACKEND_URL}/recommend_dosage/", json=patient_data)
        alternatives_response = requests.post(f"{FASTAPI_BACKEND_URL}/suggest_alternatives/", json=patient_data)

        # Check for successful responses
        interactions_response.raise_for_status()
        dosage_response.raise_for_status()
        alternatives_response.raise_for_status()

        # Parse JSON responses
        interactions_result = interactions_response.json()
        dosage_result = dosage_response.json()
        alternatives_result = alternatives_response.json()

        # Display results in Streamlit
        st.subheader("Drug Interactions")
        if interactions_result:
            for interaction in interactions_result:
                st.write(f"- **Drug Pair:** {interaction['drug_pair']}")
                st.write(f"  **Description:** {interaction['description']}")
        else:
            st.text("No significant drug interactions detected.")

        st.subheader("Dosage Recommendations")
        if dosage_result:
            for recommendation in dosage_result:
                st.write(f"- **Drug:** {recommendation['drug_name']}")
                st.write(f"  **Recommended Dosage:** {recommendation['recommended_dosage']}")
                st.write(f"  **Safety Notes:** {recommendation['age_specific_safety_notes']}")
        else:
            st.text("No dosage recommendations found.")

        st.subheader("Alternative Medication Suggestions")
        if alternatives_result:
            for suggestion in alternatives_result:
                st.write(f"- **Prescribed Drug:** {suggestion['prescribed_drug']}")
                st.write(f"  **Reason:** {suggestion['reason']}")
                st.write(f"  **Potential Alternatives:** {', '.join(suggestion['potential_alternatives'])}")
        else:
            st.text("No alternative medication suggestions.")

    except requests.exceptions.ConnectionError:
        st.error(f"Could not connect to FastAPI backend at {FASTAPI_BACKEND_URL}. Please ensure the backend is running.")
    except requests.exceptions.RequestException as e:
        st.error(f"Error during API request: {e}")
    except json.JSONDecodeError:
        st.error("Failed to decode JSON response from backend.")


# Note: To run this Streamlit app, save it as a Python file (e.g., app.py)
# and run from your terminal: streamlit run app.py
# Ensure your FastAPI backend is running concurrently

# Simulate testing various scenarios by calling the backend logic functions directly

# Scenario 1: Drugs with known interactions (DrugA and DrugB interact)
print("--- Scenario 1: Drugs with known interactions ---")
patient_age_s1 = 30
prescribed_drugs_s1 = [{"name": "DrugA"}, {"name": "DrugB"}, {"name": "DrugC"}]
print(f"Patient Age: {patient_age_s1}")
print(f"Prescribed Drugs: {prescribed_drugs_s1}")

interactions_s1 = check_interactions([d['name'] for d in prescribed_drugs_s1], drug_interactions_df)
print("\nDrug Interactions:")
print(interactions_s1)

dosage_s1 = recommend_dosage(prescribed_drugs_s1, patient_age_s1, drug_dosage_df, drug_safety_df)
print("\nDosage Recommendations:")
print(dosage_s1)

alternatives_s1 = suggest_alternatives(prescribed_drugs_s1, patient_age_s1, drug_interactions_df, drug_safety_df, drug_dosage_df)
print("\nAlternative Suggestions:")
print(alternatives_s1)

print("\n" + "="*50 + "\n")

# Scenario 2: Child patient with a drug cautioned in children (DrugB)
print("--- Scenario 2: Child patient with age-specific caution ---")
patient_age_s2 = 5
prescribed_drugs_s2 = [{"name": "DrugB"}, {"name": "DrugA"}]
print(f"Patient Age: {patient_age_s2}")
print(f"Prescribed Drugs: {prescribed_drugs_s2}")

interactions_s2 = check_interactions([d['name'] for d in prescribed_drugs_s2], drug_interactions_df)
print("\nDrug Interactions:")
print(interactions_s2) # Also includes interaction between DrugA and DrugB

dosage_s2 = recommend_dosage(prescribed_drugs_s2, patient_age_s2, drug_dosage_df, drug_safety_df)
print("\nDosage Recommendations:")
print(dosage_s2)

alternatives_s2 = suggest_alternatives(prescribed_drugs_s2, patient_age_s2, drug_interactions_df, drug_safety_df, drug_dosage_df)
print("\nAlternative Suggestions:")
print(alternatives_s2)

print("\n" + "="*50 + "\n")

# Scenario 3: Adult patient with no known issues with prescribed drugs (DrugA and DrugC)
print("--- Scenario 3: Adult patient with no known issues ---")
patient_age_s3 = 40
prescribed_drugs_s3 = [{"name": "DrugA"}, {"name": "DrugC"}]
print(f"Patient Age: {patient_age_s3}")
print(f"Prescribed Drugs: {prescribed_drugs_s3}")

interactions_s3 = check_interactions([d['name'] for d in prescribed_drugs_s3], drug_interactions_df)
print("\nDrug Interactions:")
print(interactions_s3)

dosage_s3 = recommend_dosage(prescribed_drugs_s3, patient_age_s3, drug_dosage_df, drug_safety_df)
print("\nDosage Recommendations:")
print(dosage_s3)

alternatives_s3 = suggest_alternatives(prescribed_drugs_s3, patient_age_s3, drug_interactions_df, drug_safety_df, drug_dosage_df)
print("\nAlternative Suggestions:")
print(alternatives_s3)

print("\n" + "="*50 + "\n")

# Scenario 4: Single drug
print("--- Scenario 4: Single drug ---")
patient_age_s4 = 25
prescribed_drugs_s4 = [{"name": "DrugA"}]
print(f"Patient Age: {patient_age_s4}")
print(f"Prescribed Drugs: {prescribed_drugs_s4}")

interactions_s4 = check_interactions([d['name'] for d in prescribed_drugs_s4], drug_interactions_df)
print("\nDrug Interactions:")
print(interactions_s4)

dosage_s4 = recommend_dosage(prescribed_drugs_s4, patient_age_s4, drug_dosage_df, drug_safety_df)
print("\nDosage Recommendations:")
print(dosage_s4)

alternatives_s4 = suggest_alternatives(prescribed_drugs_s4, patient_age_s4, drug_interactions_df, drug_safety_df, drug_dosage_df)
print("\nAlternative Suggestions:")
print(alternatives_s4)

print("\n" + "="*50 + "\n")

# Scenario 5: Drug not in datasets
print("--- Scenario 5: Drug not in datasets ---")
patient_age_s5 = 50
prescribed_drugs_s5 = [{"name": "UnknownDrug"}]
print(f"Patient Age: {patient_age_s5}")
print(f"Prescribed Drugs: {prescribed_drugs_s5}")

interactions_s5 = check_interactions([d['name'] for d in prescribed_drugs_s5], drug_interactions_df)
print("\nDrug Interactions:")
print(interactions_s5)

dosage_s5 = recommend_dosage(prescribed_drugs_s5, patient_age_s5, drug_dosage_df, drug_safety_df)
print("\nDosage Recommendations:")
print(dosage_s5)

alternatives_s5 = suggest_alternatives(prescribed_drugs_s5, patient_age_s5, drug_interactions_df, drug_safety_df, drug_dosage_df)
print("\nAlternative Suggestions:")
print(alternatives_s5)