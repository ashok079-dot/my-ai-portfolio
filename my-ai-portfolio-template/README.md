# Property Finder

A Streamlit property-listings app. Upload a CSV, preview listings, filter them
from a buyer sentence, compare a selected listing's price per sq ft with its
locality average, and generate a 70-word listing description.

## Dataset

The bundled sample is `data/property_listings.csv`, copied from the supplied
`property_listings.csv`. Its source was provided with this project; no external
dataset source was specified. Required columns are `listing_id`, `locality`,
`bhk`, `area_sqft`, `price_lakhs`, `furnishing`, and `amenities`.

The app validates these fields and computes price per sq ft as
`price_lakhs * 100000 / area_sqft`. Locality averages and all filtering are
computed with pandas, not by the model.

## Run locally

1. Install dependencies with `pip install -r requirements.txt`.
2. Copy `.env.example` to `.env` and set `GROQ_API_KEY` to your own Groq API key.
   The example file contains no usable key.
3. Optionally set `GROQ_MODEL`; the default is `llama-3.3-70b-versatile`.
4. Start with `streamlit run app.py`. The bundled sample loads automatically;
   uploading another CSV replaces it for the current session.

Never commit `.env` or put an API key in application code. The `.gitignore`
excludes `.env`.

## AI workflow and prompts

The app calls Groq only for buyer-requirement extraction and listing-description
generation. The prompts are maintained in `prompts/`. Buyer filters are checked
against the dataset's allowed categories and then applied with pandas. Prompts
send only the buyer sentence plus available category values, or the selected
listing's fields; the complete CSV is never sent. Price comparisons are
calculated and explained deterministically in the app.

Model: `llama-3.3-70b-versatile` (configurable with `GROQ_MODEL`).

## Streamlit Community Cloud

Deploy this project from its repository with `app.py` as the entry point. Add
`GROQ_API_KEY` (and optionally `GROQ_MODEL`) in the app's **Settings → Secrets**;
do not add the key to the repository. The live app link is pending deployment.

## Verification and responsible use

- Test results: not run, as requested.
- Improvement and re-test: not performed because execution and testing were
  explicitly excluded; no pass/fail claims are made.
- AI output is validated for JSON shape, known filter values, and exactly 70
  description words. API and invalid-output errors are surfaced in the UI.
- AI does not calculate counts, totals, averages, or filters. Descriptions are
  limited to supplied listing facts; verify listing details independently.
- Property listings and price comparisons are informational, not appraisals or
  investment advice.
