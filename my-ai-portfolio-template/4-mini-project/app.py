import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import APIConnectionError, APIError, Groq


ROOT = Path(__file__).resolve().parent
SAMPLE_CSV = ROOT / "data" / "property_listings.csv"
REQUIRED_COLUMNS = {
    "listing_id",
    "locality",
    "bhk",
    "area_sqft",
    "price_lakhs",
    "furnishing",
    "amenities",
}
DESCRIPTION_COLUMNS = [
    "listing_id",
    "locality",
    "bhk",
    "area_sqft",
    "price_lakhs",
    "furnishing",
    "amenities",
]

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Property Finder", page_icon="🏠", layout="wide")
st.title("Property Finder")
st.write(
    "Explore property listings, translate your needs into filters, and generate "
    "a grounded description with Groq."
)


def prepare_data(source):
    try:
        data = pd.read_csv(source)
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as exc:
        raise ValueError("This file is empty or is not a valid CSV.") from exc

    if data.empty:
        raise ValueError("The CSV has headers but no property listings.")

    missing_columns = sorted(REQUIRED_COLUMNS - set(data.columns))
    if missing_columns:
        raise ValueError("Missing required columns: " + ", ".join(missing_columns))

    data = data.copy()
    for column in ("listing_id", "locality", "furnishing", "amenities"):
        data[column] = data[column].fillna("").astype("string").str.strip()
    for column in ("listing_id", "locality", "furnishing"):
        if data[column].eq("").any():
            raise ValueError(f"The '{column}' column contains blank values.")

    for column in ("bhk", "area_sqft", "price_lakhs"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if data[column].isna().any():
            raise ValueError(
                f"The '{column}' column must contain a numeric value for every listing."
            )
        if not data[column].map(math.isfinite).all():
            raise ValueError(f"The '{column}' column must contain finite values.")

    if (data["bhk"] < 1).any() or data["bhk"].mod(1).ne(0).any():
        raise ValueError("The 'bhk' column must contain positive whole numbers.")
    if (data["area_sqft"] <= 0).any():
        raise ValueError("The 'area_sqft' column must contain values greater than zero.")
    if (data["price_lakhs"] < 0).any():
        raise ValueError("The 'price_lakhs' column cannot contain negative values.")

    data["price_per_sqft"] = data["price_lakhs"] * 100000 / data["area_sqft"]
    return data


def load_groq_api_key():
    try:
        secret = st.secrets.get("GROQ_API_KEY")
    except FileNotFoundError:
        secret = None
    return secret or os.getenv("GROQ_API_KEY")


def load_prompt(name):
    return (ROOT / "prompts" / name).read_text(encoding="utf-8")


def call_groq_json(client, system_prompt, user_prompt):
    response = client.chat.completions.create(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )
    if not response.choices:
        raise ValueError("Groq returned an empty response.")
    content = response.choices[0].message.content
    try:
        result = json.loads(content)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Groq returned invalid JSON.") from exc
    if not isinstance(result, dict):
        raise ValueError("Groq's response must be a JSON object.")
    return result


def extract_buyer_filters(client, sentence, data):
    localities = sorted(data["locality"].dropna().unique().tolist())
    furnishing_types = sorted(data["furnishing"].dropna().unique().tolist())
    amenities = sorted(
        {
            amenity.strip()
            for value in data["amenities"].dropna()
            for amenity in value.split(";")
            if amenity.strip()
        }
    )
    user_prompt = json.dumps(
        {
            "buyer_sentence": sentence,
            "allowed_values": {
                "localities": localities,
                "furnishing_types": furnishing_types,
                "amenities": amenities,
            },
            "required_json_shape": {
                "locality": "string or null",
                "bhk": "positive integer or null",
                "max_price_lakhs": "positive number or null",
                "min_area_sqft": "positive number or null",
                "furnishing": "string or null",
                "amenities": "array of strings",
            },
        }
    )
    result = call_groq_json(
        client,
        load_prompt("buyer_requirements.txt"),
        user_prompt,
    )
    required_keys = {
        "locality",
        "bhk",
        "max_price_lakhs",
        "min_area_sqft",
        "furnishing",
        "amenities",
    }
    if set(result) != required_keys:
        raise ValueError("Groq's buyer filters did not match the required JSON fields.")

    locality = result["locality"]
    if locality is not None:
        if not isinstance(locality, str):
            raise ValueError("Groq returned an invalid locality filter.")
        locality_lookup = {item.casefold(): item for item in localities}
        if locality.casefold() not in locality_lookup:
            raise ValueError("Groq returned a locality not present in the listings.")
        result["locality"] = locality_lookup[locality.casefold()]

    furnishing = result["furnishing"]
    if furnishing is not None:
        if not isinstance(furnishing, str):
            raise ValueError("Groq returned an invalid furnishing filter.")
        furnishing_lookup = {item.casefold(): item for item in furnishing_types}
        if furnishing.casefold() not in furnishing_lookup:
            raise ValueError("Groq returned a furnishing type not present in the listings.")
        result["furnishing"] = furnishing_lookup[furnishing.casefold()]

    bhk = result["bhk"]
    if bhk is not None and (type(bhk) is not int or bhk < 1):
        raise ValueError("Groq returned an invalid BHK filter.")

    for field in ("max_price_lakhs", "min_area_sqft"):
        value = result[field]
        if value is not None:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"Groq returned an invalid {field} filter.")
            result[field] = float(value)

    if not isinstance(result["amenities"], list) or any(
        not isinstance(value, str) for value in result["amenities"]
    ):
        raise ValueError("Groq returned invalid amenity filters.")
    amenity_lookup = {item.casefold(): item for item in amenities}
    normalized_amenities = []
    for amenity in result["amenities"]:
        if amenity.casefold() not in amenity_lookup:
            raise ValueError("Groq returned an amenity not present in the listings.")
        normalized_amenities.append(amenity_lookup[amenity.casefold()])
    result["amenities"] = normalized_amenities
    return result


def filter_listings(data, filters):
    matches = data.copy()
    if filters["locality"] is not None:
        matches = matches.loc[matches["locality"].eq(filters["locality"])]
    if filters["bhk"] is not None:
        matches = matches.loc[matches["bhk"].eq(filters["bhk"])]
    if filters["max_price_lakhs"] is not None:
        matches = matches.loc[
            matches["price_lakhs"].le(filters["max_price_lakhs"])
        ]
    if filters["min_area_sqft"] is not None:
        matches = matches.loc[matches["area_sqft"].ge(filters["min_area_sqft"])]
    if filters["furnishing"] is not None:
        matches = matches.loc[matches["furnishing"].eq(filters["furnishing"])]
    available_amenities = matches["amenities"].str.split(";").map(
        lambda values: {value.strip().casefold() for value in values if value.strip()}
    )
    for amenity in filters["amenities"]:
        matches = matches.loc[
            available_amenities.map(lambda values: amenity.casefold() in values)
        ]
    return matches


def generate_description(client, listing):
    listing_data = {
        column: (
            int(listing[column])
            if column == "bhk"
            else (
                float(listing[column])
                if column in ("area_sqft", "price_lakhs")
                else str(listing[column])
            )
        )
        for column in DESCRIPTION_COLUMNS
    }
    result = call_groq_json(
        client,
        load_prompt("listing_description.txt"),
        json.dumps({"selected_listing": listing_data}),
    )
    if set(result) != {"description"} or not isinstance(result["description"], str):
        raise ValueError("Groq's description did not match the required JSON shape.")
    description = result["description"].strip()
    if len(description.split()) != 70:
        raise ValueError(
            "Groq returned a description that is not exactly 70 words. Please try again."
        )
    return description


def locality_average(data):
    return data.groupby("locality")["price_per_sqft"].mean()


uploaded_file = st.file_uploader("Upload a property listings CSV", type=["csv"])
if uploaded_file is None:
    try:
        sample_bytes = SAMPLE_CSV.read_bytes()
    except OSError as exc:
        st.error(f"Could not load the bundled sample CSV: {exc}")
        st.stop()
    csv_source = BytesIO(sample_bytes)
    upload_id = hashlib.sha256(sample_bytes).hexdigest()
    st.info("Showing the bundled sample dataset. Upload a CSV above to use your own.")
else:
    csv_source = uploaded_file
    upload_id = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

try:
    listings = prepare_data(csv_source)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.subheader("CSV preview")
st.dataframe(listings, hide_index=True, use_container_width=True)

st.subheader("Find matching properties")
buyer_sentence = st.text_input(
    "Describe what you are looking for",
    placeholder="For example: 2 BHK in Guindy under 8 lakhs with a lift",
)
if st.button("Extract requirements with AI", type="primary"):
    st.session_state.pop("buyer_filter_result", None)
    if not buyer_sentence.strip():
        st.error("Enter a buyer requirement sentence before extracting filters.")
    else:
        api_key = load_groq_api_key()
        if not api_key:
            st.error(
                "GROQ_API_KEY is missing. Add it to your local .env file or "
                "Streamlit Community Cloud app Secrets."
            )
        else:
            try:
                extracted = extract_buyer_filters(
                    Groq(api_key=api_key), buyer_sentence.strip(), listings
                )
                st.session_state["buyer_filter_result"] = {
                    "upload_id": upload_id,
                    "sentence": buyer_sentence,
                    "filters": extracted,
                }
            except (APIConnectionError, APIError, OSError, ValueError) as exc:
                st.error(f"Could not extract buyer requirements: {exc}")

saved_filters = st.session_state.get("buyer_filter_result")
active_filters = None
if (
    saved_filters
    and saved_filters["upload_id"] == upload_id
    and saved_filters["sentence"] == buyer_sentence
):
    active_filters = saved_filters["filters"]
    st.caption("AI-extracted filters (review before using):")
    st.json(active_filters)

if active_filters is None:
    filtered_listings = listings
else:
    filtered_listings = filter_listings(listings, active_filters)

st.metric("Matching listings", f"{filtered_listings.shape[0]:,}")
if filtered_listings.empty:
    st.info("No listings match these requirements. Try changing the sentence.")
else:
    st.subheader("Listings")
    for _, listing in filtered_listings.iterrows():
        with st.container(border=True):
            st.markdown(
                f"### {listing['listing_id']} · {listing['locality']} · "
                f"{int(listing['bhk'])} BHK"
            )
            st.write(
                f"**Price:** {listing['price_lakhs']:,.2f} lakhs  ·  "
                f"**Area:** {listing['area_sqft']:,.0f} sq ft  ·  "
                f"**Price per sq ft:** ₹{listing['price_per_sqft']:,.0f}"
            )
            st.write(
                f"**Furnishing:** {listing['furnishing']}  ·  "
                f"**Amenities:** {listing['amenities'] or 'Not specified'}"
            )

    locality_means = locality_average(listings)
    selected_index = st.selectbox(
        "Choose a property for its locality comparison and description",
        filtered_listings.index.tolist(),
        format_func=lambda index: (
            f"{filtered_listings.at[index, 'listing_id']} — "
            f"{filtered_listings.at[index, 'locality']}, "
            f"{int(filtered_listings.at[index, 'bhk'])} BHK"
        ),
    )
    selected_listing = filtered_listings.loc[selected_index]
    average_price = locality_means.loc[selected_listing["locality"]]
    price_difference = selected_listing["price_per_sqft"] - average_price
    if price_difference > 0:
        comparison = (
            f"Above the {selected_listing['locality']} average by "
            f"₹{price_difference:,.0f} per sq ft "
            f"(listing ₹{selected_listing['price_per_sqft']:,.0f}; "
            f"locality average ₹{average_price:,.0f})."
        )
    elif price_difference < 0:
        comparison = (
            f"Below the {selected_listing['locality']} average by "
            f"₹{abs(price_difference):,.0f} per sq ft "
            f"(listing ₹{selected_listing['price_per_sqft']:,.0f}; "
            f"locality average ₹{average_price:,.0f})."
        )
    else:
        comparison = (
            f"At the {selected_listing['locality']} average of "
            f"₹{average_price:,.0f} per sq ft."
        )
    st.subheader("Locality price comparison")
    st.write(comparison)
    st.caption(
        "The locality average is the arithmetic mean of price per sq ft across "
        "all listings in the uploaded dataset for that locality."
    )

    st.subheader("Listing description")
    if st.button("Generate 70-word description"):
        st.session_state.pop("listing_description", None)
        api_key = load_groq_api_key()
        if not api_key:
            st.error(
                "GROQ_API_KEY is missing. Add it to your local .env file or "
                "Streamlit Community Cloud app Secrets."
            )
        else:
            try:
                description = generate_description(
                    Groq(api_key=api_key), selected_listing
                )
                st.session_state["listing_description"] = {
                    "upload_id": upload_id,
                    "listing_index": int(selected_index),
                    "text": description,
                }
            except (APIConnectionError, APIError, OSError, ValueError) as exc:
                st.error(f"Could not generate the listing description: {exc}")

    saved_description = st.session_state.get("listing_description")
    if (
        saved_description
        and saved_description["upload_id"] == upload_id
        and saved_description["listing_index"] == int(selected_index)
    ):
        st.code(saved_description["text"])
        st.caption("Use the copy icon on the description block to copy its text.")

st.caption(
    "Price per sq ft is calculated as price_lakhs × 100,000 ÷ area_sqft. "
    "AI output is advisory; verify listing details independently."
)
