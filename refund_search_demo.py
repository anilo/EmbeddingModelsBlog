"""
Does semantic search "get" that returns = refunds?

A tiny experiment: 16 store policy docs go into Pinecone, embedded with Cohere.
Only one doc is the refund policy, and it never uses the word "return".
Then we ask questions in everyday language and see what comes back.
"""

import os
import time

import cohere
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INDEX_NAME = "policy-demo"
MODEL = "embed-english-v3.0"   # makes 1024-number vectors
DIMENSION = 1024

# --- 1. Our "knowledge base": 16 short policy docs -------------------------

policies = {
    "refund_policy": (
        "Refund Policy: Not happy with your purchase? Send the item back within "
        "30 days in its original condition and we will credit your original "
        "payment method within 5-7 business days after we receive it."
    ),
    "exchange_policy": (
        "Exchange Policy: You can swap an item for a different size or color "
        "within 30 days. Exchanges are free and ship once we receive the original."
    ),
    "return_shipping_labels": (
        "Return Shipping Labels: Print a prepaid label from your order page. "
        "Drop the package at any UPS location."
    ),
    "warranty": (
        "Warranty: Devices are covered for one year against manufacturing "
        "defects. Accidental damage is not covered."
    ),
    "damaged_on_arrival": (
        "Damaged on Arrival: If your item arrives broken, contact us within "
        "48 hours with photos and we will send a replacement."
    ),
    "trade_in": (
        "Trade-In Program: Get store credit for your old phone. Credit depends "
        "on model and condition."
    ),
    "order_cancellation": (
        "Order Cancellation: Orders can be cancelled any time before they ship "
        "from the My Orders page."
    ),
    "shipping_times": (
        "Shipping Times: Standard delivery takes 3-5 business days. Express "
        "delivery takes 1-2 business days."
    ),
    "order_tracking": (
        "Order Tracking: A tracking link is emailed as soon as your order ships."
    ),
    "price_match": (
        "Price Match: Found it cheaper at a major retailer? We will match the "
        "price within 14 days of purchase."
    ),
    "payment_methods": (
        "Payment Methods: We accept Visa, Mastercard, PayPal, Apple Pay and "
        "Google Pay."
    ),
    "gift_cards": (
        "Gift Cards: Gift cards never expire and can be used on any product "
        "in our online store."
    ),
    "privacy": (
        "Privacy Policy: We never sell your personal data. You can download or "
        "delete your data from account settings."
    ),
    "student_discount": (
        "Student Discount: Verified students get 10% off accessories and "
        "laptops."
    ),
    "recycling": (
        "Recycling: Drop off old electronics at any store for free, "
        "eco-friendly recycling."
    ),
    "accessibility": (
        "Accessibility: Our website supports screen readers and keyboard "
        "navigation. Call us for help placing an order."
    ),
}

# Everyday ways a customer might ask about refunds, plus one control question
questions = [
    "return policy",
    "refunds",
    "How can I send it back?",
    "What is the policy if I don't like the item?",
    "How do I get my money back?",
    "How long does delivery take?",   # control: should NOT hit refund_policy
]


# --- 2. Connect to Cohere and Pinecone -------------------------------------

co = cohere.ClientV2(api_key=os.environ["CO_API_KEY"])
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])


def embed(texts, input_type):
    """Turn a list of texts into a list of vectors."""
    response = co.embed(
        texts=texts,
        model=MODEL,
        input_type=input_type,      # "search_document" or "search_query"
        embedding_types=["float"],
    )
    return response.embeddings.float_


# --- 3. Create the index (once) and load the docs --------------------------

existing = [index_info.name for index_info in pc.list_indexes()]
if INDEX_NAME not in existing:
    print("Creating index...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(1)

index = pc.Index(INDEX_NAME)

doc_ids = list(policies.keys())
doc_texts = list(policies.values())
doc_vectors = embed(doc_texts, input_type="search_document")

records = []
for doc_id, text, vector in zip(doc_ids, doc_texts, doc_vectors):
    records.append({"id": doc_id, "values": vector, "metadata": {"text": text}})

index.upsert(vectors=records)
print(f"Loaded {len(records)} docs. Waiting for them to be searchable...")
time.sleep(10)


# --- 4. Ask the questions ---------------------------------------------------

question_vectors = embed(questions, input_type="search_query")

for question, vector in zip(questions, question_vectors):
    results = index.query(vector=vector, top_k=3, include_metadata=True)

    print()
    print(f'Q: "{question}"')
    for rank, match in enumerate(results.matches, start=1):
        marker = "  <-- refund doc" if match.id == "refund_policy" else ""
        print(f"   {rank}. {match.id:<24} score={match.score:.3f}{marker}")