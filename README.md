# Does Your Search Know That "Returns" Means "Refunds"?

A small, readable experiment that shows how vector embeddings let search match **meaning**, not just words.

A customer types "return policy." Your help center only has a page called "Refund Policy," and it never says "return." Keyword search misses it. Semantic search finds it.

This repo uses **Cohere** embeddings and a **Pinecone** vector index to show that happening.

Read the full write-up on Tumblr: [Does Your Search Know That "Returns" Means "Refunds"?](https://www.tumblr.com/anilpunjabi/834889821289938944/does-your-search-know-that-returns-means)

## How it works

- **Cohere is the brain.** Its embedding model turns each piece of text into 1,024 numbers. Texts with similar meaning get similar numbers, even when they share no words.
- **Pinecone is the filing cabinet.** It stores those vectors and returns the closest ones to a question. It doesn't know what a refund is. It only measures distance.

## The experiment

- **16 short store policy docs.** Only one is the refund policy, and it never uses the word "return."
- **Two traps:** an Exchange Policy (similar meaning) and Return Shipping Labels (has the word "return" but the wrong topic).
- **Six questions**, written the way customers actually type:

| Question | Expected top match |
| --- | --- |
| return policy | refund_policy |
| refunds | refund_policy |
| How can I send it back? | refund_policy |
| What is the policy if I don't like the item? | refund_policy |
| How do I get my money back? | refund_policy |
| How long does delivery take? | shipping_times (control) |

## Quick start

You need Python 3.9+, a [Cohere API key](https://dashboard.cohere.com/api-keys) and a [Pinecone API key](https://app.pinecone.io).

```bash
pip install -r requirements.txt
export COHERE_API_KEY=your-cohere-key
export PINECONE_API_KEY=your-pinecone-key
python refund_search_demo.py
```

The script creates a Pinecone serverless index called `policy-demo` (AWS `us-east-1`, 1,024 dimensions, cosine), loads the 16 docs, and prints the top 3 matches for each question.

Example output format:

```
Q: "How do I get my money back?"
   1. refund_policy            score=0.xxx  <-- refund doc
   2. exchange_policy          score=0.xxx
   3. order_cancellation       score=0.xxx
```

## What's in the code

`refund_search_demo.py` is one plain file of about 150 lines:

1. **Knowledge base:** the policies as a Python dictionary, and the questions as a list.
2. **`embed()` helper:** calls Cohere's `embed-english-v3.0`. Docs use `input_type="search_document"`; questions use `input_type="search_query"`.
3. **Create the index:** only if it doesn't exist yet, then waits until it's ready.
4. **Store the docs:** each record has an id, its vector and the original text as metadata.
5. **Ask the questions:** embed each one and query Pinecone for the 3 closest docs.

To delete the index when you're done, uncomment the last line: `pc.delete_index(INDEX_NAME)`.

## Things to try

- Add your own docs and questions, and look for the ones that trip it up.
- Compare with a plain keyword search (`"return" in text`) to see what it misses.
- Make a long, multi-topic doc and watch its scores drop. Then split it into short chunks.
- Add a reranker such as Cohere Rerank to settle close calls like Refund vs. Exchange.

## Lessons for RAG

1. Keep chunks short and focused on one topic.
2. Use hybrid search (embeddings plus keywords) to catch exact terms like SKUs and order IDs.
3. Add a reranker when the top results score close together.
4. Put synonym pairs (refund/return, cancel/terminate, broken/cracked) in your eval set.
