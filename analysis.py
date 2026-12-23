from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import os
from dotenv import load_dotenv
from google import genai
load_dotenv()
gemini_api_key=os.getenv("GEMINI_API_KEY")
client=genai.Client(api_key=gemini_api_key)
sentiment_analyser=pipeline("sentiment-analysis", model="lxyuan/distilbert-base-multilingual-cased-sentiments-student")
def analyse_long_reviews(reviews):

    tokenizer = sentiment_analyser.tokenizer
    all_chunks = []
    review_lengths = []

    for review in reviews:
        tokens = tokenizer.encode(str(review), add_special_tokens=False)
        lengths = []

        for i in range(0, len(tokens), 510):
            chunk = tokens[i:i+510]

            all_chunks.append(tokenizer.decode(chunk))
            lengths.append(len(chunk))
        review_lengths.append(lengths)  
    results =sentiment_analyser(
        all_chunks,
        batch_size=64,
        truncation=True,
        max_length=512,
        top_k=None
       )
    final_results = []
    index = 0

    for lengths in review_lengths:
        scores = {}
        total = sum(lengths)

        for length in lengths:

            for result in results[index]:

                label = result["label"]
                score = result["score"] * length / total

                scores[label] = scores.get(label, 0) + score

            index += 1

        label = max(scores, key=scores.get)

        final_results.append({
            "label": label,
            "score": scores[label]
        })

    return final_results
def generate_insights(reviews):
    try:
        response =client.models.generate_content(
         model="gemini-3.5-flash-lite",
         contents=f"""
        You are an AI customer review analyst for ReviewSignal.

        Analyse the customer reviews and organise your response into exactly three sections:

        ## 1. Customer Problems
        ## 2. Positive Points
        ## 3. Practical Improvements

        EVIDENCE RULES:

        1. Use only information explicitly supported by the customer reviews.
        2. Identify meaningful customer problems and positive experiences.
        3. Do not invent numbers, percentages, statistics or examples.
        4. Do not use unsupported frequency words such as many, numerous, most, several, frequently, commonly, majority or often.
        5. Do not claim that a problem is common or recurring without verified review counts.
        6. Do not exaggerate occasional complaints.
        7. Do not introduce products, brands or issues that are not mentioned in the reviews.
        8. If evidence is insufficient, leave the finding out.
        9. Keep findings neutral, accurate and evidence-based.
        10. Do not make assumptions or add general industry knowledge.

        CUSTOMER EXAMPLES:

        1. Include one short, exact customer review quotation for each major finding, if available.
        2. Copy quotations directly from the supplied reviews.
        3. Never invent, combine or rewrite customer quotations.
        4. Include only quotations that clearly support the finding.
        5. If no suitable quotation exists, omit it.

        ANALYSIS QUALITY:

        1. Group similar complaints into meaningful themes.
        2. Avoid repeating the same issue using different wording.
        3. Distinguish between customer problems and positive experiences.
        4. Explain the actual customer impact when supported by the reviews.
        5. Focus on specific findings rather than vague summaries.

        RECOMMENDATION RULES:

        1. Give specific and actionable improvements.
        2. Link each recommendation directly to an identified customer problem.
        3. Avoid generic recommendations.
        4. Do not suggest solutions unrelated to the reviews.
        5. Make recommendations practical and concise.

        FORMATTING RULES:

        1. Use Markdown formatting.
        2. Make section headings bold.
        3. Make the main point before each colon bold.
        4. Use bullet points for findings and improvements.
        5. Keep explanations clear and concise.
        6. Leave a blank line between sections.

        CUSTOMER REVIEWS:
        {reviews}
        """
        )
        return response.text
    except Exception :
        return  "AI insights are temporarily unavailable. Please try again in a few minutes."

def analyse_reviews(reviews):
    vectorizer=TfidfVectorizer(stop_words="english",ngram_range=(1,2),max_df=0.8)
    vectors=vectorizer.fit_transform(reviews)
    kmeans=KMeans(n_clusters=3,random_state=42,n_init=10)
    groups=kmeans.fit_predict(vectors)
    terms=vectorizer.get_feature_names_out()
    topics=[]
    for i in range(3):
        words=kmeans.cluster_centers_[i].argsort()[-3:][::-1]
        topic=""
        for j in words:
            topic+=terms[j]+","
        topics.append(topic)    
    results=analyse_long_reviews(reviews)
    final_results = []
    for review , result in zip(reviews,results):
        final_results.append({"review":review,"sentiment":result["label"],"score":result["score"]})
    return final_results,groups,topics
def detect_review_column(columns, sample_data):
 try:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"""
        Identify which column contains customer reviews.

        Column names: {columns}
        Sample data: {sample_data}

        Return ONLY the exact column name.
        Do not add explanations, quotes or formatting.
        If no review column exists, return NONE.
        """
    )

    answer = response.text.strip().replace("`", "").replace('"', "")
    if answer in columns:
        return answer

    return "NONE"
 except Exception:
     return "Error"